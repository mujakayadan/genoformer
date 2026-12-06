"""Typed CLI entry point for Genoformer."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import typer
import zarr
from pydantic import BaseModel, ValidationError

from genoformer.data.zarr_v3 import SUPPORTED_ZARR_SCHEMA
from genoformer.ibd.index import (
    InMemoryCosineIndex,
    QdrantClientAdapter,
    VectorIndex,
    WindowRecord,
    aggregate_ibd_segments,
)
from genoformer.logger import LogFormat, LogLevel, StructuredLogger
from genoformer.manifest.store import CanonicalManifest
from genoformer.schemas import (
    BenchConfig,
    ChallengeArm,
    CommandResponse,
    IbdSearchConfig,
    PredictConfig,
    TokenizeConfig,
    TrainConfig,
    VendorFormat,
)
from genoformer.tokenizer.tokenizer import SNPTokenizer
from genoformer.tokenizer.vocab import TokenizedGenome

app = typer.Typer(
    name="genoformer",
    help="Multi-task human SNP foundation model and cross-chip tokenizer CLI.",
    no_args_is_help=True,
)


def _get_logger(ctx: typer.Context) -> StructuredLogger:
    """Retrieve the configured stderr logger from the Typer context."""
    obj = ctx.obj
    if isinstance(obj, StructuredLogger):
        return obj
    return StructuredLogger("genoformer.cli")


def _emit_response(
    command_name: str,
    status: Literal["ok", "ready"],
    config_payload: dict[str, object],
    result: dict[str, object] | None = None,
) -> None:
    """Serialize a structured CommandResponse JSON line to stdout."""
    response = CommandResponse(
        command=command_name,
        status=status,
        config=config_payload,
        result=result,
    )
    sys.stdout.write(f"{response.model_dump_json()}\n")
    sys.stdout.flush()


def _load_manifest(manifest_path: Path, logger: StructuredLogger) -> CanonicalManifest:
    """Load a Parquet or memory-mapped binary CanonicalManifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    if manifest_path.suffix.lower() == ".parquet":
        return CanonicalManifest.load_parquet(manifest_path, logger=logger)
    return CanonicalManifest.load_mmap(manifest_path, logger=logger)


def _write_tokenized_output(genome: TokenizedGenome, output_path: Path) -> str:
    """Write a TokenizedGenome to JSON or Zarr v3 output and return the format name."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".json":
        payload = json.dumps(genome.to_factorized_dict(), indent=2) + "\n"
        output_path.write_text(payload, encoding="utf-8")
        return "json"

    group = zarr.open_group(str(output_path), mode="w", zarr_format=3)
    group.attrs["genoformer_zarr_schema"] = SUPPORTED_ZARR_SCHEMA
    group.attrs["vendor"] = genome.stats.vendor
    group.attrs["source_build"] = genome.stats.source_build
    group.attrs["input_sha256"] = genome.stats.input_sha256

    arrays: dict[str, np.ndarray] = {
        "locus_indices": np.asarray(genome.locus_indices, dtype=np.int64),
        "chromosomes": np.asarray(genome.chrom_ids, dtype=np.uint8),
        "positions_bp": np.asarray(genome.bp, dtype=np.int64),
        "norm_bp": np.asarray(genome.norm_bp, dtype=np.float32),
        "positions_cm": np.asarray(genome.cm, dtype=np.float32),
        "ref_alleles": np.asarray(genome.ref_alleles, dtype=np.uint8),
        "alt_alleles": np.asarray(genome.alt_alleles, dtype=np.uint8),
        "states": np.asarray(genome.states, dtype=np.uint8),
        "probed_mask": np.asarray(genome.probed_mask, dtype=np.bool_),
    }
    for name, arr in arrays.items():
        group.create_array(name, data=arr, overwrite=True)
    return "zarr"


def _load_window_records(index_path: Path) -> list[WindowRecord]:
    """Load precomputed WindowRecord entries from a JSON file."""
    if not index_path.is_file():
        raise FileNotFoundError(f"IBD index file not found: {index_path}")
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("IBD index JSON must contain a list of window record objects")
    records: list[WindowRecord] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each IBD index entry must be a JSON object")
        records.append(
            WindowRecord(
                sample_id=str(item["sample_id"]),
                haplotype_id=int(item["haplotype_id"]),
                chrom_id=int(item["chrom_id"]),
                window_index=int(item["window_index"]),
                start_cm=float(item["start_cm"]),
                end_cm=float(item["end_cm"]),
                start_bp=int(item["start_bp"]),
                end_bp=int(item["end_bp"]),
                vector=np.asarray(item["vector"], dtype=np.float32),
            )
        )
    return records


def _run_ibd_query(
    *,
    backbone: object,
    genome: TokenizedGenome,
    sample_id: str,
    top_k: int,
    min_similarity: float,
    qdrant_url: str | None,
    index_path: Path | None,
    logger: StructuredLogger,
) -> dict[str, object]:
    """Encode a tokenized genome into IBD window embeddings and query a VectorIndex."""
    import torch

    from genoformer.ibd.encoder import IBDWindowBiEncoder
    from genoformer.model.backbone import GenoformerBackbone

    if not isinstance(backbone, GenoformerBackbone):
        raise TypeError("Expected GenoformerBackbone instance for IBD query")

    device = next(backbone.parameters()).device
    bi_encoder = IBDWindowBiEncoder.from_config(backbone.config, logger=logger).to(device)
    bi_encoder.eval()

    with torch.inference_mode():
        states = torch.tensor(genome.states, device=device, dtype=torch.long).unsqueeze(0)
        chrom_ids = torch.tensor(genome.chrom_ids, device=device, dtype=torch.long).unsqueeze(0)
        positions_bp = torch.tensor(genome.bp, device=device, dtype=torch.long).unsqueeze(0)
        norm_bp = torch.tensor(genome.norm_bp, device=device, dtype=torch.float32).unsqueeze(0)
        positions_cm = torch.tensor(genome.cm, device=device, dtype=torch.float32).unsqueeze(0)
        ref_alleles = torch.tensor(genome.ref_alleles, device=device, dtype=torch.long).unsqueeze(0)
        alt_alleles = torch.tensor(genome.alt_alleles, device=device, dtype=torch.long).unsqueeze(0)

        backbone_out = backbone(
            states,
            chrom_ids,
            positions_bp,
            positions_cm,
            ref_alleles,
            alt_alleles,
            norm_bp=norm_bp,
        )
        ibd_out = bi_encoder.encode_backbone_output(
            backbone_out,
            chrom_ids=chrom_ids,
            positions_cm=positions_cm,
            positions_bp=positions_bp,
        )

    query_records = ibd_out.to_window_records([sample_id])
    index: VectorIndex
    if qdrant_url is not None:
        index = QdrantClientAdapter(
            base_url=qdrant_url,
            dimension=bi_encoder.embed_dim,
            logger=logger,
        )
    else:
        index = InMemoryCosineIndex(dimension=bi_encoder.embed_dim, logger=logger)

    if index_path is not None:
        ref_records = _load_window_records(index_path)
        if ref_records:
            index.upsert(ref_records)

    matches = index.search(query_records, top_k=top_k, min_similarity=min_similarity)
    relatives = aggregate_ibd_segments(matches)
    return {
        "sample_id": sample_id,
        "n_query_windows": len(query_records),
        "n_window_matches": len(matches),
        "n_relative_matches": len(relatives),
        "window_matches": [asdict(m) for m in matches],
        "relative_matches": [asdict(r) for r in relatives],
    }


def _encode_input(
    tokenizer: SNPTokenizer,
    input_path: Path,
    vendor: VendorFormat,
    sample_id: str | None,
) -> TokenizedGenome:
    """Encode a DTC microarray or VCF file onto the canonical manifest."""
    if vendor == "vcf":
        return tokenizer.encode_vcf(input_path, sample_id=sample_id)
    return tokenizer.encode(input_path, vendor=vendor, sample_id=sample_id)


def _execute_tokenize(config: TokenizeConfig, logger: StructuredLogger) -> dict[str, object]:
    """Execute cross-chip SNP tokenization and write Zarr v3 or JSON output."""
    if config.manifest_path is None:
        raise ValueError("--manifest is required when executing tokenize")
    with _load_manifest(config.manifest_path, logger) as manifest:
        tokenizer = SNPTokenizer(manifest, logger=logger)
        genome = _encode_input(tokenizer, config.input_path, config.vendor, config.sample_id)
    output_format = _write_tokenized_output(genome, config.output_path)
    logger.info(
        "Tokenization completed",
        output_path=str(config.output_path),
        output_format=output_format,
        n_loci=len(genome),
        probed_loci=genome.stats.probed_loci,
    )
    return {
        "output_path": str(config.output_path),
        "output_format": output_format,
        "n_loci": len(genome),
        "probed_loci": genome.stats.probed_loci,
        "vendor": genome.stats.vendor,
        "source_build": genome.stats.source_build,
        "input_sha256": genome.stats.input_sha256,
    }


def _execute_train(config: TrainConfig, logger: StructuredLogger) -> dict[str, object]:
    """Load Phase 1 training TOML configuration and execute training."""
    from genoformer.train import load_train_config, run_training

    train_config = load_train_config(config.config_path)
    summary = run_training(train_config, logger=logger)
    logger.info(
        "Training completed",
        run_name=summary.run_name,
        final_step=summary.final_step,
        final_loss=summary.final_loss,
    )
    return dict(asdict(summary))


def _execute_predict(config: PredictConfig, logger: StructuredLogger) -> dict[str, object]:
    """Run multi-task single-genome inference and write JSON, VCF, and LAI TSV outputs."""
    from genoformer.predict import Predictor

    if config.manifest_path is None:
        raise ValueError("--manifest is required when executing predict")
    with _load_manifest(config.manifest_path, logger) as manifest:
        tokenizer = SNPTokenizer(manifest, logger=logger)
        genome = _encode_input(tokenizer, config.input_path, config.vendor, config.sample_id)
    predictor = Predictor.from_checkpoint(config.checkpoint_path, logger=logger)
    prediction = predictor.predict(genome, sample_id=config.sample_id)
    written = predictor.write_outputs(prediction, config.output_dir, prefix=config.sample_id)
    result: dict[str, object] = {
        "sample_id": prediction.sample_id,
        "n_loci": prediction.n_loci,
        "outputs": {fmt: str(path) for fmt, path in written.items()},
        "global_ancestry": prediction.global_ancestry.proportions,
        "n_lai_intervals": len(prediction.lai_intervals),
        "prs_scores": prediction.prs.scores,
    }
    if config.ibd_search:
        result["ibd"] = _run_ibd_query(
            backbone=predictor.backbone,
            genome=genome,
            sample_id=config.sample_id,
            top_k=config.top_k,
            min_similarity=0.0,
            qdrant_url=config.qdrant_url,
            index_path=config.ibd_index_path,
            logger=logger,
        )
    return result


def _execute_ibd_search(config: IbdSearchConfig, logger: StructuredLogger) -> dict[str, object]:
    """Encode query haplotype windows and search a VectorIndex for IBD matches."""
    from genoformer.model.backbone import GenoformerBackbone
    from genoformer.model.checkpoints import load_checkpoint
    from genoformer.model.config import GenoformerModelConfig

    if config.manifest_path is None:
        raise ValueError("--manifest is required when executing ibd-search")
    if config.checkpoint_path is None:
        raise ValueError("--checkpoint is required when executing ibd-search")

    with _load_manifest(config.manifest_path, logger) as manifest:
        tokenizer = SNPTokenizer(manifest, logger=logger)
        genome = tokenizer.encode(config.query_path, sample_id=config.sample_id)

    loaded = load_checkpoint(config.checkpoint_path, device="cpu", strict=False, logger=logger)
    raw_cfg = loaded.metadata.get("config")
    if not isinstance(raw_cfg, dict):
        raise ValueError("Checkpoint metadata missing 'config'")
    model_cfg = GenoformerModelConfig.model_validate(raw_cfg)
    backbone = GenoformerBackbone(model_cfg, logger=logger)
    backbone_weights = {
        key.removeprefix("backbone."): val
        for key, val in loaded.tensors.items()
        if key.startswith("backbone.")
    }
    if backbone_weights:
        backbone.load_state_dict(backbone_weights, strict=True)
    backbone.eval()

    return _run_ibd_query(
        backbone=backbone,
        genome=genome,
        sample_id=config.sample_id,
        top_k=config.top_k,
        min_similarity=config.min_similarity,
        qdrant_url=config.qdrant_url,
        index_path=config.index_path,
        logger=logger,
    )


def _execute_bench(config: BenchConfig, logger: StructuredLogger) -> dict[str, object]:
    """Execute Challenge Arm benchmarks via BenchmarkRunner."""
    from genoformer.bench.ancestry import register_ancestry_arms
    from genoformer.bench.common import BenchmarkContext, BenchmarkRunner, export_json_report
    from genoformer.bench.ibd_prs import register_ibd_prs_arms
    from genoformer.bench.imputation_phasing import register_imputation_phasing_arms

    runner = BenchmarkRunner(logger=logger)
    register_imputation_phasing_arms(runner, logger=logger)
    register_ancestry_arms(runner, logger=logger)
    register_ibd_prs_arms(runner)

    context = BenchmarkContext(
        checkpoint_path=config.checkpoint_path,
        cohort_dir=config.cohort_dir,
        seed=config.seed,
        n_samples=config.n_samples,
        n_loci=config.n_loci,
        output_dir=config.output_dir,
    )
    report = runner.run_suite(arm=config.arm, context=context)
    result = report.model_dump(mode="json")
    if config.output_dir is not None:
        report_path = export_json_report(
            report,
            config.output_dir / "benchmark_report.json",
            allowed_root=config.output_dir,
        )
        result["report_path"] = str(report_path)
    return result


def _dispatch_command[TModel: BaseModel](
    ctx: typer.Context,
    command_name: str,
    schema: type[TModel],
    executor: Callable[[TModel, StructuredLogger], dict[str, object]],
    **kwargs: object,
) -> None:
    """Validate boundary arguments, optionally execute, log to stderr, and print JSON to stdout."""
    logger = _get_logger(ctx)
    try:
        config = schema.model_validate(kwargs)
    except ValidationError as exc:
        logger.error(f"Invalid {command_name} configuration", error=str(exc))
        raise typer.Exit(code=2) from exc

    payload = config.model_dump(mode="json")
    if bool(getattr(config, "dry_run", False)):
        logger.info("Command validated", command=command_name, **payload)
        _emit_response(command_name, "ready", payload)
        return

    try:
        result = executor(config, logger)
    except (ValueError, FileNotFoundError, TypeError, KeyError, NotImplementedError) as exc:
        logger.error(f"{command_name} failed", error=str(exc))
        raise typer.Exit(code=2) from exc

    logger.info("Command completed", command=command_name, **payload)
    _emit_response(command_name, "ok", payload, result=result)


@app.callback()
def configure(
    ctx: typer.Context,
    log_level: Annotated[
        LogLevel, typer.Option("--log-level", help="Minimum stderr diagnostic level.")
    ] = "INFO",
    log_format: Annotated[
        LogFormat, typer.Option("--log-format", help="Diagnostic output format on stderr.")
    ] = "json",
) -> None:
    """Configure shared CLI diagnostics on stderr."""
    ctx.obj = StructuredLogger("genoformer.cli", level=log_level, log_format=log_format)


@app.command("tokenize")
def tokenize_cmd(
    ctx: typer.Context,
    input_path: Annotated[Path, typer.Option("--input", help="DTC raw file or VCF path.")],
    output_path: Annotated[Path, typer.Option("--output", help="Output Zarr or JSON path.")],
    manifest_path: Annotated[
        Path | None,
        typer.Option("--manifest", help="CanonicalManifest (.gmf or .parquet) path."),
    ] = None,
    vendor: Annotated[VendorFormat, typer.Option("--vendor", help="Input vendor format.")] = "auto",
    sample_id: Annotated[
        str | None, typer.Option("--sample-id", help="Sample ID for multi-sample VCF inputs.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate arguments without running tokenization.")
    ] = False,
) -> None:
    """Harmonize and tokenize DTC microarray or VCF SNPs onto the canonical panel."""
    _dispatch_command(
        ctx,
        "tokenize",
        TokenizeConfig,
        _execute_tokenize,
        input_path=input_path,
        output_path=output_path,
        manifest_path=manifest_path,
        vendor=vendor,
        sample_id=sample_id,
        dry_run=dry_run,
    )


@app.command("train")
def train_cmd(
    ctx: typer.Context,
    config_path: Annotated[Path, typer.Option("--config", help="Training TOML config path.")],
    gpus: Annotated[int, typer.Option("--gpus", help="Number of GPUs for DDP/FSDP.")] = 1,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate arguments without running training.")
    ] = False,
) -> None:
    """Launch Phase 1 DDP or Phase 2 FSDP foundation model training."""
    _dispatch_command(
        ctx,
        "train",
        TrainConfig,
        _execute_train,
        config_path=config_path,
        gpus=gpus,
        dry_run=dry_run,
    )


@app.command("predict")
def predict_cmd(
    ctx: typer.Context,
    input_path: Annotated[Path, typer.Option("--input", help="Input DTC raw file or VCF.")],
    checkpoint_path: Annotated[
        Path, typer.Option("--checkpoint", help="Model safetensors checkpoint directory.")
    ],
    manifest_path: Annotated[
        Path | None,
        typer.Option("--manifest", help="CanonicalManifest (.gmf or .parquet) path."),
    ] = None,
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory for JSON, VCF, and LAI TSV outputs.")
    ] = Path("predictions"),
    sample_id: Annotated[
        str, typer.Option("--sample-id", help="Sample identifier for output artifacts.")
    ] = "SAMPLE_0",
    vendor: Annotated[VendorFormat, typer.Option("--vendor", help="Input vendor format.")] = "auto",
    ibd_search: Annotated[
        bool, typer.Option("--ibd-search", help="Enable pairwise IBD vector lookup.")
    ] = False,
    qdrant_url: Annotated[
        str | None, typer.Option("--qdrant-url", help="Optional Qdrant URL for IBD search.")
    ] = None,
    ibd_index_path: Annotated[
        Path | None, typer.Option("--ibd-index", help="Optional JSON reference IBD window index.")
    ] = None,
    top_k: Annotated[
        int, typer.Option("--top-k", help="Maximum IBD candidate matches when --ibd-search is set.")
    ] = 10,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate arguments without running inference.")
    ] = False,
) -> None:
    """Run multi-task inference (imputation, phasing, GA, LAI, PRS, IBD vectors)."""
    _dispatch_command(
        ctx,
        "predict",
        PredictConfig,
        _execute_predict,
        input_path=input_path,
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        output_dir=output_dir,
        sample_id=sample_id,
        vendor=vendor,
        ibd_search=ibd_search,
        qdrant_url=qdrant_url,
        ibd_index_path=ibd_index_path,
        top_k=top_k,
        dry_run=dry_run,
    )


@app.command("ibd-search")
def ibd_search_cmd(
    ctx: typer.Context,
    query_path: Annotated[Path, typer.Option("--query", help="Input haplotype or kit path.")],
    checkpoint_path: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="Model safetensors checkpoint directory."),
    ] = None,
    manifest_path: Annotated[
        Path | None,
        typer.Option("--manifest", help="CanonicalManifest (.gmf or .parquet) path."),
    ] = None,
    index_path: Annotated[
        Path | None,
        typer.Option("--index", help="Optional JSON reference IBD window index."),
    ] = None,
    qdrant_url: Annotated[
        str | None, typer.Option("--qdrant-url", help="Optional Qdrant URL for IBD search.")
    ] = None,
    sample_id: Annotated[
        str, typer.Option("--sample-id", help="Sample identifier for query windows.")
    ] = "QUERY_0",
    top_k: Annotated[int, typer.Option("--top-k", help="Maximum candidate matches.")] = 10,
    min_similarity: Annotated[
        float, typer.Option("--min-similarity", help="Minimum cosine similarity threshold.")
    ] = 0.0,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate arguments without running IBD search.")
    ] = False,
) -> None:
    """Query candidate IBD relatives from per-window haplotype embeddings."""
    _dispatch_command(
        ctx,
        "ibd-search",
        IbdSearchConfig,
        _execute_ibd_search,
        query_path=query_path,
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        index_path=index_path,
        qdrant_url=qdrant_url,
        sample_id=sample_id,
        top_k=top_k,
        min_similarity=min_similarity,
        dry_run=dry_run,
    )


@app.command("bench")
def bench_cmd(
    ctx: typer.Context,
    checkpoint_path: Annotated[
        Path, typer.Option("--checkpoint", help="Model safetensors checkpoint.")
    ],
    arm: Annotated[ChallengeArm, typer.Option("--arm", help="Challenge arm to run.")] = "all",
    cohort_dir: Annotated[
        Path | None,
        typer.Option("--cohort-dir", help="Optional Zarr v3 validation cohort directory."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Optional benchmark report output directory."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic evaluation seed.")] = 42,
    n_samples: Annotated[
        int, typer.Option("--n-samples", help="Number of samples per benchmark evaluation.")
    ] = 256,
    n_loci: Annotated[
        int, typer.Option("--n-loci", help="Number of SNP loci per benchmark evaluation.")
    ] = 256,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate arguments without running benchmarks.")
    ] = False,
) -> None:
    """Run Challenge Arm benchmarks (Arms A-F) against domain baselines."""
    _dispatch_command(
        ctx,
        "bench",
        BenchConfig,
        _execute_bench,
        arm=arm,
        checkpoint_path=checkpoint_path,
        cohort_dir=cohort_dir,
        output_dir=output_dir,
        seed=seed,
        n_samples=n_samples,
        n_loci=n_loci,
        dry_run=dry_run,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Invoke the Genoformer CLI and return its process exit status."""
    try:
        result = app(args=None if argv is None else list(argv), standalone_mode=False)
    except typer.Exit as exc:
        return exc.exit_code
    except Exception as exc:  # pragma: no cover - defensive boundary
        StructuredLogger("genoformer.cli").error("Unhandled CLI failure", error=str(exc))
        return 1
    return result if isinstance(result, int) else 0
