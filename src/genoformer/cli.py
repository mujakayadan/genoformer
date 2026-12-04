"""Typed CLI entry point for Genoformer."""

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, ValidationError

from genoformer.logger import LogFormat, LogLevel, StructuredLogger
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


def _dispatch_command[TModel: BaseModel](
    ctx: typer.Context,
    command_name: str,
    schema: type[TModel],
    **kwargs: object,
) -> None:
    """Validate boundary arguments, log diagnostics to stderr, and print JSON to stdout."""
    logger = _get_logger(ctx)
    try:
        config = schema.model_validate(kwargs)
    except ValidationError as exc:
        logger.error(f"Invalid {command_name} configuration", error=str(exc))
        raise typer.Exit(code=2) from exc

    payload = config.model_dump(mode="json")
    logger.info("Command validated", command=command_name, **payload)
    response = CommandResponse(command=command_name, status="ready", config=payload)
    sys.stdout.write(f"{response.model_dump_json()}\n")
    sys.stdout.flush()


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
    output_path: Annotated[Path, typer.Option("--output", help="Output Zarr or tensor path.")],
    vendor: Annotated[VendorFormat, typer.Option("--vendor", help="Input vendor format.")] = "auto",
) -> None:
    """Harmonize and tokenize DTC microarray or VCF SNPs onto the canonical panel."""
    _dispatch_command(
        ctx,
        "tokenize",
        TokenizeConfig,
        input_path=input_path,
        output_path=output_path,
        vendor=vendor,
    )


@app.command("train")
def train_cmd(
    ctx: typer.Context,
    config_path: Annotated[Path, typer.Option("--config", help="Training TOML config path.")],
    gpus: Annotated[int, typer.Option("--gpus", help="Number of GPUs for DDP/FSDP.")] = 1,
) -> None:
    """Launch Phase 1 DDP or Phase 2 FSDP foundation model training."""
    _dispatch_command(ctx, "train", TrainConfig, config_path=config_path, gpus=gpus)


@app.command("predict")
def predict_cmd(
    ctx: typer.Context,
    input_path: Annotated[Path, typer.Option("--input", help="Input DTC raw file or VCF.")],
    checkpoint_path: Annotated[
        Path, typer.Option("--checkpoint", help="Model safetensors checkpoint.")
    ],
    ibd_search: Annotated[
        bool, typer.Option("--ibd-search", help="Enable pairwise IBD vector lookup.")
    ] = False,
) -> None:
    """Run multi-task inference (imputation, phasing, GA, LAI, PRS, IBD vectors)."""
    _dispatch_command(
        ctx,
        "predict",
        PredictConfig,
        input_path=input_path,
        checkpoint_path=checkpoint_path,
        ibd_search=ibd_search,
    )


@app.command("ibd-search")
def ibd_search_cmd(
    ctx: typer.Context,
    query_path: Annotated[Path, typer.Option("--query", help="Input haplotype or kit path.")],
    top_k: Annotated[int, typer.Option("--top-k", help="Maximum candidate matches.")] = 10,
) -> None:
    """Query candidate IBD relatives from per-window haplotype embeddings."""
    _dispatch_command(ctx, "ibd-search", IbdSearchConfig, query_path=query_path, top_k=top_k)


@app.command("bench")
def bench_cmd(
    ctx: typer.Context,
    checkpoint_path: Annotated[
        Path, typer.Option("--checkpoint", help="Model safetensors checkpoint.")
    ],
    arm: Annotated[ChallengeArm, typer.Option("--arm", help="Challenge arm to run.")] = "all",
) -> None:
    """Run Challenge Arm benchmarks (Arms A-F) against domain baselines."""
    _dispatch_command(ctx, "bench", BenchConfig, arm=arm, checkpoint_path=checkpoint_path)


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
