"""Automated safetensors checkpoint restore drill with SHA-256 and chr22 smoke evaluation."""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from genoformer.logger import StructuredLogger
from genoformer.model.backbone import GenoformerBackbone
from genoformer.model.checkpoints import (
    MANIFEST_FILENAME,
    METADATA_FILENAME,
    WEIGHTS_FILENAME,
    save_checkpoint,
    verify_checkpoint_manifest,
)
from genoformer.model.config import GenoformerModelConfig
from genoformer.model.heads import MultiTaskHeads
from genoformer.predict import PredictionResult, Predictor
from genoformer.tokenizer.vocab import (
    CHROM_TO_ID,
    AlleleCode,
    GRCh38_CHROM_LENGTHS,
    StateToken,
    TokenizationStats,
    TokenizedGenome,
)


@dataclass(frozen=True, slots=True)
class RestoreDrillConfig:
    """Configuration for the automated checkpoint restore and chr22 smoke drill."""

    seed: int = 42
    n_loci: int = 128
    lai_window_size: int = 32
    n_prs_traits: int = 1
    checkpoint_alias: str = "@champion"
    tolerance: float = 1e-5
    model_config: GenoformerModelConfig = field(
        default_factory=lambda: GenoformerModelConfig(
            d_model=32,
            n_heads=4,
            n_local_layers=1,
            n_global_layers=1,
            window_size=16,
            dropout=0.0,
            attention_dropout=0.0,
            use_natten=False,
        )
    )


@dataclass(frozen=True, slots=True)
class RestoreDrillResult:
    """Structured outcome of a checkpoint restore drill and chr22 smoke evaluation."""

    passed: bool
    checkpoint_alias: str
    weights_sha256: str
    n_loci: int
    max_dosage_diff: float
    max_prs_diff: float
    ancestry_sum: float
    lai_interval_count: int
    elapsed_s: float
    source_checkpoint_dir: Path
    restored_checkpoint_dir: Path


def build_chr22_smoke_genome(
    n_loci: int = 128,
    *,
    seed: int = 42,
) -> TokenizedGenome:
    """Build a deterministic synthetic GRCh38 chr22 TokenizedGenome for smoke evaluation."""
    if n_loci < 1:
        raise ValueError("n_loci must be >= 1")

    rng = torch.Generator().manual_seed(seed)
    chr22_id = CHROM_TO_ID["22"]
    chr22_len = GRCh38_CHROM_LENGTHS["22"]

    start_bp = 16_000_000
    step_bp = max(1, (chr22_len - start_bp - 1_000_000) // max(1, n_loci))
    bp_positions = tuple(start_bp + idx * step_bp for idx in range(n_loci))
    norm_bp = tuple(pos / float(chr22_len) for pos in bp_positions)
    cm_positions = tuple(0.5 + idx * 0.25 for idx in range(n_loci))

    allele_choices = (
        int(AlleleCode.A),
        int(AlleleCode.C),
        int(AlleleCode.G),
        int(AlleleCode.T),
    )
    state_choices = (
        int(StateToken.HOM_REF),
        int(StateToken.HET_UNPHASED),
        int(StateToken.HOM_ALT),
        int(StateToken.HET_01),
        int(StateToken.HET_10),
        int(StateToken.UNPROBED),
    )

    ref_idx = torch.randint(0, len(allele_choices), (n_loci,), generator=rng).tolist()
    state_idx = torch.randint(0, len(state_choices), (n_loci,), generator=rng).tolist()

    ref_alleles = tuple(allele_choices[i] for i in ref_idx)
    alt_alleles = tuple(allele_choices[(i + 1) % len(allele_choices)] for i in ref_idx)
    states = tuple(state_choices[i] for i in state_idx)
    probed_mask = tuple(state != int(StateToken.UNPROBED) for state in states)
    probed_count = sum(1 for flag in probed_mask if flag)

    stats = TokenizationStats(
        vendor="23andme_v5",
        source_build="GRCh38",
        input_sha256="0" * 64,
        total_input_rows=probed_count,
        total_manifest_loci=n_loci,
        probed_loci=probed_count,
        unprobed_loci=n_loci - probed_count,
        masked_loci=0,
        indel_loci=0,
        strand_flipped_loci=0,
        palindromic_resolved=0,
        palindromic_masked=0,
        lifted_loci=0,
        off_panel_rows=0,
    )
    return TokenizedGenome(
        locus_indices=tuple(range(n_loci)),
        chrom_ids=(chr22_id,) * n_loci,
        bp=bp_positions,
        norm_bp=norm_bp,
        cm=cm_positions,
        ref_alleles=ref_alleles,
        alt_alleles=alt_alleles,
        states=states,
        probed_mask=probed_mask,
        stats=stats,
    )


def _validate_prediction_invariants(prediction: PredictionResult, expected_loci: int) -> float:
    """Verify chr22 prediction outputs are finite, normalized, and structurally valid."""
    if prediction.n_loci != expected_loci or len(prediction.variants) != expected_loci:
        raise ValueError(
            f"Prediction locus count mismatch: expected {expected_loci}, got {prediction.n_loci}"
        )
    for variant in prediction.variants:
        if variant.chrom != "22":
            raise ValueError(f"Expected chr22 variant, got {variant.chrom!r}")
        if not math.isfinite(variant.dosage_expected):
            raise ValueError("Non-finite expected dosage in chr22 smoke evaluation")
        prob_sum = sum(variant.dosage_probs)
        if not math.isclose(prob_sum, 1.0, abs_tol=1e-3):
            raise ValueError(f"Dosage probabilities do not sum to 1.0 (got {prob_sum})")

    ancestry_sum = sum(prediction.global_ancestry.proportions.values())
    if not math.isclose(ancestry_sum, 1.0, abs_tol=1e-3):
        raise ValueError(f"Global ancestry proportions do not sum to 1.0 (got {ancestry_sum})")

    if not prediction.lai_intervals:
        raise ValueError("Expected non-empty LAI intervals for chr22 smoke evaluation")
    if any(not math.isfinite(score) for score in prediction.prs.scores):
        raise ValueError("Non-finite PRS score in chr22 smoke evaluation")

    return ancestry_sum


def run_restore_drill(
    workspace_dir: Path | None = None,
    *,
    config: RestoreDrillConfig | None = None,
    logger: StructuredLogger | None = None,
) -> RestoreDrillResult:
    """Save a safetensors checkpoint, restore into a clean workspace, and run chr22 smoke eval."""
    start_t = time.perf_counter()
    cfg = config or RestoreDrillConfig()
    log = logger if logger is not None else StructuredLogger("genoformer.ops.restore_drill")

    if workspace_dir is None:
        with tempfile.TemporaryDirectory(prefix="genoformer_restore_drill_") as tmp_dir:
            return _execute_drill(Path(tmp_dir), cfg=cfg, logger=log, start_t=start_t)
    return _execute_drill(workspace_dir, cfg=cfg, logger=log, start_t=start_t)


def _execute_drill(
    root_dir: Path,
    *,
    cfg: RestoreDrillConfig,
    logger: StructuredLogger,
    start_t: float,
) -> RestoreDrillResult:
    source_dir = root_dir / "source_registry" / "champion_ckpt"
    restored_dir = root_dir / "clean_workspace" / "restored_ckpt"
    source_dir.mkdir(parents=True, exist_ok=True)
    restored_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    backbone = GenoformerBackbone(cfg.model_config, logger=logger)
    heads = MultiTaskHeads(
        cfg.model_config,
        n_prs_traits=cfg.n_prs_traits,
        lai_window_size=cfg.lai_window_size,
        logger=logger,
    )
    backbone.eval()
    heads.eval()

    smoke_genome = build_chr22_smoke_genome(cfg.n_loci, seed=cfg.seed)
    baseline_predictor = Predictor(backbone, heads, device="cpu", logger=logger)
    baseline_pred = baseline_predictor.predict(smoke_genome, sample_id="CHR22_DRILL_0")

    combined_state: dict[str, torch.Tensor] = {}
    for name, tensor in backbone.state_dict().items():
        combined_state[f"backbone.{name}"] = tensor
    for name, tensor in heads.state_dict().items():
        combined_state[f"heads.{name}"] = tensor

    save_checkpoint(
        combined_state,
        source_dir,
        step=2000,
        epoch=1,
        config=cfg.model_config.model_dump(),
        extra_metadata={"alias": cfg.checkpoint_alias, "drill": "chr22_smoke"},
        logger=logger,
    )

    for artifact_name in (WEIGHTS_FILENAME, METADATA_FILENAME, MANIFEST_FILENAME):
        shutil.copy2(source_dir / artifact_name, restored_dir / artifact_name)

    manifest = verify_checkpoint_manifest(restored_dir, logger=logger)
    files_section = manifest["files"]
    if not isinstance(files_section, dict):
        raise TypeError("Checkpoint manifest 'files' must be a mapping")
    weights_entry = files_section[WEIGHTS_FILENAME]
    if not isinstance(weights_entry, dict):
        raise TypeError("Checkpoint manifest weights entry must be a mapping")
    weights_sha256 = str(weights_entry["sha256"])

    restored_predictor = Predictor.from_checkpoint(
        restored_dir,
        config=cfg.model_config,
        n_prs_traits=cfg.n_prs_traits,
        lai_window_size=cfg.lai_window_size,
        device="cpu",
        verify_sha256=True,
        strict=True,
        logger=logger,
    )
    restored_pred = restored_predictor.predict(smoke_genome, sample_id="CHR22_DRILL_0")

    ancestry_sum = _validate_prediction_invariants(restored_pred, cfg.n_loci)

    max_dosage_diff = max(
        abs(a.dosage_expected - b.dosage_expected)
        for a, b in zip(baseline_pred.variants, restored_pred.variants, strict=True)
    )
    max_prs_diff = max(
        abs(a - b) for a, b in zip(baseline_pred.prs.scores, restored_pred.prs.scores, strict=True)
    )

    passed = max_dosage_diff <= cfg.tolerance and max_prs_diff <= cfg.tolerance
    elapsed_s = time.perf_counter() - start_t

    logger.info(
        "Completed checkpoint restore drill",
        passed=passed,
        alias=cfg.checkpoint_alias,
        weights_sha256=weights_sha256,
        n_loci=cfg.n_loci,
        max_dosage_diff=max_dosage_diff,
        max_prs_diff=max_prs_diff,
        elapsed_s=round(elapsed_s, 4),
    )

    return RestoreDrillResult(
        passed=passed,
        checkpoint_alias=cfg.checkpoint_alias,
        weights_sha256=weights_sha256,
        n_loci=cfg.n_loci,
        max_dosage_diff=max_dosage_diff,
        max_prs_diff=max_prs_diff,
        ancestry_sum=ancestry_sum,
        lai_interval_count=len(restored_pred.lai_intervals),
        elapsed_s=elapsed_s,
        source_checkpoint_dir=source_dir,
        restored_checkpoint_dir=restored_dir,
    )
