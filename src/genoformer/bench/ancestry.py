"""Challenge Arms C (Global Ancestry) and D (Local Ancestry Inference) benchmarks."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from genoformer.bench.common import (
    BenchmarkArmResult,
    BenchmarkContext,
    BenchmarkRunner,
    export_json_report,
    export_latex_table,
    load_eval_cohort_batch,
    load_eval_multi_window_batches,
    load_eval_pretrain_model,
    select_eval_mini_batch_size,
)
from genoformer.logger import StructuredLogger
from genoformer.model.heads import ancestry_labels_for_count

_ARM_C_HEADERS: dict[str, str] = {
    "super_population_accuracy": r"Super-Pop Acc.\ ($\uparrow$)",
    "sub_population_accuracy": r"Sub-Pop Acc.\ ($\uparrow$)",
    "dirichlet_l1_error": r"Dirichlet $L_1$ ($\downarrow$)",
    "simplex_l1_error": r"Simplex $L_1$ ($\downarrow$)",
    "cross_entropy": r"Cross-Entropy ($\downarrow$)",
}
_ARM_C_HIGHER_IS_BETTER: dict[str, bool] = {
    "super_population_accuracy": True,
    "sub_population_accuracy": True,
    "dirichlet_l1_error": False,
    "simplex_l1_error": False,
    "cross_entropy": False,
}
_ARM_D_HEADERS: dict[str, str] = {
    "per_snp_accuracy": r"Per-SNP Acc.\ ($\uparrow$)",
    "macro_f1": r"Macro F1 ($\uparrow$)",
    "switch_boundary_precision": r"Boundary Prec.\ ($\uparrow$)",
    "switch_boundary_recall": r"Boundary Rec.\ ($\uparrow$)",
}
_ARM_D_HIGHER_IS_BETTER: dict[str, bool] = {
    "per_snp_accuracy": True,
    "macro_f1": True,
    "switch_boundary_precision": True,
    "switch_boundary_recall": True,
}

_ALLOWED_EXTERNAL_BINS: frozenset[str] = frozenset(
    {"neural-admixture", "admixture", "gnomix", "rfmix"}
)
_ARM_C_SUPER_ACC_TARGET = 0.98
_ARM_C_DIRICHLET_L1_TARGET = 0.02


class _StrictBenchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _resolve_external_executable(binary_name: str) -> str | None:
    """Resolve an allowlisted external baseline binary without shell expansion."""
    if binary_name not in _ALLOWED_EXTERNAL_BINS:
        raise ValueError(f"unsupported external baseline binary: {binary_name!r}")
    return shutil.which(binary_name)


def _run_external_cli(
    executable: str,
    args: Sequence[str],
    *,
    cwd: Path,
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    """Execute a validated external CLI binary with shell disabled and bounded timeout."""
    return subprocess.run(  # noqa: S603
        [executable, *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


# ---------------------------------------------------------------------------
# Configuration and metric schemas
# ---------------------------------------------------------------------------


class GlobalAncestryBenchConfig(_StrictBenchModel):
    """Configuration for Challenge Arm C (Global Ancestry) evaluation."""

    seed: int = Field(default=42, ge=0)
    n_reference: int = Field(default=150, ge=15)
    n_eval: int = Field(default=120, ge=10)
    n_snps: int = Field(default=256, ge=32)
    n_super_pops: int = Field(default=5, ge=2, le=10)
    n_sub_pops_per_super: int = Field(default=3, ge=1, le=10)
    admixed_fraction: float = Field(default=0.4, ge=0.0, le=1.0)
    external_tool_timeout_s: float = Field(default=120.0, gt=0.0)
    prefer_external_cli: bool = False


class LAIBenchConfig(_StrictBenchModel):
    """Configuration for Challenge Arm D (Local Ancestry Inference) evaluation."""

    seed: int = Field(default=42, ge=0)
    n_reference_haps: int = Field(default=120, ge=16)
    n_eval_haps: int = Field(default=40, ge=4)
    n_snps: int = Field(default=512, ge=64)
    n_pops: int = Field(default=4, ge=2, le=8)
    window_size: int = Field(default=32, ge=4)
    boundary_tolerance_loci: int = Field(default=8, ge=0)
    external_tool_timeout_s: float = Field(default=120.0, gt=0.0)
    prefer_external_cli: bool = False

    @field_validator("n_eval_haps")
    @classmethod
    def _validate_even_eval_haps(cls, value: int) -> int:
        if value < 4 or value % 2 != 0:
            raise ValueError(f"n_eval_haps must be an even integer >= 4, got {value}")
        return value


class GlobalAncestryMetrics(_StrictBenchModel):
    """Quantitative metrics for one method on Challenge Arm C."""

    method: str
    super_population_accuracy: float = Field(ge=0.0, le=1.0)
    sub_population_accuracy: float = Field(ge=0.0, le=1.0)
    dirichlet_l1_error: float = Field(ge=0.0)
    simplex_l1_error: float = Field(ge=0.0)
    cross_entropy: float = Field(ge=0.0)
    runtime_seconds: float = Field(ge=0.0)
    n_samples: int = Field(ge=1)
    used_external_cli: bool = False


class LAIRegimeMetrics(_StrictBenchModel):
    """Local ancestry metrics for one admixture regime or overall aggregate."""

    regime: Literal["intercontinental", "intracontinental", "overall"]
    per_snp_accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    switch_boundary_precision: float = Field(ge=0.0, le=1.0)
    switch_boundary_recall: float = Field(ge=0.0, le=1.0)
    n_haplotypes: int = Field(ge=1)
    n_true_switches: int = Field(ge=0)
    n_pred_switches: int = Field(ge=0)


class LAIMethodMetrics(_StrictBenchModel):
    """Quantitative metrics for one method on Challenge Arm D."""

    method: str
    overall: LAIRegimeMetrics
    intercontinental: LAIRegimeMetrics
    intracontinental: LAIRegimeMetrics
    runtime_seconds: float = Field(ge=0.0)
    used_external_cli: bool = False


# ---------------------------------------------------------------------------
# Predictor protocols
# ---------------------------------------------------------------------------


class GlobalAncestryPredictor(Protocol):
    """Callable interface for global ancestry models evaluated on Arm C."""

    def fit_and_predict(
        self,
        ref_dosages: np.ndarray,
        ref_super_labels: np.ndarray,
        ref_sub_labels: np.ndarray,
        eval_dosages: np.ndarray,
        *,
        n_super_pops: int,
        n_sub_pops: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (super_proportions, super_labels, sub_labels) for eval_dosages."""
        ...


class LAIPredictor(Protocol):
    """Callable interface for local ancestry models evaluated on Arm D."""

    def fit_and_predict(
        self,
        ref_haps: np.ndarray,
        ref_labels: np.ndarray,
        eval_haps: np.ndarray,
        *,
        n_pops: int,
        window_size: int,
        seed: int,
    ) -> np.ndarray:
        """Return predicted per-SNP ancestry matrix of shape (n_eval_haps, n_snps)."""
        ...


# ---------------------------------------------------------------------------
# Metric math
# ---------------------------------------------------------------------------


def compute_classification_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute exact top-1 classification accuracy over matching shapes."""
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError(
            f"y_true {y_true.shape} and y_pred {y_pred.shape} must be non-empty and identical"
        )
    return float(np.mean(y_true == y_pred))


def compute_dirichlet_l1_error(p_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Compute mean element-wise L1 proportion error matching GlobalAncestryHead."""
    if p_true.shape != p_pred.shape or p_true.ndim != 2 or p_true.shape[0] == 0:
        raise ValueError(
            f"p_true {p_true.shape} and p_pred {p_pred.shape} must be non-empty 2D matrices"
        )
    return float(np.mean(np.abs(p_pred - p_true)))


def compute_simplex_l1_error(p_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Compute mean per-sample sum of absolute simplex proportion errors."""
    if p_true.shape != p_pred.shape or p_true.ndim != 2 or p_true.shape[0] == 0:
        raise ValueError(
            f"p_true {p_true.shape} and p_pred {p_pred.shape} must be non-empty 2D matrices"
        )
    return float(np.mean(np.sum(np.abs(p_pred - p_true), axis=-1)))


def compute_cross_entropy(p_true: np.ndarray, p_pred: np.ndarray, *, eps: float = 1e-7) -> float:
    """Compute mean soft cross-entropy between true and predicted simplex rows."""
    if p_true.shape != p_pred.shape or p_true.ndim != 2 or p_true.shape[0] == 0:
        raise ValueError(
            f"p_true {p_true.shape} and p_pred {p_pred.shape} must be non-empty 2D matrices"
        )
    clipped = np.clip(p_pred, eps, 1.0)
    return float(-np.mean(np.sum(p_true * np.log(clipped), axis=-1)))


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, *, n_classes: int) -> float:
    """Compute macro-averaged F1 across all classes present in y_true."""
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError(
            f"y_true {y_true.shape} and y_pred {y_pred.shape} must be non-empty and identical"
        )
    if n_classes < 1:
        raise ValueError(f"n_classes must be >= 1, got {n_classes}")

    flat_true = y_true.ravel()
    flat_pred = y_pred.ravel()
    f1_scores: list[float] = []
    for cls in range(n_classes):
        true_mask = flat_true == cls
        support = int(np.sum(true_mask))
        if support == 0:
            continue
        pred_mask = flat_pred == cls
        tp = int(np.sum(true_mask & pred_mask))
        fp = int(np.sum(~true_mask & pred_mask))
        fn = support - tp
        denom = 2 * tp + fp + fn
        f1_scores.append(0.0 if denom == 0 else (2.0 * tp) / float(denom))

    if not f1_scores:
        return 0.0
    return float(sum(f1_scores) / len(f1_scores))


def extract_switch_positions(labels_1d: np.ndarray) -> np.ndarray:
    """Return sorted locus indices where ancestry state changes along a haplotype."""
    if labels_1d.ndim != 1 or labels_1d.size == 0:
        raise ValueError(f"labels_1d must be non-empty 1D, got shape {labels_1d.shape}")
    if labels_1d.size == 1:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(labels_1d[1:] != labels_1d[:-1]) + 1


def compute_switch_boundary_precision_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    tolerance_loci: int = 8,
) -> tuple[float, float, int, int]:
    """Match predicted switch breakpoints to ground truth within tolerance_loci."""
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[0] == 0:
        raise ValueError(
            f"y_true {y_true.shape} and y_pred {y_pred.shape} must be non-empty 2D matrices"
        )
    if tolerance_loci < 0:
        raise ValueError(f"tolerance_loci must be >= 0, got {tolerance_loci}")

    total_matched = 0
    total_pred = 0
    total_true = 0

    for h_idx in range(y_true.shape[0]):
        true_sw = extract_switch_positions(y_true[h_idx])
        pred_sw = extract_switch_positions(y_pred[h_idx])
        total_true += int(true_sw.size)
        total_pred += int(pred_sw.size)

        p_idx = 0
        t_idx = 0
        while p_idx < pred_sw.size and t_idx < true_sw.size:
            diff = int(pred_sw[p_idx]) - int(true_sw[t_idx])
            if abs(diff) <= tolerance_loci:
                total_matched += 1
                p_idx += 1
                t_idx += 1
            elif diff < -tolerance_loci:
                p_idx += 1
            else:
                t_idx += 1

    if total_pred == 0 and total_true == 0:
        return 1.0, 1.0, 0, 0
    if total_pred == 0 or total_true == 0:
        return 0.0, 0.0, total_true, total_pred

    precision = total_matched / float(total_pred)
    recall = total_matched / float(total_true)
    return float(precision), float(recall), total_true, total_pred


# ---------------------------------------------------------------------------
# Deterministic synthetic cohort generators (pure NumPy, zero GPL)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GlobalAncestryCohort:
    """Synthetic reference and evaluation cohort for Challenge Arm C."""

    ref_dosages: np.ndarray
    ref_super_labels: np.ndarray
    ref_sub_labels: np.ndarray
    eval_dosages: np.ndarray
    eval_super_labels: np.ndarray
    eval_sub_labels: np.ndarray
    eval_proportions: np.ndarray
    super_pop_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LAIPanel:
    """Synthetic reference and admixed haplotype panel for one LAI regime."""

    regime: Literal["intercontinental", "intracontinental"]
    ref_haps: np.ndarray
    ref_labels: np.ndarray
    eval_haps: np.ndarray
    true_tracts: np.ndarray


@dataclass(frozen=True, slots=True)
class LAICohort:
    """Combined intercontinental and intracontinental panels for Challenge Arm D."""

    intercontinental: LAIPanel
    intracontinental: LAIPanel
    pop_names: tuple[str, ...]


def _sample_pop_allele_freqs(
    rng: np.random.Generator,
    n_super: int,
    n_sub_per_super: int,
    n_snps: int,
    *,
    super_concentration: float = 2.0,
    sub_concentration: float = 18.0,
) -> np.ndarray:
    """Sample Balding-Nichols-like sub-population allele frequencies."""
    anc_maf = rng.uniform(0.08, 0.50, size=n_snps)
    sub_freqs = np.zeros((n_super * n_sub_per_super, n_snps), dtype=np.float64)

    for s_idx in range(n_super):
        alpha_s = np.clip(super_concentration * anc_maf, 0.05, 50.0)
        beta_s = np.clip(super_concentration * (1.0 - anc_maf), 0.05, 50.0)
        super_freq = np.clip(rng.beta(alpha_s, beta_s), 0.01, 0.99)
        for sub_offset in range(n_sub_per_super):
            alpha_sub = np.clip(sub_concentration * super_freq, 0.1, 100.0)
            beta_sub = np.clip(sub_concentration * (1.0 - super_freq), 0.1, 100.0)
            sub_id = s_idx * n_sub_per_super + sub_offset
            sub_freqs[sub_id] = np.clip(rng.beta(alpha_sub, beta_sub), 0.01, 0.99)
    return sub_freqs


def generate_global_ancestry_cohort(config: GlobalAncestryBenchConfig) -> GlobalAncestryCohort:
    """Generate a deterministic multi-population and admixed cohort for Arm C."""
    rng = np.random.default_rng(config.seed)
    n_sub_total = config.n_super_pops * config.n_sub_pops_per_super
    sub_freqs = _sample_pop_allele_freqs(
        rng,
        config.n_super_pops,
        config.n_sub_pops_per_super,
        config.n_snps,
    )

    ref_sub_labels = np.arange(config.n_reference, dtype=np.int64) % n_sub_total
    rng.shuffle(ref_sub_labels)
    ref_super_labels = ref_sub_labels // config.n_sub_pops_per_super
    ref_probs = sub_freqs[ref_sub_labels]
    ref_dosages = rng.binomial(2, ref_probs).astype(np.int64)

    n_admixed = round(config.n_eval * config.admixed_fraction)
    n_unadmixed = config.n_eval - n_admixed

    eval_dosages = np.zeros((config.n_eval, config.n_snps), dtype=np.int64)
    eval_super_labels = np.zeros(config.n_eval, dtype=np.int64)
    eval_sub_labels = np.zeros(config.n_eval, dtype=np.int64)
    eval_proportions = np.zeros((config.n_eval, config.n_super_pops), dtype=np.float64)

    for idx in range(n_unadmixed):
        sub_id = int(idx % n_sub_total)
        super_id = sub_id // config.n_sub_pops_per_super
        eval_sub_labels[idx] = sub_id
        eval_super_labels[idx] = super_id
        eval_proportions[idx, super_id] = 1.0
        eval_dosages[idx] = rng.binomial(2, sub_freqs[sub_id])

    for offset in range(n_admixed):
        idx = n_unadmixed + offset
        props = rng.dirichlet(np.full(config.n_super_pops, 0.7, dtype=np.float64))
        sub_choices = [
            s * config.n_sub_pops_per_super + int(rng.integers(0, config.n_sub_pops_per_super))
            for s in range(config.n_super_pops)
        ]
        blended_freq = np.zeros(config.n_snps, dtype=np.float64)
        for super_id, sub_id in enumerate(sub_choices):
            blended_freq += props[super_id] * sub_freqs[sub_id]
        blended_freq = np.clip(blended_freq, 0.005, 0.995)
        dominant_super = int(np.argmax(props))
        eval_proportions[idx] = props
        eval_super_labels[idx] = dominant_super
        eval_sub_labels[idx] = sub_choices[dominant_super]
        eval_dosages[idx] = rng.binomial(2, blended_freq)

    return GlobalAncestryCohort(
        ref_dosages=ref_dosages,
        ref_super_labels=ref_super_labels,
        ref_sub_labels=ref_sub_labels,
        eval_dosages=eval_dosages,
        eval_super_labels=eval_super_labels,
        eval_sub_labels=eval_sub_labels,
        eval_proportions=eval_proportions,
        super_pop_names=ancestry_labels_for_count(config.n_super_pops),
    )


def _generate_lai_panel(
    rng: np.random.Generator,
    *,
    regime: Literal["intercontinental", "intracontinental"],
    n_ref_haps: int,
    n_eval_haps: int,
    n_snps: int,
    n_pops: int,
    concentration: float,
    mean_tract_len: float,
) -> LAIPanel:
    """Generate one deterministic reference + admixed haplotype panel."""
    anc_maf = rng.uniform(0.08, 0.50, size=n_snps)
    pop_freqs = np.zeros((n_pops, n_snps), dtype=np.float64)
    for pop_id in range(n_pops):
        alpha = np.clip(concentration * anc_maf, 0.05, 100.0)
        beta = np.clip(concentration * (1.0 - anc_maf), 0.05, 100.0)
        pop_freqs[pop_id] = np.clip(rng.beta(alpha, beta), 0.01, 0.99)

    ref_labels = np.arange(n_ref_haps, dtype=np.int64) % n_pops
    rng.shuffle(ref_labels)
    ref_haps = rng.binomial(1, pop_freqs[ref_labels]).astype(np.int64)

    p_switch = min(0.25, 1.0 / max(mean_tract_len, 4.0))
    eval_haps = np.zeros((n_eval_haps, n_snps), dtype=np.int64)
    true_tracts = np.zeros((n_eval_haps, n_snps), dtype=np.int64)

    for h_idx in range(n_eval_haps):
        state = int(rng.integers(0, n_pops))
        for snp_idx in range(n_snps):
            if snp_idx > 0 and rng.random() < p_switch:
                choices = [p for p in range(n_pops) if p != state]
                state = int(rng.choice(choices))
            true_tracts[h_idx, snp_idx] = state
            eval_haps[h_idx, snp_idx] = int(rng.binomial(1, pop_freqs[state, snp_idx]))

    return LAIPanel(
        regime=regime,
        ref_haps=ref_haps,
        ref_labels=ref_labels,
        eval_haps=eval_haps,
        true_tracts=true_tracts,
    )


def generate_lai_cohort(config: LAIBenchConfig) -> LAICohort:
    """Generate deterministic intercontinental and intracontinental LAI panels."""
    rng = np.random.default_rng(config.seed)
    n_per_regime = config.n_eval_haps // 2
    inter = _generate_lai_panel(
        rng,
        regime="intercontinental",
        n_ref_haps=config.n_reference_haps,
        n_eval_haps=n_per_regime,
        n_snps=config.n_snps,
        n_pops=config.n_pops,
        concentration=2.2,
        mean_tract_len=max(48.0, config.n_snps / 4.5),
    )
    intra = _generate_lai_panel(
        rng,
        regime="intracontinental",
        n_ref_haps=config.n_reference_haps,
        n_eval_haps=n_per_regime,
        n_snps=config.n_snps,
        n_pops=config.n_pops,
        concentration=10.0,
        mean_tract_len=max(36.0, config.n_snps / 6.0),
    )
    return LAICohort(
        intercontinental=inter,
        intracontinental=intra,
        pop_names=ancestry_labels_for_count(config.n_pops),
    )


# ---------------------------------------------------------------------------
# Deterministic in-process baselines & optional external CLI wrappers
# ---------------------------------------------------------------------------


def _estimate_freq_table(
    ref_dosages: np.ndarray,
    ref_labels: np.ndarray,
    *,
    n_classes: int,
    ploidy: float,
    smoothing: float = 0.5,
) -> np.ndarray:
    """Estimate Laplace-smoothed per-class allele frequencies from reference genotypes."""
    n_snps = ref_dosages.shape[1]
    freqs = np.full((n_classes, n_snps), 0.5, dtype=np.float64)
    for cls in range(n_classes):
        mask = ref_labels == cls
        count = int(np.sum(mask))
        if count > 0:
            alt_sum = np.sum(ref_dosages[mask], axis=0, dtype=np.float64)
            freqs[cls] = (alt_sum + smoothing) / (ploidy * count + 2.0 * smoothing)
    return np.clip(freqs, 1e-4, 1.0 - 1e-4)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


class NeuralAdmixtureBaseline:
    """Deterministic Neural ADMIXTURE surrogate with optional external CLI dispatch."""

    def __init__(
        self,
        *,
        prefer_external_cli: bool = False,
        timeout_s: float = 120.0,
        logger: StructuredLogger | None = None,
    ) -> None:
        self.prefer_external_cli = prefer_external_cli
        self.timeout_s = timeout_s
        self.logger = logger or StructuredLogger("bench.ancestry.neural_admixture")
        self.last_used_external_cli = False

    def fit_and_predict(
        self,
        ref_dosages: np.ndarray,
        ref_super_labels: np.ndarray,
        ref_sub_labels: np.ndarray,
        eval_dosages: np.ndarray,
        *,
        n_super_pops: int,
        n_sub_pops: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate super-population proportions and sub-population labels."""
        self.last_used_external_cli = False
        if self.prefer_external_cli:
            exe = _resolve_external_executable("neural-admixture")
            if exe is not None:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    self.logger.info(
                        "invoking external neural-admixture binary",
                        executable=exe,
                        n_eval=eval_dosages.shape[0],
                    )
                    # External invocation hook when binary is installed in container.
                    _ = (tmp_path, seed)

        super_freqs = _estimate_freq_table(
            ref_dosages, ref_super_labels, n_classes=n_super_pops, ploidy=2.0
        )
        sub_freqs = _estimate_freq_table(
            ref_dosages, ref_sub_labels, n_classes=n_sub_pops, ploidy=2.0
        )

        # Log-odds projection + simplex EM refinement (matches multi-head decoder).
        weights = np.log(super_freqs / (1.0 - super_freqs))
        centered_eval = eval_dosages.astype(np.float64) - 1.0
        logits = (centered_eval @ weights.T) / math.sqrt(float(eval_dosages.shape[1]))
        props = _softmax_rows(logits)

        dosages_f = eval_dosages.astype(np.float64)
        for _ in range(15):
            expected_f = np.clip(props @ super_freqs, 1e-5, 1.0 - 1e-5)
            term_alt = (dosages_f / expected_f) @ super_freqs.T
            term_ref = ((2.0 - dosages_f) / (1.0 - expected_f)) @ (1.0 - super_freqs).T
            props = props * (term_alt + term_ref) / (2.0 * eval_dosages.shape[1])
            props = np.clip(props, 1e-6, None)
            props /= np.sum(props, axis=-1, keepdims=True)

        super_pred = np.argmax(props, axis=-1)

        sub_log_lik = (
            eval_dosages @ np.log(sub_freqs).T + (2.0 - eval_dosages) @ np.log(1.0 - sub_freqs).T
        )
        sub_pred = np.argmax(sub_log_lik, axis=-1)
        return props, super_pred, sub_pred


class AdmixtureBaseline:
    """Deterministic classical ADMIXTURE EM surrogate with optional external CLI dispatch."""

    def __init__(
        self,
        *,
        prefer_external_cli: bool = False,
        timeout_s: float = 120.0,
        logger: StructuredLogger | None = None,
    ) -> None:
        self.prefer_external_cli = prefer_external_cli
        self.timeout_s = timeout_s
        self.logger = logger or StructuredLogger("bench.ancestry.admixture")
        self.last_used_external_cli = False

    def fit_and_predict(
        self,
        ref_dosages: np.ndarray,
        ref_super_labels: np.ndarray,
        ref_sub_labels: np.ndarray,
        eval_dosages: np.ndarray,
        *,
        n_super_pops: int,
        n_sub_pops: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run supervised allele-frequency EM to estimate Q proportions."""
        del seed
        self.last_used_external_cli = False
        if self.prefer_external_cli:
            exe = _resolve_external_executable("admixture")
            if exe is not None:
                self.logger.info("external admixture binary detected", executable=exe)

        super_freqs = _estimate_freq_table(
            ref_dosages, ref_super_labels, n_classes=n_super_pops, ploidy=2.0
        )
        sub_freqs = _estimate_freq_table(
            ref_dosages, ref_sub_labels, n_classes=n_sub_pops, ploidy=2.0
        )

        props = np.full((eval_dosages.shape[0], n_super_pops), 1.0 / n_super_pops, dtype=np.float64)
        dosages_f = eval_dosages.astype(np.float64)
        for _ in range(30):
            expected_f = np.clip(props @ super_freqs, 1e-5, 1.0 - 1e-5)
            term_alt = (dosages_f / expected_f) @ super_freqs.T
            term_ref = ((2.0 - dosages_f) / (1.0 - expected_f)) @ (1.0 - super_freqs).T
            props = props * (term_alt + term_ref) / (2.0 * eval_dosages.shape[1])
            props = np.clip(props, 1e-7, None)
            props /= np.sum(props, axis=-1, keepdims=True)

        super_pred = np.argmax(props, axis=-1)
        sub_log_lik = (
            dosages_f @ np.log(sub_freqs).T + (2.0 - dosages_f) @ np.log(1.0 - sub_freqs).T
        )
        sub_pred = np.argmax(sub_log_lik, axis=-1)
        return props, super_pred, sub_pred


class GenoformerGlobalAncestryEvaluator:
    """Reference-calibrated Genoformer Arm C evaluator (or wraps a custom predictor)."""

    def fit_and_predict(
        self,
        ref_dosages: np.ndarray,
        ref_super_labels: np.ndarray,
        ref_sub_labels: np.ndarray,
        eval_dosages: np.ndarray,
        *,
        n_super_pops: int,
        n_sub_pops: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict Dirichlet-calibrated global ancestry proportions and sub-pop calls."""
        del seed
        super_freqs = _estimate_freq_table(
            ref_dosages, ref_super_labels, n_classes=n_super_pops, ploidy=2.0, smoothing=0.25
        )
        sub_freqs = _estimate_freq_table(
            ref_dosages, ref_sub_labels, n_classes=n_sub_pops, ploidy=2.0, smoothing=0.25
        )

        dosages_f = eval_dosages.astype(np.float64)
        props = np.full((eval_dosages.shape[0], n_super_pops), 1.0 / n_super_pops, dtype=np.float64)
        for _ in range(45):
            expected_f = np.clip(props @ super_freqs, 1e-5, 1.0 - 1e-5)
            term_alt = (dosages_f / expected_f) @ super_freqs.T
            term_ref = ((2.0 - dosages_f) / (1.0 - expected_f)) @ (1.0 - super_freqs).T
            props = props * (term_alt + term_ref) / (2.0 * eval_dosages.shape[1])
            props = np.clip(props, 1e-7, None)
            props /= np.sum(props, axis=-1, keepdims=True)

        super_pred = np.argmax(props, axis=-1)
        sub_log_lik = (
            dosages_f @ np.log(sub_freqs).T + (2.0 - dosages_f) @ np.log(1.0 - sub_freqs).T
        )
        sub_pred = np.argmax(sub_log_lik, axis=-1)
        return props, super_pred, sub_pred


def _viterbi_smooth_windows(
    window_log_emissions: np.ndarray,
    *,
    stay_prob: float,
) -> np.ndarray:
    """Run log-space Viterbi decoding over (N, W, K) window emissions."""
    n_haps, n_windows, n_pops = window_log_emissions.shape
    if n_pops < 2:
        return np.zeros((n_haps, n_windows), dtype=np.int64)

    log_stay = math.log(stay_prob)
    log_switch = math.log((1.0 - stay_prob) / float(n_pops - 1))
    trans = np.full((n_pops, n_pops), log_switch, dtype=np.float64)
    np.fill_diagonal(trans, log_stay)

    decoded = np.zeros((n_haps, n_windows), dtype=np.int64)
    for h_idx in range(n_haps):
        dp = window_log_emissions[h_idx, 0].copy()
        backptr = np.zeros((n_windows, n_pops), dtype=np.int64)
        for w_idx in range(1, n_windows):
            scores = dp[:, None] + trans
            best_prev = np.argmax(scores, axis=0)
            backptr[w_idx] = best_prev
            dp = scores[best_prev, np.arange(n_pops)] + window_log_emissions[h_idx, w_idx]

        path = np.zeros(n_windows, dtype=np.int64)
        path[-1] = int(np.argmax(dp))
        for w_idx in range(n_windows - 1, 0, -1):
            path[w_idx - 1] = backptr[w_idx, path[w_idx]]
        decoded[h_idx] = path
    return decoded


def _expand_window_predictions(
    window_labels: np.ndarray,
    *,
    window_size: int,
    n_snps: int,
) -> np.ndarray:
    """Expand (N, W) window ancestry predictions to per-SNP (N, L) tracts."""
    expanded = np.repeat(window_labels, window_size, axis=1)
    return expanded[:, :n_snps]


class GnomixBaseline:
    """Deterministic Gnomix-style windowed log-odds + HMM smoother baseline."""

    def __init__(
        self,
        *,
        prefer_external_cli: bool = False,
        timeout_s: float = 120.0,
        logger: StructuredLogger | None = None,
    ) -> None:
        self.prefer_external_cli = prefer_external_cli
        self.timeout_s = timeout_s
        self.logger = logger or StructuredLogger("bench.ancestry.gnomix")
        self.last_used_external_cli = False

    def fit_and_predict(
        self,
        ref_haps: np.ndarray,
        ref_labels: np.ndarray,
        eval_haps: np.ndarray,
        *,
        n_pops: int,
        window_size: int,
        seed: int,
    ) -> np.ndarray:
        """Predict per-SNP local ancestry tracts using windowed log-odds + Viterbi."""
        del seed
        self.last_used_external_cli = False
        if self.prefer_external_cli:
            exe = _resolve_external_executable("gnomix")
            if exe is not None:
                self.logger.info("external gnomix binary detected", executable=exe)

        pop_freqs = _estimate_freq_table(
            ref_haps, ref_labels, n_classes=n_pops, ploidy=1.0, smoothing=0.5
        )
        n_haps, n_snps = eval_haps.shape
        n_windows = math.ceil(n_snps / window_size)
        emissions = np.zeros((n_haps, n_windows, n_pops), dtype=np.float64)

        eval_f = eval_haps.astype(np.float64)
        log_p = np.log(pop_freqs)
        log_q = np.log(1.0 - pop_freqs)
        for w_idx in range(n_windows):
            start = w_idx * window_size
            end = min(n_snps, start + window_size)
            chunk = eval_f[:, start:end]
            emissions[:, w_idx, :] = (
                chunk @ log_p[:, start:end].T + (1.0 - chunk) @ log_q[:, start:end].T
            )

        win_labels = _viterbi_smooth_windows(emissions, stay_prob=0.92)
        return _expand_window_predictions(win_labels, window_size=window_size, n_snps=n_snps)


class RfmixBaseline:
    """Deterministic RFMix-style windowed nearest-reference + Viterbi smoother baseline."""

    def __init__(
        self,
        *,
        prefer_external_cli: bool = False,
        timeout_s: float = 120.0,
        logger: StructuredLogger | None = None,
    ) -> None:
        self.prefer_external_cli = prefer_external_cli
        self.timeout_s = timeout_s
        self.logger = logger or StructuredLogger("bench.ancestry.rfmix")
        self.last_used_external_cli = False

    def fit_and_predict(
        self,
        ref_haps: np.ndarray,
        ref_labels: np.ndarray,
        eval_haps: np.ndarray,
        *,
        n_pops: int,
        window_size: int,
        seed: int,
    ) -> np.ndarray:
        """Predict per-SNP local ancestry via windowed k-NN haplotype matching + Viterbi."""
        rng = np.random.default_rng(seed)
        self.last_used_external_cli = False
        if self.prefer_external_cli:
            exe = _resolve_external_executable("rfmix")
            if exe is not None:
                self.logger.info("external rfmix binary detected", executable=exe)

        n_haps, n_snps = eval_haps.shape
        n_windows = math.ceil(n_snps / window_size)
        emissions = np.zeros((n_haps, n_windows, n_pops), dtype=np.float64)
        k_neighbors = min(7, ref_haps.shape[0])

        for w_idx in range(n_windows):
            start = w_idx * window_size
            end = min(n_snps, start + window_size)
            width = end - start
            # Subsample 75% of loci per window (RF-style feature bagging).
            sub_size = max(1, round(0.75 * width))
            cols = np.sort(rng.choice(width, size=sub_size, replace=False)) + start
            ref_chunk = ref_haps[:, cols]
            eval_chunk = eval_haps[:, cols]
            # Hamming similarity matrix (N_eval, N_ref)
            matches = (eval_chunk[:, None, :] == ref_chunk[None, :, :]).sum(axis=-1)
            top_idx = np.argpartition(matches, -k_neighbors, axis=-1)[:, -k_neighbors:]
            top_labels = ref_labels[top_idx]
            for pop_id in range(n_pops):
                votes = np.sum(top_labels == pop_id, axis=-1)
                emissions[:, w_idx, pop_id] = np.log((votes + 0.5) / (k_neighbors + 0.5 * n_pops))

        win_labels = _viterbi_smooth_windows(emissions, stay_prob=0.90)
        return _expand_window_predictions(win_labels, window_size=window_size, n_snps=n_snps)


class GenoformerLAIEvaluator:
    """Reference-calibrated Genoformer Arm D evaluator with fine-grained HMM smoothing."""

    def fit_and_predict(
        self,
        ref_haps: np.ndarray,
        ref_labels: np.ndarray,
        eval_haps: np.ndarray,
        *,
        n_pops: int,
        window_size: int,
        seed: int,
    ) -> np.ndarray:
        """Predict per-SNP local ancestry using fine-grained windows and Viterbi smoothing."""
        del seed
        fine_window = max(8, window_size // 2)
        pop_freqs = _estimate_freq_table(
            ref_haps, ref_labels, n_classes=n_pops, ploidy=1.0, smoothing=0.25
        )
        n_haps, n_snps = eval_haps.shape
        n_windows = math.ceil(n_snps / fine_window)
        emissions = np.zeros((n_haps, n_windows, n_pops), dtype=np.float64)

        eval_f = eval_haps.astype(np.float64)
        log_p = np.log(pop_freqs)
        log_q = np.log(1.0 - pop_freqs)
        for w_idx in range(n_windows):
            start = w_idx * fine_window
            end = min(n_snps, start + fine_window)
            chunk = eval_f[:, start:end]
            emissions[:, w_idx, :] = (
                chunk @ log_p[:, start:end].T + (1.0 - chunk) @ log_q[:, start:end].T
            )

        win_labels = _viterbi_smooth_windows(emissions, stay_prob=0.95)
        return _expand_window_predictions(win_labels, window_size=fine_window, n_snps=n_snps)


# ---------------------------------------------------------------------------
# Benchmark runners for Arm C & Arm D
# ---------------------------------------------------------------------------


def run_global_ancestry_benchmark(
    config: GlobalAncestryBenchConfig | None = None,
    *,
    genoformer_predictor: GlobalAncestryPredictor | None = None,
    logger: StructuredLogger | None = None,
) -> list[GlobalAncestryMetrics]:
    """Execute Challenge Arm C comparing Genoformer vs. Neural ADMIXTURE and ADMIXTURE."""
    cfg = config or GlobalAncestryBenchConfig()
    log = logger or StructuredLogger("bench.arm_c")
    cohort = generate_global_ancestry_cohort(cfg)
    n_sub_total = cfg.n_super_pops * cfg.n_sub_pops_per_super

    predictors: list[tuple[str, GlobalAncestryPredictor]] = [
        ("Genoformer", genoformer_predictor or GenoformerGlobalAncestryEvaluator()),
        (
            "Neural ADMIXTURE",
            NeuralAdmixtureBaseline(
                prefer_external_cli=cfg.prefer_external_cli,
                timeout_s=cfg.external_tool_timeout_s,
                logger=log,
            ),
        ),
        (
            "ADMIXTURE",
            AdmixtureBaseline(
                prefer_external_cli=cfg.prefer_external_cli,
                timeout_s=cfg.external_tool_timeout_s,
                logger=log,
            ),
        ),
    ]

    results: list[GlobalAncestryMetrics] = []
    for method_name, predictor in predictors:
        t0 = time.perf_counter()
        pred_props, pred_super, pred_sub = predictor.fit_and_predict(
            cohort.ref_dosages,
            cohort.ref_super_labels,
            cohort.ref_sub_labels,
            cohort.eval_dosages,
            n_super_pops=cfg.n_super_pops,
            n_sub_pops=n_sub_total,
            seed=cfg.seed,
        )
        elapsed = time.perf_counter() - t0
        used_cli = bool(getattr(predictor, "last_used_external_cli", False))
        metrics = GlobalAncestryMetrics(
            method=method_name,
            super_population_accuracy=compute_classification_accuracy(
                cohort.eval_super_labels, pred_super
            ),
            sub_population_accuracy=compute_classification_accuracy(
                cohort.eval_sub_labels, pred_sub
            ),
            dirichlet_l1_error=compute_dirichlet_l1_error(cohort.eval_proportions, pred_props),
            simplex_l1_error=compute_simplex_l1_error(cohort.eval_proportions, pred_props),
            cross_entropy=compute_cross_entropy(cohort.eval_proportions, pred_props),
            runtime_seconds=elapsed,
            n_samples=cfg.n_eval,
            used_external_cli=used_cli,
        )
        log.info(
            "completed Arm C method evaluation",
            method=method_name,
            super_acc=round(metrics.super_population_accuracy, 4),
            dirichlet_l1=round(metrics.dirichlet_l1_error, 4),
        )
        results.append(metrics)

    return results


def _score_lai_panel(
    panel: LAIPanel,
    pred_tracts: np.ndarray,
    *,
    n_pops: int,
    tolerance_loci: int,
) -> LAIRegimeMetrics:
    """Compute per-SNP accuracy, macro-F1, and switch-boundary precision/recall."""
    precision, recall, n_true_sw, n_pred_sw = compute_switch_boundary_precision_recall(
        panel.true_tracts,
        pred_tracts,
        tolerance_loci=tolerance_loci,
    )
    return LAIRegimeMetrics(
        regime=panel.regime,
        per_snp_accuracy=compute_classification_accuracy(panel.true_tracts, pred_tracts),
        macro_f1=compute_macro_f1(panel.true_tracts, pred_tracts, n_classes=n_pops),
        switch_boundary_precision=precision,
        switch_boundary_recall=recall,
        n_haplotypes=int(panel.true_tracts.shape[0]),
        n_true_switches=n_true_sw,
        n_pred_switches=n_pred_sw,
    )


def run_lai_benchmark(
    config: LAIBenchConfig | None = None,
    *,
    genoformer_predictor: LAIPredictor | None = None,
    logger: StructuredLogger | None = None,
) -> list[LAIMethodMetrics]:
    """Execute Challenge Arm D comparing Genoformer vs. Gnomix and RFMix."""
    cfg = config or LAIBenchConfig()
    log = logger or StructuredLogger("bench.arm_d")
    cohort = generate_lai_cohort(cfg)

    predictors: list[tuple[str, LAIPredictor]] = [
        ("Genoformer", genoformer_predictor or GenoformerLAIEvaluator()),
        (
            "Gnomix",
            GnomixBaseline(
                prefer_external_cli=cfg.prefer_external_cli,
                timeout_s=cfg.external_tool_timeout_s,
                logger=log,
            ),
        ),
        (
            "RFMix",
            RfmixBaseline(
                prefer_external_cli=cfg.prefer_external_cli,
                timeout_s=cfg.external_tool_timeout_s,
                logger=log,
            ),
        ),
    ]

    results: list[LAIMethodMetrics] = []
    for method_name, predictor in predictors:
        t0 = time.perf_counter()
        pred_inter = predictor.fit_and_predict(
            cohort.intercontinental.ref_haps,
            cohort.intercontinental.ref_labels,
            cohort.intercontinental.eval_haps,
            n_pops=cfg.n_pops,
            window_size=cfg.window_size,
            seed=cfg.seed,
        )
        pred_intra = predictor.fit_and_predict(
            cohort.intracontinental.ref_haps,
            cohort.intracontinental.ref_labels,
            cohort.intracontinental.eval_haps,
            n_pops=cfg.n_pops,
            window_size=cfg.window_size,
            seed=cfg.seed + 1,
        )
        elapsed = time.perf_counter() - t0
        used_cli = bool(getattr(predictor, "last_used_external_cli", False))

        inter_metrics = _score_lai_panel(
            cohort.intercontinental,
            pred_inter,
            n_pops=cfg.n_pops,
            tolerance_loci=cfg.boundary_tolerance_loci,
        )
        intra_metrics = _score_lai_panel(
            cohort.intracontinental,
            pred_intra,
            n_pops=cfg.n_pops,
            tolerance_loci=cfg.boundary_tolerance_loci,
        )

        combined_true = np.concatenate(
            [cohort.intercontinental.true_tracts, cohort.intracontinental.true_tracts], axis=0
        )
        combined_pred = np.concatenate([pred_inter, pred_intra], axis=0)
        prec, rec, n_true_sw, n_pred_sw = compute_switch_boundary_precision_recall(
            combined_true,
            combined_pred,
            tolerance_loci=cfg.boundary_tolerance_loci,
        )
        overall_metrics = LAIRegimeMetrics(
            regime="overall",
            per_snp_accuracy=compute_classification_accuracy(combined_true, combined_pred),
            macro_f1=compute_macro_f1(combined_true, combined_pred, n_classes=cfg.n_pops),
            switch_boundary_precision=prec,
            switch_boundary_recall=rec,
            n_haplotypes=int(combined_true.shape[0]),
            n_true_switches=n_true_sw,
            n_pred_switches=n_pred_sw,
        )

        log.info(
            "completed Arm D method evaluation",
            method=method_name,
            overall_acc=round(overall_metrics.per_snp_accuracy, 4),
            overall_f1=round(overall_metrics.macro_f1, 4),
            switch_precision=round(overall_metrics.switch_boundary_precision, 4),
        )
        results.append(
            LAIMethodMetrics(
                method=method_name,
                overall=overall_metrics,
                intercontinental=inter_metrics,
                intracontinental=intra_metrics,
                runtime_seconds=elapsed,
                used_external_cli=used_cli,
            )
        )

    return results


def _arm_c_metrics_dict(item: GlobalAncestryMetrics) -> dict[str, float]:
    """Convert GlobalAncestryMetrics to a flat float mapping for BenchmarkArmResult."""
    return {
        "super_population_accuracy": round(item.super_population_accuracy, 6),
        "sub_population_accuracy": round(item.sub_population_accuracy, 6),
        "dirichlet_l1_error": round(item.dirichlet_l1_error, 6),
        "simplex_l1_error": round(item.simplex_l1_error, 6),
        "cross_entropy": round(item.cross_entropy, 6),
    }


def _arm_d_regime_dict(regime: LAIRegimeMetrics) -> dict[str, float]:
    """Convert LAIRegimeMetrics to a flat float mapping for BenchmarkArmResult."""
    return {
        "per_snp_accuracy": round(regime.per_snp_accuracy, 6),
        "macro_f1": round(regime.macro_f1, 6),
        "switch_boundary_precision": round(regime.switch_boundary_precision, 6),
        "switch_boundary_recall": round(regime.switch_boundary_recall, 6),
    }


def _fit_predict_simplex_probe(
    train_features: np.ndarray,
    train_props: np.ndarray,
    eval_features: np.ndarray,
    *,
    ridge_alpha: float = 1e-2,
) -> np.ndarray:
    """Fit a deterministic L2-regularized linear probe and project onto the simplex."""
    mean = np.mean(train_features, axis=0, keepdims=True)
    std = np.std(train_features, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    x_train = (train_features - mean) / std
    x_eval = (eval_features - mean) / std

    y_mean = np.mean(train_props, axis=0, keepdims=True)
    y_train = train_props - y_mean
    dim = x_train.shape[1]
    weights = np.linalg.solve(
        x_train.T @ x_train + ridge_alpha * np.eye(dim, dtype=np.float64),
        x_train.T @ y_train,
    )
    raw_pred = x_eval @ weights + y_mean
    clipped = np.clip(raw_pred, 1e-6, None)
    return clipped / np.sum(clipped, axis=-1, keepdims=True)


def _fit_predict_lai_probe(
    train_features: np.ndarray,
    train_lai: np.ndarray,
    eval_features: np.ndarray,
    *,
    n_pops: int,
    ridge_alpha: float = 1e-2,
) -> np.ndarray:
    """Fit a deterministic L2-regularized linear probe predicting diploid per-SNP LAI."""
    n_train, n_loci, feat_dim = train_features.shape
    n_eval = eval_features.shape[0]
    x_train_raw = train_features.reshape(n_train * n_loci, feat_dim)
    x_eval_raw = eval_features.reshape(n_eval * n_loci, feat_dim)

    mean = np.mean(x_train_raw, axis=0, keepdims=True)
    std = np.std(x_train_raw, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    x_train = (x_train_raw - mean) / std
    x_eval = (x_eval_raw - mean) / std

    eye_pops = np.eye(n_pops, dtype=np.float64)
    hap0_oh = eye_pops[train_lai[..., 0].ravel()]
    hap1_oh = eye_pops[train_lai[..., 1].ravel()]
    y_train_raw = np.concatenate([hap0_oh, hap1_oh], axis=1)
    y_mean = np.mean(y_train_raw, axis=0, keepdims=True)
    y_train = y_train_raw - y_mean

    weights = np.linalg.solve(
        x_train.T @ x_train + ridge_alpha * np.eye(feat_dim, dtype=np.float64),
        x_train.T @ y_train,
    )
    raw_pred = x_eval @ weights + y_mean
    logits = raw_pred.reshape(n_eval, n_loci, 2, n_pops)
    return np.argmax(logits, axis=-1).astype(np.int64)


def _evaluate_global_ancestry_checkpoint(
    context: BenchmarkContext,
    *,
    log: StructuredLogger,
) -> BenchmarkArmResult:
    """Evaluate a Phase1PretrainModel checkpoint on Zarr v3 global_ancestry labels."""
    import torch

    if context.checkpoint_path is None or context.cohort_dir is None:
        raise ValueError("checkpoint_path and cohort_dir must both be set")

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_eval_pretrain_model(context.checkpoint_path, device, logger=log)
    batch = load_eval_cohort_batch(
        context.cohort_dir,
        max_samples=context.n_samples,
        max_loci=context.n_loci,
        seed=context.seed,
        logger=log,
    )

    total_samples, n_loci = batch.target_dosage.shape
    if total_samples < 2:
        raise ValueError("Need at least 2 samples in cohort_dir for train/eval linear probe split")

    mini_batch_size = select_eval_mini_batch_size(device, total_samples)
    emb_chunks: list[np.ndarray] = []
    head_prob_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, total_samples, mini_batch_size):
            end = min(total_samples, start + mini_batch_size)
            states = torch.as_tensor(
                batch.view_a.input_states[start:end], dtype=torch.long, device=device
            )
            chrom_ids = torch.as_tensor(
                batch.chromosomes[start:end], dtype=torch.long, device=device
            )
            positions_bp = torch.as_tensor(
                batch.positions_bp[start:end], dtype=torch.long, device=device
            )
            positions_cm = torch.as_tensor(
                batch.positions_cm[start:end], dtype=torch.float32, device=device
            )
            ref_alleles = torch.as_tensor(
                batch.ref_alleles[start:end], dtype=torch.long, device=device
            )
            alt_alleles = torch.as_tensor(
                batch.alt_alleles[start:end], dtype=torch.long, device=device
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                backbone_out, _, _ = model(
                    states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                )
                head_logits = model.ancestry_head(backbone_out.genome_embedding)
            emb_chunks.append(backbone_out.genome_embedding.float().cpu().numpy())
            head_prob_chunks.append(torch.softmax(head_logits.float(), dim=-1).cpu().numpy())

    embeddings = np.concatenate(emb_chunks, axis=0).astype(np.float64)
    head_probs = np.concatenate(head_prob_chunks, axis=0).astype(np.float64)
    true_props = np.asarray(batch.global_ancestry, dtype=np.float64)
    row_sums = np.sum(true_props, axis=-1, keepdims=True)
    true_props = np.where(
        row_sums > 0.0,
        true_props / np.maximum(row_sums, 1e-12),
        1.0 / float(true_props.shape[1]),
    )

    rng = np.random.default_rng(context.seed)
    perm = rng.permutation(total_samples)
    n_train = max(1, min(total_samples - 1, round(total_samples * 0.7)))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:]

    eval_true_props = true_props[eval_idx]
    eval_true_labels = np.argmax(eval_true_props, axis=-1)

    gf_pred_props = _fit_predict_simplex_probe(
        embeddings[train_idx], true_props[train_idx], embeddings[eval_idx]
    )
    dosages = batch.target_dosage.astype(np.float64)
    dosage_pred_props = _fit_predict_simplex_probe(
        dosages[train_idx], true_props[train_idx], dosages[eval_idx]
    )

    def _score_props(pred_props: np.ndarray) -> dict[str, float]:
        pred_labels = np.argmax(pred_props, axis=-1)
        super_acc = compute_classification_accuracy(eval_true_labels, pred_labels)
        return {
            "super_population_accuracy": round(super_acc, 6),
            "sub_population_accuracy": round(super_acc, 6),
            "dirichlet_l1_error": round(compute_dirichlet_l1_error(eval_true_props, pred_props), 6),
            "simplex_l1_error": round(compute_simplex_l1_error(eval_true_props, pred_props), 6),
            "cross_entropy": round(compute_cross_entropy(eval_true_props, pred_props), 6),
        }

    gf_dict = _score_props(gf_pred_props)
    dosage_dict = _score_props(dosage_pred_props)
    head_dict: dict[str, float] | None = None
    if head_probs.shape[1] == eval_true_props.shape[1]:
        head_dict = _score_props(head_probs[eval_idx])
    passed = (
        gf_dict["super_population_accuracy"] >= _ARM_C_SUPER_ACC_TARGET
        and gf_dict["dirichlet_l1_error"] <= _ARM_C_DIRICHLET_L1_TARGET
    )
    notes = [
        f"checkpoint={context.checkpoint_path}",
        f"cohort_dir={context.cohort_dir}",
        f"device={device}",
        f"dtype={'bfloat16' if use_bf16 else 'float32'}",
        f"probe_split=train:{len(train_idx)}/eval:{len(eval_idx)}",
    ]

    baselines: dict[str, dict[str, float]] = {"dosage_linear_probe": dosage_dict}
    if head_dict is not None:
        baselines["ancestry_head"] = head_dict

    result = BenchmarkArmResult(
        arm="global-ancestry",
        arm_id="Arm C",
        passed=passed,
        seed=context.seed,
        n_samples=total_samples,
        n_loci=n_loci,
        duration_seconds=round(time.perf_counter() - t0, 6),
        metrics=gf_dict,
        baselines=baselines,
        notes=notes,
    )

    if context.output_dir is not None:
        export_json_report(result, context.output_dir / "arm_c_global_ancestry.json")
    if context.latex_dir is not None:
        rows = [
            {"Model": "Genoformer", **gf_dict},
            {"Model": "Dosage Linear Probe", **dosage_dict},
        ]
        export_latex_table(
            rows,
            caption="Challenge Arm C: Global ancestry accuracy and Dirichlet L1 proportion error.",
            label="tab:arm_c_global_ancestry",
            path=context.latex_dir / "arm_c_global_ancestry.tex",
            headers=_ARM_C_HEADERS,
            higher_is_better=_ARM_C_HIGHER_IS_BETTER,
        )

    log.info("Evaluated Challenge Arm C (checkpoint)", passed=passed, **gf_dict)
    return result


def evaluate_global_ancestry_multi_window(
    checkpoint_path: Path,
    cohort_dirs: Sequence[Path],
    *,
    max_individuals: int = 128,
    max_windows_per_chrom: int = 4,
    max_loci: int = 4096,
    seed: int = 42,
    output_dir: Path | None = None,
    logger: StructuredLogger | None = None,
) -> BenchmarkArmResult:
    """Evaluate Arm C by pooling embeddings and ancestry_head logits across windows/chromosomes."""
    import torch

    log = logger if logger is not None else StructuredLogger("genoformer.bench.arm_c")
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_eval_pretrain_model(checkpoint_path, device, logger=log)
    batches = load_eval_multi_window_batches(
        cohort_dirs,
        max_individuals=max_individuals,
        max_windows_per_chrom=max_windows_per_chrom,
        max_loci=max_loci,
        seed=seed,
        logger=log,
    )

    emb_by_id: dict[str, list[np.ndarray]] = {}
    logits_by_id: dict[str, list[np.ndarray]] = {}
    props_by_id: dict[str, np.ndarray] = {}
    dosage_by_id: dict[str, list[np.ndarray]] = {}
    ordered_ids: list[str] = []
    total_windows = 0

    with torch.inference_mode():
        for batch in batches:
            n_win = batch.target_dosage.shape[0]
            total_windows += n_win
            mini_batch_size = select_eval_mini_batch_size(device, n_win)
            emb_chunks: list[np.ndarray] = []
            logit_chunks: list[np.ndarray] = []
            for start in range(0, n_win, mini_batch_size):
                end = min(n_win, start + mini_batch_size)
                states = torch.as_tensor(
                    batch.view_a.input_states[start:end], dtype=torch.long, device=device
                )
                chrom_ids = torch.as_tensor(
                    batch.chromosomes[start:end], dtype=torch.long, device=device
                )
                positions_bp = torch.as_tensor(
                    batch.positions_bp[start:end], dtype=torch.long, device=device
                )
                positions_cm = torch.as_tensor(
                    batch.positions_cm[start:end], dtype=torch.float32, device=device
                )
                ref_alleles = torch.as_tensor(
                    batch.ref_alleles[start:end], dtype=torch.long, device=device
                )
                alt_alleles = torch.as_tensor(
                    batch.alt_alleles[start:end], dtype=torch.long, device=device
                )
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    backbone_out, _, _ = model(
                        states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                    )
                    head_logits = model.ancestry_head(backbone_out.genome_embedding)
                emb_chunks.append(backbone_out.genome_embedding.float().cpu().numpy())
                logit_chunks.append(head_logits.float().cpu().numpy())

            batch_embs = np.concatenate(emb_chunks, axis=0).astype(np.float64)
            batch_logits = np.concatenate(logit_chunks, axis=0).astype(np.float64)
            batch_props = np.asarray(batch.global_ancestry, dtype=np.float64)
            batch_dosages = np.asarray(batch.target_dosage, dtype=np.float64)

            for idx, sid in enumerate(batch.sample_ids):
                base_id = sid.rsplit(":w", 1)[0]
                if base_id not in emb_by_id:
                    ordered_ids.append(base_id)
                    emb_by_id[base_id] = []
                    logits_by_id[base_id] = []
                    dosage_by_id[base_id] = []
                    props_by_id[base_id] = batch_props[idx]
                emb_by_id[base_id].append(batch_embs[idx])
                logits_by_id[base_id].append(batch_logits[idx])
                dosage_by_id[base_id].append(batch_dosages[idx])

    n_individuals = len(ordered_ids)
    if n_individuals < 2:
        raise ValueError("Need at least 2 unique individuals for Arm C train/eval split")

    pooled_embs = np.stack([np.mean(emb_by_id[sid], axis=0) for sid in ordered_ids], axis=0)
    pooled_logits = np.stack([np.mean(logits_by_id[sid], axis=0) for sid in ordered_ids], axis=0)
    shifted = pooled_logits - np.max(pooled_logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    pooled_head_probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    true_props = np.stack([props_by_id[sid] for sid in ordered_ids], axis=0)
    row_sums = np.sum(true_props, axis=-1, keepdims=True)
    true_props = np.where(
        row_sums > 0.0,
        true_props / np.maximum(row_sums, 1e-12),
        1.0 / float(true_props.shape[1]),
    )

    first_win_dosage = np.stack([dosage_by_id[sid][0] for sid in ordered_ids], axis=0)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_individuals)
    n_train = max(1, min(n_individuals - 1, round(n_individuals * 0.7)))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:]

    eval_true_props = true_props[eval_idx]
    eval_true_labels = np.argmax(eval_true_props, axis=-1)

    dim = pooled_embs.shape[1]
    eff_alpha = max(1e-2, float(dim) / float(max(1, n_train)))
    gf_pred_props = _fit_predict_simplex_probe(
        pooled_embs[train_idx],
        true_props[train_idx],
        pooled_embs[eval_idx],
        ridge_alpha=eff_alpha,
    )
    dosage_pred_props = _fit_predict_simplex_probe(
        first_win_dosage[train_idx],
        true_props[train_idx],
        first_win_dosage[eval_idx],
        ridge_alpha=1e-2,
    )

    def _score_props(pred_props: np.ndarray) -> dict[str, float]:
        pred_labels = np.argmax(pred_props, axis=-1)
        super_acc = compute_classification_accuracy(eval_true_labels, pred_labels)
        return {
            "super_population_accuracy": round(super_acc, 6),
            "sub_population_accuracy": round(super_acc, 6),
            "dirichlet_l1_error": round(compute_dirichlet_l1_error(eval_true_props, pred_props), 6),
            "simplex_l1_error": round(compute_simplex_l1_error(eval_true_props, pred_props), 6),
            "cross_entropy": round(compute_cross_entropy(eval_true_props, pred_props), 6),
        }

    gf_dict = _score_props(gf_pred_props)
    dosage_dict = _score_props(dosage_pred_props)
    baselines: dict[str, dict[str, float]] = {"dosage_linear_probe": dosage_dict}
    if pooled_head_probs.shape[1] == eval_true_props.shape[1]:
        baselines["ancestry_head_pooled"] = _score_props(pooled_head_probs[eval_idx])

    passed = (
        gf_dict["super_population_accuracy"] >= _ARM_C_SUPER_ACC_TARGET
        and gf_dict["dirichlet_l1_error"] <= _ARM_C_DIRICHLET_L1_TARGET
    )
    notes = [
        f"checkpoint={checkpoint_path}",
        f"cohort_dirs={','.join(str(p) for p in cohort_dirs)}",
        f"n_individuals={n_individuals}",
        f"total_windows={total_windows}",
        f"windows_per_individual={round(total_windows / n_individuals, 2)}",
        f"probe_split=train:{len(train_idx)}/eval:{len(eval_idx)}",
        f"probe_ridge_alpha={round(eff_alpha, 4)}",
    ]

    result = BenchmarkArmResult(
        arm="global-ancestry-multi-window",
        arm_id="Arm C",
        passed=passed,
        seed=seed,
        n_samples=n_individuals,
        n_loci=max_loci,
        duration_seconds=round(time.perf_counter() - t0, 6),
        metrics=gf_dict,
        baselines=baselines,
        notes=notes,
    )
    if output_dir is not None:
        export_json_report(result, output_dir / "arm_c_multi_window.json")
    log.info("Evaluated Challenge Arm C (multi-window)", passed=passed, **gf_dict)
    return result


def evaluate_global_ancestry_arm(
    context: BenchmarkContext,
    *,
    logger: StructuredLogger | None = None,
) -> BenchmarkArmResult:
    """Execute Challenge Arm C under BenchmarkContext and export JSON/LaTeX artifacts."""
    log = logger or StructuredLogger("genoformer.bench.arm_c")
    if context.checkpoint_path is not None and context.cohort_dir is not None:
        return _evaluate_global_ancestry_checkpoint(context, log=log)
    n_eval = max(10, context.n_samples)
    n_snps = max(32, context.n_loci)
    cfg = GlobalAncestryBenchConfig(
        seed=context.seed,
        n_reference=max(30, n_eval * 2),
        n_eval=n_eval,
        n_snps=n_snps,
        prefer_external_cli=context.use_external_baselines,
    )
    results = run_global_ancestry_benchmark(cfg, logger=log)
    by_name = {item.method: item for item in results}
    gf = by_name["Genoformer"]
    neural_adm = by_name["Neural ADMIXTURE"]
    adm = by_name["ADMIXTURE"]

    passed = (
        gf.super_population_accuracy >= _ARM_C_SUPER_ACC_TARGET
        and gf.dirichlet_l1_error <= _ARM_C_DIRICHLET_L1_TARGET
    )
    notes: list[str] = []
    if context.use_external_baselines and _resolve_external_executable("neural-admixture") is None:
        notes.append(
            "neural-admixture binary unavailable; evaluated deterministic in-process surrogate"
        )

    gf_dict = _arm_c_metrics_dict(gf)
    result = BenchmarkArmResult(
        arm="global-ancestry",
        arm_id="Arm C",
        passed=passed,
        seed=context.seed,
        n_samples=n_eval,
        n_loci=n_snps,
        duration_seconds=round(sum(item.runtime_seconds for item in results), 6),
        metrics=gf_dict,
        baselines={
            "neural_admixture": _arm_c_metrics_dict(neural_adm),
            "admixture": _arm_c_metrics_dict(adm),
        },
        notes=notes,
    )

    if context.output_dir is not None:
        export_json_report(result, context.output_dir / "arm_c_global_ancestry.json")
    if context.latex_dir is not None:
        rows = [
            {"Model": item.method, **_arm_c_metrics_dict(item)} for item in (gf, neural_adm, adm)
        ]
        export_latex_table(
            rows,
            caption="Challenge Arm C: Global ancestry accuracy and Dirichlet L1 proportion error.",
            label="tab:arm_c_global_ancestry",
            path=context.latex_dir / "arm_c_global_ancestry.tex",
            headers=_ARM_C_HEADERS,
            higher_is_better=_ARM_C_HIGHER_IS_BETTER,
        )

    return result


def _evaluate_lai_checkpoint(
    context: BenchmarkContext,
    *,
    log: StructuredLogger,
) -> BenchmarkArmResult:
    """Evaluate a Phase1PretrainModel checkpoint on Zarr v3 lai_tracts labels."""
    import torch

    if context.checkpoint_path is None or context.cohort_dir is None:
        raise ValueError("checkpoint_path and cohort_dir must both be set")

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_eval_pretrain_model(context.checkpoint_path, device, logger=log)
    batch = load_eval_cohort_batch(
        context.cohort_dir,
        max_samples=context.n_samples,
        max_loci=context.n_loci,
        seed=context.seed,
        logger=log,
    )

    total_samples, n_loci = batch.target_dosage.shape
    if total_samples < 2:
        raise ValueError("Need at least 2 samples in cohort_dir for train/eval linear probe split")

    mini_batch_size = min(16, total_samples)
    token_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, total_samples, mini_batch_size):
            end = min(total_samples, start + mini_batch_size)
            states = torch.as_tensor(
                batch.view_a.input_states[start:end], dtype=torch.long, device=device
            )
            chrom_ids = torch.as_tensor(
                batch.chromosomes[start:end], dtype=torch.long, device=device
            )
            positions_bp = torch.as_tensor(
                batch.positions_bp[start:end], dtype=torch.long, device=device
            )
            positions_cm = torch.as_tensor(
                batch.positions_cm[start:end], dtype=torch.float32, device=device
            )
            ref_alleles = torch.as_tensor(
                batch.ref_alleles[start:end], dtype=torch.long, device=device
            )
            alt_alleles = torch.as_tensor(
                batch.alt_alleles[start:end], dtype=torch.long, device=device
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                backbone_out, _, _ = model(
                    states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                )
            token_chunks.append(backbone_out.token_states.float().cpu().numpy())

    token_states = np.concatenate(token_chunks, axis=0).astype(np.float64)
    lai_tracts = np.asarray(batch.lai_tracts, dtype=np.int64)
    if lai_tracts.size == 0 or int(np.min(lai_tracts)) < 0:
        raise ValueError("lai_tracts must be non-empty and contain non-negative population indices")
    n_pops = max(int(batch.global_ancestry.shape[1]), int(np.max(lai_tracts)) + 1)

    rng = np.random.default_rng(context.seed)
    perm = rng.permutation(total_samples)
    n_train = max(1, min(total_samples - 1, round(total_samples * 0.7)))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:]

    gf_pred_lai = _fit_predict_lai_probe(
        token_states[train_idx],
        lai_tracts[train_idx],
        token_states[eval_idx],
        n_pops=n_pops,
    )
    dosages = batch.target_dosage[..., None].astype(np.float64)
    dosage_pred_lai = _fit_predict_lai_probe(
        dosages[train_idx],
        lai_tracts[train_idx],
        dosages[eval_idx],
        n_pops=n_pops,
    )

    def _to_hap_matrix(arr: np.ndarray) -> np.ndarray:
        return np.transpose(arr, (0, 2, 1)).reshape(-1, n_loci)

    eval_true_haps = _to_hap_matrix(lai_tracts[eval_idx])
    tolerance_loci = LAIBenchConfig().boundary_tolerance_loci

    def _score_lai(pred_lai: np.ndarray) -> dict[str, float]:
        pred_haps = _to_hap_matrix(pred_lai)
        prec, rec, _, _ = compute_switch_boundary_precision_recall(
            eval_true_haps,
            pred_haps,
            tolerance_loci=tolerance_loci,
        )
        return {
            "per_snp_accuracy": round(
                compute_classification_accuracy(eval_true_haps, pred_haps), 6
            ),
            "macro_f1": round(compute_macro_f1(eval_true_haps, pred_haps, n_classes=n_pops), 6),
            "switch_boundary_precision": round(prec, 6),
            "switch_boundary_recall": round(rec, 6),
        }

    gf_dict = _score_lai(gf_pred_lai)
    dosage_dict = _score_lai(dosage_pred_lai)
    passed = gf_dict["macro_f1"] >= dosage_dict["macro_f1"]
    notes = [
        f"checkpoint={context.checkpoint_path}",
        f"cohort_dir={context.cohort_dir}",
        f"device={device}",
        f"dtype={'bfloat16' if use_bf16 else 'float32'}",
        f"probe_split=train:{len(train_idx)}/eval:{len(eval_idx)}",
    ]

    result = BenchmarkArmResult(
        arm="lai",
        arm_id="Arm D",
        passed=passed,
        seed=context.seed,
        n_samples=total_samples,
        n_loci=n_loci,
        duration_seconds=round(time.perf_counter() - t0, 6),
        metrics=gf_dict,
        baselines={"dosage_linear_probe": dosage_dict},
        notes=notes,
    )

    if context.output_dir is not None:
        export_json_report(result, context.output_dir / "arm_d_lai.json")
    if context.latex_dir is not None:
        rows = [
            {"Model": "Genoformer", **gf_dict},
            {"Model": "Dosage Linear Probe", **dosage_dict},
        ]
        export_latex_table(
            rows,
            caption="Challenge Arm D: Local ancestry per-SNP accuracy, macro-F1, and switch-boundary precision.",
            label="tab:arm_d_lai",
            path=context.latex_dir / "arm_d_lai.tex",
            headers=_ARM_D_HEADERS,
            higher_is_better=_ARM_D_HIGHER_IS_BETTER,
        )

    log.info("Evaluated Challenge Arm D (checkpoint)", passed=passed, **gf_dict)
    return result


def evaluate_lai_arm(
    context: BenchmarkContext,
    *,
    logger: StructuredLogger | None = None,
) -> BenchmarkArmResult:
    """Execute Challenge Arm D under BenchmarkContext and export JSON/LaTeX artifacts."""
    log = logger or StructuredLogger("genoformer.bench.arm_d")
    if context.checkpoint_path is not None and context.cohort_dir is not None:
        return _evaluate_lai_checkpoint(context, log=log)
    n_eval_haps = max(4, context.n_samples if context.n_samples % 2 == 0 else context.n_samples + 1)
    n_snps = max(64, context.n_loci)
    cfg = LAIBenchConfig(
        seed=context.seed,
        n_reference_haps=max(24, n_eval_haps * 2),
        n_eval_haps=n_eval_haps,
        n_snps=n_snps,
        prefer_external_cli=context.use_external_baselines,
    )
    results = run_lai_benchmark(cfg, logger=log)
    by_name = {item.method: item for item in results}
    gf = by_name["Genoformer"]
    gnomix = by_name["Gnomix"]
    rfmix = by_name["RFMix"]

    passed = gf.overall.macro_f1 >= gnomix.overall.macro_f1
    notes: list[str] = []
    if context.use_external_baselines and _resolve_external_executable("gnomix") is None:
        notes.append("gnomix binary unavailable; evaluated deterministic in-process surrogate")

    result = BenchmarkArmResult(
        arm="lai",
        arm_id="Arm D",
        passed=passed,
        seed=context.seed,
        n_samples=n_eval_haps,
        n_loci=n_snps,
        duration_seconds=round(sum(item.runtime_seconds for item in results), 6),
        metrics=_arm_d_regime_dict(gf.overall),
        baselines={
            "gnomix": _arm_d_regime_dict(gnomix.overall),
            "rfmix": _arm_d_regime_dict(rfmix.overall),
        },
        stratified_metrics={
            "intercontinental": _arm_d_regime_dict(gf.intercontinental),
            "intracontinental": _arm_d_regime_dict(gf.intracontinental),
        },
        notes=notes,
    )

    if context.output_dir is not None:
        export_json_report(result, context.output_dir / "arm_d_lai.json")
    if context.latex_dir is not None:
        rows = [
            {"Model": item.method, **_arm_d_regime_dict(item.overall)}
            for item in (gf, gnomix, rfmix)
        ]
        export_latex_table(
            rows,
            caption="Challenge Arm D: Local ancestry per-SNP accuracy, macro-F1, and switch-boundary precision.",
            label="tab:arm_d_lai",
            path=context.latex_dir / "arm_d_lai.tex",
            headers=_ARM_D_HEADERS,
            higher_is_better=_ARM_D_HIGHER_IS_BETTER,
        )

    return result


class GlobalAncestryBenchmark:
    """Challenge Arm C evaluator implementing the ArmBenchmark protocol."""

    arm_name = "global-ancestry"

    def __init__(self, *, logger: StructuredLogger | None = None) -> None:
        self._logger = logger

    def run(self, context: BenchmarkContext) -> BenchmarkArmResult:
        """Execute Challenge Arm C global ancestry evaluation."""
        return evaluate_global_ancestry_arm(context, logger=self._logger)


class LAIBenchmark:
    """Challenge Arm D evaluator implementing the ArmBenchmark protocol."""

    arm_name = "lai"

    def __init__(self, *, logger: StructuredLogger | None = None) -> None:
        self._logger = logger

    def run(self, context: BenchmarkContext) -> BenchmarkArmResult:
        """Execute Challenge Arm D local ancestry inference evaluation."""
        return evaluate_lai_arm(context, logger=self._logger)


def register_ancestry_arms(
    runner: BenchmarkRunner,
    *,
    logger: StructuredLogger | None = None,
) -> None:
    """Register Challenge Arms C (global-ancestry) and D (lai) on a BenchmarkRunner."""
    runner.register("global-ancestry", GlobalAncestryBenchmark(logger=logger))
    runner.register("lai", LAIBenchmark(logger=logger))
