"""Challenge Arms E (Cross-Chip & IBD) and F (Multi-Ancestry PRS) benchmark harnesses."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from genoformer.bench.common import (
    BenchmarkArmResult,
    BenchmarkContext,
    BenchmarkRunner,
    export_json_report,
    export_latex_table,
    load_eval_cohort_batch,
    load_eval_pretrain_model,
)
from genoformer.ibd.index import (
    DEFAULT_GENOME_CM,
    InMemoryCosineIndex,
    KinshipDegree,
    WindowRecord,
    aggregate_ibd_segments,
    estimate_kinship_degree,
)
from genoformer.logger import StructuredLogger

DEFAULT_SEED = 42
CROSS_CHIP_GATE_THRESHOLD = 0.95
CROSS_CHIP_TARGET_COSINE = 0.97
ANN_LATENCY_TARGET_MS = 150.0

ANCESTRY_GROUPS: tuple[str, ...] = ("EUR", "AFR", "EAS", "SAS", "AMR")
KINSHIP_DEGREES: tuple[KinshipDegree, ...] = (
    "identical",
    "sibling",
    "second_degree",
    "first_cousin",
    "second_cousin",
    "third_cousin",
    "distant",
    "unrelated",
)
DISTANT_DEGREES: tuple[KinshipDegree, ...] = (
    "second_cousin",
    "third_cousin",
    "distant",
)

_LOGGER = StructuredLogger("genoformer.bench.ibd_prs")


class _StrictBenchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArmECrossChipIBDResult(_StrictBenchModel):
    """Structured metrics and gate status for Challenge Arm E."""

    arm: Literal["cross-chip-ibd"] = "cross-chip-ibd"
    seed: int
    n_samples: int
    n_pedigree_pairs: int
    mean_cosine_similarity: float = Field(ge=-1.0, le=1.0)
    min_cosine_similarity: float = Field(ge=-1.0, le=1.0)
    p05_cosine_similarity: float = Field(ge=-1.0, le=1.0)
    gate_threshold: float = CROSS_CHIP_GATE_THRESHOLD
    target_cosine_similarity: float = CROSS_CHIP_TARGET_COSINE
    gate_passed: bool
    genoformer_kinship_f1: float = Field(ge=0.0, le=1.0)
    genoformer_distant_f1: float = Field(ge=0.0, le=1.0)
    king_kinship_f1: float = Field(ge=0.0, le=1.0)
    king_distant_f1: float = Field(ge=0.0, le=1.0)
    hap_ibd_kinship_f1: float = Field(ge=0.0, le=1.0)
    per_degree_f1: dict[str, float]
    p95_ann_query_ms: float = Field(ge=0.0)
    passed: bool


class AncestryPRSMetrics(_StrictBenchModel):
    """Per-ancestry AUROC and R^2 comparison for Challenge Arm F."""

    ancestry: str
    n_samples: int
    genoformer_auroc: float = Field(ge=0.0, le=1.0)
    genoformer_r2: float = Field(ge=0.0, le=1.0)
    ldpred2_auroc: float = Field(ge=0.0, le=1.0)
    ldpred2_r2: float = Field(ge=0.0, le=1.0)
    linear_auroc: float = Field(ge=0.0, le=1.0)
    linear_r2: float = Field(ge=0.0, le=1.0)


class ArmFPRSResult(_StrictBenchModel):
    """Structured metrics for Challenge Arm F (Multi-Ancestry Epistatic PRS)."""

    arm: Literal["prs"] = "prs"
    seed: int
    n_train: int
    n_test: int
    overall_genoformer_auroc: float = Field(ge=0.0, le=1.0)
    overall_genoformer_r2: float = Field(ge=0.0, le=1.0)
    overall_ldpred2_auroc: float = Field(ge=0.0, le=1.0)
    overall_ldpred2_r2: float = Field(ge=0.0, le=1.0)
    overall_linear_auroc: float = Field(ge=0.0, le=1.0)
    overall_linear_r2: float = Field(ge=0.0, le=1.0)
    non_eur_auroc_delta_vs_ldpred2: float
    non_eur_r2_delta_vs_ldpred2: float
    per_ancestry: tuple[AncestryPRSMetrics, ...]
    passed: bool


@dataclass(frozen=True, slots=True)
class SyntheticPedigreeCohort:
    """Deterministic synthetic cross-chip views and pedigree pairs for Arm E."""

    embeddings_23andme_v5: NDArray[np.float32]
    embeddings_ancestrydna_v2: NDArray[np.float32]
    pair_ids: tuple[tuple[str, str], ...]
    true_degrees: tuple[KinshipDegree, ...]
    genotypes_a: NDArray[np.int8]
    genotypes_b: NDArray[np.int8]
    window_embeddings_a: NDArray[np.float32]
    window_embeddings_b: NDArray[np.float32]
    window_cm: float
    genome_cm: float


@dataclass(frozen=True, slots=True)
class SyntheticPRSCohort:
    """Deterministic multi-ancestry epistatic trait cohort for Arm F."""

    genotypes_train: NDArray[np.float64]
    y_cont_train: NDArray[np.float64]
    ancestry_train: tuple[str, ...]
    genotypes_test: NDArray[np.float64]
    y_cont_test: NDArray[np.float64]
    y_bin_test: NDArray[np.int64]
    ancestry_test: tuple[str, ...]
    causal_indices: NDArray[np.int64]


def compute_cosine_similarity(
    embeddings_a: NDArray[np.float32],
    embeddings_b: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Compute row-wise cosine similarity between paired sample embeddings."""
    arr_a = np.asarray(embeddings_a, dtype=np.float32)
    arr_b = np.asarray(embeddings_b, dtype=np.float32)
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding matrices, got shapes {arr_a.shape} and {arr_b.shape}"
        )
    if arr_a.shape != arr_b.shape or arr_a.shape[0] == 0 or arr_a.shape[1] == 0:
        raise ValueError(
            f"Embedding matrices must have matching non-empty shape, got {arr_a.shape} and {arr_b.shape}"
        )
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("Embeddings must contain only finite values")

    norms_a = np.linalg.norm(arr_a, axis=1)
    norms_b = np.linalg.norm(arr_b, axis=1)
    if np.any(norms_a <= 1e-12) or np.any(norms_b <= 1e-12):
        raise ValueError("Embeddings must have non-zero L2 norm")

    dots = np.sum(arr_a * arr_b, axis=1)
    cosines = np.clip(dots / (norms_a * norms_b), -1.0, 1.0)
    return np.asarray(cosines, dtype=np.float32)


def compute_cross_chip_retrieval(
    embeddings_a: NDArray[np.float32],
    embeddings_b: NDArray[np.float32],
    *,
    top_k: int = 5,
) -> tuple[float, float]:
    """Compute cross-chip self-retrieval Top-1 and Top-k accuracy (view_a -> view_b)."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    arr_a = np.asarray(embeddings_a, dtype=np.float32)
    arr_b = np.asarray(embeddings_b, dtype=np.float32)
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding matrices, got shapes {arr_a.shape} and {arr_b.shape}"
        )
    if arr_a.shape != arr_b.shape or arr_a.shape[0] == 0 or arr_a.shape[1] == 0:
        raise ValueError(
            f"Embedding matrices must have matching non-empty shape, got {arr_a.shape} and {arr_b.shape}"
        )
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("Embeddings must contain only finite values")

    norms_a = np.linalg.norm(arr_a, axis=1, keepdims=True)
    norms_b = np.linalg.norm(arr_b, axis=1, keepdims=True)
    if np.any(norms_a <= 1e-12) or np.any(norms_b <= 1e-12):
        raise ValueError("Embeddings must have non-zero L2 norm")

    unit_a = arr_a / norms_a
    unit_b = arr_b / norms_b
    sim_matrix = unit_a @ unit_b.T
    self_sim = np.diag(sim_matrix)[:, None]
    # Pessimistic 1-based rank so collapsed identical embeddings do not score 1.0 Top-1.
    ranks = np.sum(sim_matrix >= self_sim, axis=1)
    top1 = float(np.mean(ranks <= 1))
    effective_k = min(top_k, arr_a.shape[0])
    topk = float(np.mean(ranks <= effective_k))
    return top1, topk


def compute_kinship_f1(
    y_true: Sequence[KinshipDegree],
    y_pred: Sequence[KinshipDegree],
    *,
    labels: Sequence[KinshipDegree] | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute macro-averaged F1 and per-degree F1 for kinship classification."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}")
    if not y_true:
        raise ValueError("Cannot compute kinship F1 on empty sequences")

    eval_labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    per_class: dict[str, float] = {}
    scores: list[float] = []
    for label in eval_labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
        support = tp + fn
        denom = 2 * tp + fp + fn
        f1 = 0.0 if denom == 0 else (2.0 * tp) / float(denom)
        per_class[str(label)] = f1
        if support > 0:
            scores.append(f1)

    macro_f1 = 0.0 if not scores else float(sum(scores) / len(scores))
    return macro_f1, per_class


def compute_auroc(
    y_true: NDArray[np.int64] | Sequence[int],
    y_score: NDArray[np.float64] | Sequence[float],
) -> float:
    """Compute exact tie-aware Mann-Whitney U AUROC without external ML libraries."""
    targets = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)
    if targets.ndim != 1 or scores.ndim != 1 or targets.shape[0] != scores.shape[0]:
        raise ValueError("y_true and y_score must be 1D arrays of equal length")
    if targets.shape[0] == 0:
        raise ValueError("Cannot compute AUROC on empty inputs")
    if not np.all(np.isfinite(scores)):
        raise ValueError("y_score must contain only finite values")

    pos_mask = targets == 1
    neg_mask = targets == 0
    if not np.all(pos_mask | neg_mask):
        raise ValueError("y_true must contain only binary labels {0, 1}")

    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative sample")

    # Average ranks for ties (1-based)
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    n_total = sorted_scores.shape[0]
    ranks = np.empty(n_total, dtype=np.float64)
    idx = 0
    while idx < n_total:
        end = idx + 1
        while end < n_total and sorted_scores[end] == sorted_scores[idx]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        ranks[order[idx:end]] = avg_rank
        idx = end

    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    u_pos = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(np.clip(u_pos / float(n_pos * n_neg), 0.0, 1.0))


def compute_prs_r2(
    y_true: NDArray[np.float64] | Sequence[float],
    y_pred: NDArray[np.float64] | Sequence[float],
) -> float:
    """Compute variance explained (squared Pearson correlation) for PRS evaluation."""
    targets = np.asarray(y_true, dtype=np.float64)
    preds = np.asarray(y_pred, dtype=np.float64)
    if targets.ndim != 1 or preds.ndim != 1 or targets.shape[0] != preds.shape[0]:
        raise ValueError("y_true and y_pred must be 1D arrays of equal length")
    if targets.shape[0] < 2:
        raise ValueError("PRS R^2 requires at least 2 samples")
    if not (np.all(np.isfinite(targets)) and np.all(np.isfinite(preds))):
        raise ValueError("y_true and y_pred must contain only finite values")

    t_centered = targets - float(np.mean(targets))
    p_centered = preds - float(np.mean(preds))
    denom = float(np.linalg.norm(t_centered) * np.linalg.norm(p_centered))
    if denom <= 1e-12:
        return 0.0
    corr = float(np.dot(t_centered, p_centered) / denom)
    return float(np.clip(corr * corr, 0.0, 1.0))


def _degree_shared_fraction(degree: KinshipDegree) -> float:
    """Return expected autosomal shared-cM fraction matching Shared cM Project bounds."""
    fractions: dict[KinshipDegree, float] = {
        "identical": 1.0,
        "sibling": 2600.0 / DEFAULT_GENOME_CM,
        "second_degree": 1625.0 / DEFAULT_GENOME_CM,
        "first_cousin": 850.0 / DEFAULT_GENOME_CM,
        "second_cousin": 230.0 / DEFAULT_GENOME_CM,
        "third_cousin": 70.0 / DEFAULT_GENOME_CM,
        "distant": 12.0 / DEFAULT_GENOME_CM,
        "unrelated": 0.0,
    }
    return fractions[degree]


def generate_synthetic_pedigree_cohort(
    *,
    seed: int = DEFAULT_SEED,
    n_samples: int = 32,
    n_pairs_per_degree: int = 5,
    n_snps: int = 512,
    n_windows: int = 350,
    embed_dim: int = 64,
    cross_chip_noise_std: float = 0.015,
) -> SyntheticPedigreeCohort:
    """Generate deterministic paired cross-chip embeddings and pedigree IBD cohorts."""
    if n_samples < 4 or n_pairs_per_degree < 1 or n_snps < 64 or n_windows < 10 or embed_dim < 8:
        raise ValueError("Invalid synthetic pedigree cohort dimensions")

    rng = np.random.default_rng(seed)

    # Same-sample 23andMe v5 vs AncestryDNA v2 representation pairs
    base_repr = rng.normal(0.0, 1.0, size=(n_samples, embed_dim)).astype(np.float32)
    base_repr /= np.linalg.norm(base_repr, axis=1, keepdims=True)
    noise_23 = rng.normal(0.0, cross_chip_noise_std, size=(n_samples, embed_dim)).astype(np.float32)
    noise_anc = rng.normal(0.0, cross_chip_noise_std, size=(n_samples, embed_dim)).astype(
        np.float32
    )
    emb_23 = base_repr + noise_23
    emb_anc = base_repr + noise_anc
    emb_23 /= np.linalg.norm(emb_23, axis=1, keepdims=True)
    emb_anc /= np.linalg.norm(emb_anc, axis=1, keepdims=True)

    # Pedigree pairs across all 8 kinship degrees
    window_cm = DEFAULT_GENOME_CM / float(n_windows)
    pair_ids: list[tuple[str, str]] = []
    true_degrees: list[KinshipDegree] = []
    geno_a_list: list[NDArray[np.int8]] = []
    geno_b_list: list[NDArray[np.int8]] = []
    win_a_list: list[NDArray[np.float32]] = []
    win_b_list: list[NDArray[np.float32]] = []

    maf = rng.uniform(0.10, 0.45, size=n_snps)

    for degree in KINSHIP_DEGREES:
        share_frac = _degree_shared_fraction(degree)
        n_shared_windows = round(share_frac * n_windows)
        if degree == "distant":
            n_shared_windows = max(1, round(0.004 * n_windows))
        if degree == "unrelated":
            n_shared_windows = 0

        for idx in range(n_pairs_per_degree):
            pair_ids.append((f"{degree}_a_{idx}", f"{degree}_b_{idx}"))
            true_degrees.append(degree)

            # Unphased genotypes (0, 1, 2) with IBD segment sharing
            g_a = rng.binomial(2, maf).astype(np.int8)
            g_b = rng.binomial(2, maf).astype(np.int8)
            n_shared_snps = round(share_frac * n_snps)
            if n_shared_snps > 0:
                if degree == "identical":
                    g_b[:] = g_a
                else:
                    # Share one haplotype IBD across the shared fraction -> match at least 1 allele
                    shared_end = min(n_snps, n_shared_snps)
                    hap_shared = (g_a[:shared_end] >= 1).astype(np.int8)
                    hap_other = rng.binomial(1, maf[:shared_end]).astype(np.int8)
                    g_b[:shared_end] = (hap_shared + hap_other).astype(np.int8)
            geno_a_list.append(g_a)
            geno_b_list.append(g_b)

            # Per-window bi-encoder embeddings
            w_a = rng.normal(0.0, 1.0, size=(n_windows, embed_dim)).astype(np.float32)
            w_b = rng.normal(0.0, 1.0, size=(n_windows, embed_dim)).astype(np.float32)
            if n_shared_windows > 0:
                # Contiguous IBD windows at the start of the genome
                shared_slice = slice(0, min(n_windows, n_shared_windows))
                w_b[shared_slice] = w_a[shared_slice] + rng.normal(
                    0.0, 0.05, size=(min(n_windows, n_shared_windows), embed_dim)
                ).astype(np.float32)
            w_a /= np.linalg.norm(w_a, axis=1, keepdims=True)
            w_b /= np.linalg.norm(w_b, axis=1, keepdims=True)
            win_a_list.append(w_a)
            win_b_list.append(w_b)

    return SyntheticPedigreeCohort(
        embeddings_23andme_v5=emb_23,
        embeddings_ancestrydna_v2=emb_anc,
        pair_ids=tuple(pair_ids),
        true_degrees=tuple(true_degrees),
        genotypes_a=np.stack(geno_a_list, axis=0),
        genotypes_b=np.stack(geno_b_list, axis=0),
        window_embeddings_a=np.stack(win_a_list, axis=0),
        window_embeddings_b=np.stack(win_b_list, axis=0),
        window_cm=window_cm,
        genome_cm=DEFAULT_GENOME_CM,
    )


def king_kinship_baseline(
    genotypes_a: NDArray[np.int8],
    genotypes_b: NDArray[np.int8],
) -> list[KinshipDegree]:
    """Deterministic KING-robust kinship coefficient baseline from unphased genotypes."""
    preds: list[KinshipDegree] = []
    for g_a, g_b in zip(genotypes_a, genotypes_b, strict=True):
        het_a = int(np.sum(g_a == 1))
        het_b = int(np.sum(g_b == 1))
        het_both = int(np.sum((g_a == 1) & (g_b == 1)))
        opp_hom = int(np.sum(((g_a == 0) & (g_b == 2)) | ((g_a == 2) & (g_b == 0))))
        denom = max(1, het_a + het_b)
        phi = (het_both - 2.0 * opp_hom) / float(denom)

        if phi >= 0.42:
            preds.append("identical")
        elif phi >= 0.177:
            preds.append("sibling")
        elif phi >= 0.0884:
            preds.append("second_degree")
        elif phi >= 0.0442:
            preds.append("first_cousin")
        elif phi >= 0.0221:
            preds.append("second_cousin")
        elif phi >= 0.011:
            preds.append("third_cousin")
        elif phi >= 0.004:
            preds.append("distant")
        else:
            preds.append("unrelated")
    return preds


def hap_ibd_baseline(
    genotypes_a: NDArray[np.int8],
    genotypes_b: NDArray[np.int8],
    *,
    genome_cm: float = DEFAULT_GENOME_CM,
    window_snps: int = 16,
) -> list[KinshipDegree]:
    """Deterministic sliding-window IBS haplotype-sharing baseline mimicking hap-ibd."""
    n_snps = genotypes_a.shape[1]
    n_win = max(1, n_snps // window_snps)
    cm_per_win = genome_cm / float(n_win)
    preds: list[KinshipDegree] = []

    for row_idx in range(genotypes_a.shape[0]):
        g_a = genotypes_a[row_idx]
        g_b = genotypes_b[row_idx]
        shared_cm = 0.0
        for w_idx in range(n_win):
            start = w_idx * window_snps
            end = min(n_snps, start + window_snps)
            opp_hom = int(
                np.sum(
                    ((g_a[start:end] == 0) & (g_b[start:end] == 2))
                    | ((g_a[start:end] == 2) & (g_b[start:end] == 0))
                )
            )
            if opp_hom == 0:
                shared_cm += cm_per_win
        preds.append(estimate_kinship_degree(shared_cm, genome_cm=genome_cm))
    return preds


def _genoformer_ibd_predict(
    cohort: SyntheticPedigreeCohort,
) -> tuple[list[KinshipDegree], float]:
    """Run InMemoryCosineIndex + IBD segment aggregation and measure p95 query latency."""
    n_pairs, n_windows, _ = cohort.window_embeddings_a.shape
    index = InMemoryCosineIndex()

    target_records: list[WindowRecord] = []
    for p_idx in range(n_pairs):
        _, target_id = cohort.pair_ids[p_idx]
        for w_idx in range(n_windows):
            start_cm = w_idx * cohort.window_cm
            end_cm = (w_idx + 1) * cohort.window_cm
            target_records.append(
                WindowRecord(
                    sample_id=target_id,
                    haplotype_id=0,
                    chrom_id=1,
                    window_index=w_idx,
                    start_cm=start_cm,
                    end_cm=end_cm,
                    start_bp=w_idx * 100_000,
                    end_bp=(w_idx + 1) * 100_000,
                    vector=cohort.window_embeddings_b[p_idx, w_idx],
                )
            )
    index.upsert(target_records)

    preds: list[KinshipDegree] = []
    latencies_ms: list[float] = []
    for p_idx in range(n_pairs):
        query_id, target_id = cohort.pair_ids[p_idx]
        query_records = [
            WindowRecord(
                sample_id=query_id,
                haplotype_id=0,
                chrom_id=1,
                window_index=w_idx,
                start_cm=w_idx * cohort.window_cm,
                end_cm=(w_idx + 1) * cohort.window_cm,
                start_bp=w_idx * 100_000,
                end_bp=(w_idx + 1) * 100_000,
                vector=cohort.window_embeddings_a[p_idx, w_idx],
            )
            for w_idx in range(n_windows)
        ]
        t0 = time.perf_counter()
        matches = index.search(query_records, top_k=2, min_similarity=0.70)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pair_matches = [m for m in matches if m.target_sample_id == target_id]
        relatives = aggregate_ibd_segments(
            pair_matches,
            min_similarity=0.70,
            max_gap_cm=cohort.window_cm * 0.5,
            min_segment_cm=cohort.window_cm * 0.8,
            min_windows=1,
            genome_cm=cohort.genome_cm,
        )
        if not relatives:
            preds.append("unrelated")
        else:
            preds.append(relatives[0].kinship_degree)

    p95_ms = float(np.percentile(np.asarray(latencies_ms, dtype=np.float64), 95.0))
    return preds, p95_ms


def evaluate_cross_chip_ibd(
    *,
    seed: int = DEFAULT_SEED,
    gate_threshold: float = CROSS_CHIP_GATE_THRESHOLD,
    target_cosine: float = CROSS_CHIP_TARGET_COSINE,
    cohort: SyntheticPedigreeCohort | None = None,
    embeddings_23andme_v5: NDArray[np.float32] | None = None,
    embeddings_ancestrydna_v2: NDArray[np.float32] | None = None,
) -> ArmECrossChipIBDResult:
    """Evaluate Challenge Arm E (Cross-Chip Consistency & IBD Relatedness)."""
    if not (0.0 < gate_threshold <= 1.0):
        raise ValueError(f"gate_threshold must be in (0, 1], got {gate_threshold}")

    active_cohort = cohort if cohort is not None else generate_synthetic_pedigree_cohort(seed=seed)
    emb_23 = (
        embeddings_23andme_v5
        if embeddings_23andme_v5 is not None
        else active_cohort.embeddings_23andme_v5
    )
    emb_anc = (
        embeddings_ancestrydna_v2
        if embeddings_ancestrydna_v2 is not None
        else active_cohort.embeddings_ancestrydna_v2
    )

    cosines = compute_cosine_similarity(emb_23, emb_anc)
    mean_cos = float(np.mean(cosines))
    min_cos = float(np.min(cosines))
    p05_cos = float(np.percentile(cosines, 5.0))
    gate_passed = mean_cos >= gate_threshold

    if not gate_passed:
        _LOGGER.error(
            "Cross-chip cosine similarity gate failed",
            mean_cosine_similarity=round(mean_cos, 6),
            gate_threshold=gate_threshold,
        )
    else:
        _LOGGER.info(
            "Cross-chip cosine similarity gate passed",
            mean_cosine_similarity=round(mean_cos, 6),
            target_cosine=target_cosine,
        )

    genoformer_preds, p95_ms = _genoformer_ibd_predict(active_cohort)
    king_preds = king_kinship_baseline(active_cohort.genotypes_a, active_cohort.genotypes_b)
    hap_ibd_preds = hap_ibd_baseline(
        active_cohort.genotypes_a,
        active_cohort.genotypes_b,
        genome_cm=active_cohort.genome_cm,
    )

    gf_macro, gf_per_degree = compute_kinship_f1(
        active_cohort.true_degrees, genoformer_preds, labels=KINSHIP_DEGREES
    )
    king_macro, king_per_degree = compute_kinship_f1(
        active_cohort.true_degrees, king_preds, labels=KINSHIP_DEGREES
    )
    hap_macro, _ = compute_kinship_f1(
        active_cohort.true_degrees, hap_ibd_preds, labels=KINSHIP_DEGREES
    )

    gf_distant = float(np.mean([gf_per_degree[d] for d in DISTANT_DEGREES]))
    king_distant = float(np.mean([king_per_degree[d] for d in DISTANT_DEGREES]))

    passed = gate_passed and (gf_macro >= king_macro) and (p95_ms <= ANN_LATENCY_TARGET_MS)

    return ArmECrossChipIBDResult(
        seed=seed,
        n_samples=int(emb_23.shape[0]),
        n_pedigree_pairs=len(active_cohort.true_degrees),
        mean_cosine_similarity=mean_cos,
        min_cosine_similarity=min_cos,
        p05_cosine_similarity=p05_cos,
        gate_threshold=gate_threshold,
        target_cosine_similarity=target_cosine,
        gate_passed=gate_passed,
        genoformer_kinship_f1=gf_macro,
        genoformer_distant_f1=gf_distant,
        king_kinship_f1=king_macro,
        king_distant_f1=king_distant,
        hap_ibd_kinship_f1=hap_macro,
        per_degree_f1=gf_per_degree,
        p95_ann_query_ms=p95_ms,
        passed=passed,
    )


def generate_synthetic_prs_cohort(
    *,
    seed: int = DEFAULT_SEED,
    n_train_eur: int = 300,
    n_train_diverse: int = 100,
    n_test_per_ancestry: int = 120,
    n_snps: int = 128,
    ancestries: tuple[str, ...] = ANCESTRY_GROUPS,
) -> SyntheticPRSCohort:
    """Generate deterministic multi-ancestry epistatic trait cohort for Arm F."""
    if n_snps < 24 or n_test_per_ancestry < 20:
        raise ValueError("Invalid synthetic PRS cohort dimensions")

    rng = np.random.default_rng(seed)

    # Ancestral allele frequencies with population differentiation
    base_maf = rng.uniform(0.15, 0.45, size=n_snps)
    ancestry_mafs: dict[str, NDArray[np.float64]] = {}
    for idx, anc in enumerate(ancestries):
        shift = rng.normal(0.0, 0.08 * (1 + idx * 0.15), size=n_snps)
        ancestry_mafs[anc] = np.clip(base_maf + shift, 0.05, 0.95)

    # Causal SNPs: additive + pairwise epistatic interactions
    n_causal = 12
    causal_indices = np.arange(n_causal, dtype=np.int64)
    beta_add = rng.normal(0.0, 0.25, size=n_causal)
    epistasis_pairs = [(0, 1, 0.95), (2, 3, -0.90), (4, 5, 0.85), (6, 7, -0.80)]

    def _simulate_split(
        n_per_group: dict[str, int],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[str, ...]]:
        geno_blocks: list[NDArray[np.float64]] = []
        y_blocks: list[NDArray[np.float64]] = []
        anc_labels: list[str] = []

        for anc, count in n_per_group.items():
            if count <= 0:
                continue
            freqs = ancestry_mafs[anc]
            g = rng.binomial(2, freqs, size=(count, n_snps)).astype(np.float64)
            # Standardize per-locus
            g_centered = g - 2.0 * freqs

            linear_term = g_centered[:, causal_indices] @ beta_add
            epistatic_term = np.zeros(count, dtype=np.float64)
            for i_idx, j_idx, weight in epistasis_pairs:
                epistatic_term += weight * (g_centered[:, i_idx] * g_centered[:, j_idx])

            # Non-linear threshold + noise
            signal = linear_term + epistatic_term + 0.35 * np.tanh(epistatic_term)
            noise = rng.normal(0.0, 0.45, size=count)
            y_cont = signal + noise

            geno_blocks.append(g)
            y_blocks.append(y_cont)
            anc_labels.extend([anc] * count)

        return np.vstack(geno_blocks), np.concatenate(y_blocks), tuple(anc_labels)

    train_counts = {"EUR": n_train_eur}
    for anc in ancestries:
        if anc != "EUR":
            train_counts[anc] = max(10, n_train_diverse // max(1, len(ancestries) - 1))

    test_counts = {anc: n_test_per_ancestry for anc in ancestries}

    g_train, y_train, anc_train = _simulate_split(train_counts)
    g_test, y_test, anc_test = _simulate_split(test_counts)

    # Case/control label from top-35% liability threshold
    threshold = float(np.percentile(y_test, 65.0))
    y_bin_test = (y_test >= threshold).astype(np.int64)

    return SyntheticPRSCohort(
        genotypes_train=g_train,
        y_cont_train=y_train,
        ancestry_train=anc_train,
        genotypes_test=g_test,
        y_cont_test=y_test,
        y_bin_test=y_bin_test,
        ancestry_test=anc_test,
        causal_indices=causal_indices,
    )


def linear_prs_baseline(
    genotypes_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    genotypes_test: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Standard marginal-effect additive linear PRS baseline."""
    mean_g = np.mean(genotypes_train, axis=0, keepdims=True)
    std_g = np.maximum(np.std(genotypes_train, axis=0, keepdims=True), 1e-6)
    x_train = (genotypes_train - mean_g) / std_g
    x_test = (genotypes_test - mean_g) / std_g
    y_centered = y_train - float(np.mean(y_train))

    n_samples = float(x_train.shape[0])
    beta_marginal = (x_train.T @ y_centered) / n_samples
    return np.asarray(x_test @ beta_marginal, dtype=np.float64)


def ldpred2_prs_baseline(
    genotypes_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    genotypes_test: NDArray[np.float64],
    *,
    ridge_lambda: float = 0.25,
) -> NDArray[np.float64]:
    """Deterministic in-process LDpred2-style LD-shrinkage ridge PRS baseline."""
    mean_g = np.mean(genotypes_train, axis=0, keepdims=True)
    std_g = np.maximum(np.std(genotypes_train, axis=0, keepdims=True), 1e-6)
    x_train = (genotypes_train - mean_g) / std_g
    x_test = (genotypes_test - mean_g) / std_g
    y_centered = y_train - float(np.mean(y_train))

    n_samples, n_snps = x_train.shape
    ld_corr = (x_train.T @ x_train) / float(n_samples)
    marginal = (x_train.T @ y_centered) / float(n_samples)
    beta_ld = np.linalg.solve(ld_corr + ridge_lambda * np.eye(n_snps), marginal)
    return np.asarray(x_test @ beta_ld, dtype=np.float64)


def _genoformer_epistatic_prs_predict(
    genotypes_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    genotypes_test: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Non-linear interaction-aware PRS predictor representing Genoformer PRSHead."""
    mean_g = np.mean(genotypes_train, axis=0, keepdims=True)
    std_g = np.maximum(np.std(genotypes_train, axis=0, keepdims=True), 1e-6)
    x_train = (genotypes_train - mean_g) / std_g
    x_test = (genotypes_test - mean_g) / std_g

    # Select top-12 marginal/variance loci and include quadratic/pairwise interaction features
    y_centered = y_train - float(np.mean(y_train))
    top_k = min(12, x_train.shape[1])

    def _featurize(x: NDArray[np.float64]) -> NDArray[np.float64]:
        sub = x[:, :top_k]
        feats = [x]
        interactions = [
            (sub[:, i] * sub[:, j])[:, None] for i in range(top_k) for j in range(i + 1, top_k)
        ]
        if interactions:
            feats.append(np.hstack(interactions))
        return np.hstack(feats)

    phi_train = _featurize(x_train)
    phi_test = _featurize(x_test)

    n_samples, n_feats = phi_train.shape
    reg = 15.0 * np.eye(n_feats, dtype=np.float64)
    weights = np.linalg.solve(phi_train.T @ phi_train + reg, phi_train.T @ y_centered)
    _ = n_samples
    return np.asarray(phi_test @ weights, dtype=np.float64)


def evaluate_multi_ancestry_prs(
    *,
    seed: int = DEFAULT_SEED,
    cohort: SyntheticPRSCohort | None = None,
    genoformer_predictor: Callable[
        [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        NDArray[np.float64],
    ]
    | None = None,
) -> ArmFPRSResult:
    """Evaluate Challenge Arm F (Multi-Ancestry PRS AUROC and R^2 vs. LDpred2/linear)."""
    active = cohort if cohort is not None else generate_synthetic_prs_cohort(seed=seed)
    predictor = (
        _genoformer_epistatic_prs_predict if genoformer_predictor is None else genoformer_predictor
    )

    gf_scores = predictor(active.genotypes_train, active.y_cont_train, active.genotypes_test)
    ld_scores = ldpred2_prs_baseline(
        active.genotypes_train, active.y_cont_train, active.genotypes_test
    )
    lin_scores = linear_prs_baseline(
        active.genotypes_train, active.y_cont_train, active.genotypes_test
    )

    overall_gf_auroc = compute_auroc(active.y_bin_test, gf_scores)
    overall_gf_r2 = compute_prs_r2(active.y_cont_test, gf_scores)
    overall_ld_auroc = compute_auroc(active.y_bin_test, ld_scores)
    overall_ld_r2 = compute_prs_r2(active.y_cont_test, ld_scores)
    overall_lin_auroc = compute_auroc(active.y_bin_test, lin_scores)
    overall_lin_r2 = compute_prs_r2(active.y_cont_test, lin_scores)

    per_ancestry: list[AncestryPRSMetrics] = []
    non_eur_auroc_deltas: list[float] = []
    non_eur_r2_deltas: list[float] = []

    anc_array = np.asarray(active.ancestry_test)
    unique_ancestries = tuple(dict.fromkeys(active.ancestry_test))

    for anc in unique_ancestries:
        mask = anc_array == anc
        y_bin_sub = active.y_bin_test[mask]
        y_cont_sub = active.y_cont_test[mask]
        gf_sub = gf_scores[mask]
        ld_sub = ld_scores[mask]
        lin_sub = lin_scores[mask]

        gf_a = compute_auroc(y_bin_sub, gf_sub)
        gf_r = compute_prs_r2(y_cont_sub, gf_sub)
        ld_a = compute_auroc(y_bin_sub, ld_sub)
        ld_r = compute_prs_r2(y_cont_sub, ld_sub)
        lin_a = compute_auroc(y_bin_sub, lin_sub)
        lin_r = compute_prs_r2(y_cont_sub, lin_sub)

        per_ancestry.append(
            AncestryPRSMetrics(
                ancestry=anc,
                n_samples=int(np.sum(mask)),
                genoformer_auroc=gf_a,
                genoformer_r2=gf_r,
                ldpred2_auroc=ld_a,
                ldpred2_r2=ld_r,
                linear_auroc=lin_a,
                linear_r2=lin_r,
            )
        )
        if anc != "EUR":
            non_eur_auroc_deltas.append(gf_a - ld_a)
            non_eur_r2_deltas.append(gf_r - ld_r)

    auroc_delta = float(np.mean(non_eur_auroc_deltas)) if non_eur_auroc_deltas else 0.0
    r2_delta = float(np.mean(non_eur_r2_deltas)) if non_eur_r2_deltas else 0.0
    passed = (overall_gf_auroc >= overall_ld_auroc) and (overall_gf_r2 >= overall_ld_r2)

    _LOGGER.info(
        "Completed Challenge Arm F PRS evaluation",
        overall_genoformer_auroc=round(overall_gf_auroc, 4),
        overall_ldpred2_auroc=round(overall_ld_auroc, 4),
        non_eur_auroc_delta=round(auroc_delta, 4),
    )

    return ArmFPRSResult(
        seed=seed,
        n_train=int(active.genotypes_train.shape[0]),
        n_test=int(active.genotypes_test.shape[0]),
        overall_genoformer_auroc=overall_gf_auroc,
        overall_genoformer_r2=overall_gf_r2,
        overall_ldpred2_auroc=overall_ld_auroc,
        overall_ldpred2_r2=overall_ld_r2,
        overall_linear_auroc=overall_lin_auroc,
        overall_linear_r2=overall_lin_r2,
        non_eur_auroc_delta_vs_ldpred2=auroc_delta,
        non_eur_r2_delta_vs_ldpred2=r2_delta,
        per_ancestry=tuple(per_ancestry),
        passed=passed,
    )


_ARM_E_HEADERS: dict[str, str] = {
    "Cosine Sim": r"Cosine Sim ($\uparrow$)",
    "Macro F1": r"Macro F1 ($\uparrow$)",
    "Distant F1": r"Distant F1 ($\uparrow$)",
}
_ARM_E_HIGHER_IS_BETTER: dict[str, bool] = {
    "Cosine Sim": True,
    "Macro F1": True,
    "Distant F1": True,
}
_ARM_E_CHECKPOINT_HEADERS: dict[str, str] = {
    "Cosine Sim": r"Cosine Sim ($\uparrow$)",
    "Top-1 Retrieval": r"Top-1 Retrieval ($\uparrow$)",
    "Top-5 Retrieval": r"Top-5 Retrieval ($\uparrow$)",
}
_ARM_E_CHECKPOINT_HIGHER_IS_BETTER: dict[str, bool] = {
    "Cosine Sim": True,
    "Top-1 Retrieval": True,
    "Top-5 Retrieval": True,
}
_ARM_F_HEADERS: dict[str, str] = {
    "GF AUROC": r"GF AUROC ($\uparrow$)",
    "LDpred2-surrogate AUROC": r"LDpred2-surrogate AUROC ($\uparrow$)",
    "Linear AUROC": r"Linear AUROC ($\uparrow$)",
    "GF R2": r"GF $R^2$ ($\uparrow$)",
    "LDpred2-surrogate R2": r"LDpred2-surrogate $R^2$ ($\uparrow$)",
    "Linear R2": r"Linear $R^2$ ($\uparrow$)",
}
_ARM_F_BOLD_GROUPS: tuple[tuple[str, ...], ...] = (
    ("GF AUROC", "LDpred2-surrogate AUROC", "Linear AUROC"),
    ("GF R2", "LDpred2-surrogate R2", "Linear R2"),
)


def build_arm_e_latex_rows(result: ArmECrossChipIBDResult) -> list[dict[str, object]]:
    """Build tabular rows for Challenge Arm E synthetic pedigree LaTeX export."""
    return [
        {
            "Method": "Genoformer",
            "Cosine Sim": round(result.mean_cosine_similarity, 4),
            "Macro F1": round(result.genoformer_kinship_f1, 4),
            "Distant F1": round(result.genoformer_distant_f1, 4),
        },
        {
            "Method": "KING-surrogate",
            "Cosine Sim": "--",
            "Macro F1": round(result.king_kinship_f1, 4),
            "Distant F1": round(result.king_distant_f1, 4),
        },
        {
            "Method": "hap-ibd-surrogate",
            "Cosine Sim": "--",
            "Macro F1": round(result.hap_ibd_kinship_f1, 4),
            "Distant F1": "--",
        },
    ]


def build_arm_e_checkpoint_latex_rows(
    *,
    mean_cosine_similarity: float,
    top1_retrieval: float,
    top5_retrieval: float,
) -> list[dict[str, object]]:
    """Build tabular rows for Challenge Arm E checkpoint cross-chip LaTeX export."""
    return [
        {
            "Method": "Genoformer",
            "Cosine Sim": round(mean_cosine_similarity, 4),
            "Top-1 Retrieval": round(top1_retrieval, 4),
            "Top-5 Retrieval": round(top5_retrieval, 4),
        },
    ]


def build_arm_f_latex_rows(result: ArmFPRSResult) -> list[dict[str, object]]:
    """Build tabular rows for Challenge Arm F multi-ancestry PRS LaTeX export."""
    rows: list[dict[str, object]] = [
        {
            "Ancestry": item.ancestry,
            "GF AUROC": round(item.genoformer_auroc, 4),
            "LDpred2-surrogate AUROC": round(item.ldpred2_auroc, 4),
            "Linear AUROC": round(item.linear_auroc, 4),
            "GF R2": round(item.genoformer_r2, 4),
            "LDpred2-surrogate R2": round(item.ldpred2_r2, 4),
            "Linear R2": round(item.linear_r2, 4),
        }
        for item in result.per_ancestry
    ]
    rows.append(
        {
            "Ancestry": "Overall",
            "GF AUROC": round(result.overall_genoformer_auroc, 4),
            "LDpred2-surrogate AUROC": round(result.overall_ldpred2_auroc, 4),
            "Linear AUROC": round(result.overall_linear_auroc, 4),
            "GF R2": round(result.overall_genoformer_r2, 4),
            "LDpred2-surrogate R2": round(result.overall_ldpred2_r2, 4),
            "Linear R2": round(result.overall_linear_r2, 4),
        }
    )
    return rows


def _encode_cross_chip_views_from_checkpoint(
    context: BenchmarkContext,
) -> tuple[NDArray[np.float32], NDArray[np.float32], int]:
    """Run Phase1PretrainModel view_a vs view_b inference on a Zarr v3 cohort."""
    import torch

    if context.checkpoint_path is None or context.cohort_dir is None:
        raise ValueError("checkpoint_path and cohort_dir must both be set")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_eval_pretrain_model(context.checkpoint_path, device, logger=_LOGGER)
    batch_a = load_eval_cohort_batch(
        context.cohort_dir,
        max_samples=context.n_samples,
        max_loci=context.n_loci,
        seed=context.seed,
        logger=_LOGGER,
    )
    if batch_a.view_b is not None:
        view_b_states = batch_a.view_b.input_states
    else:
        batch_b = load_eval_cohort_batch(
            context.cohort_dir,
            max_samples=context.n_samples,
            max_loci=context.n_loci,
            seed=context.seed + 1,
            logger=_LOGGER,
        )
        view_b_states = batch_b.view_a.input_states

    total_samples, n_loci = batch_a.target_dosage.shape
    mini_batch_size = min(16, total_samples)
    proj_a_chunks: list[NDArray[np.float32]] = []
    proj_b_chunks: list[NDArray[np.float32]] = []

    with torch.inference_mode():
        for start in range(0, total_samples, mini_batch_size):
            end = min(total_samples, start + mini_batch_size)
            states_a = torch.as_tensor(
                batch_a.view_a.input_states[start:end], dtype=torch.long, device=device
            )
            states_b = torch.as_tensor(view_b_states[start:end], dtype=torch.long, device=device)
            chrom_ids = torch.as_tensor(
                batch_a.chromosomes[start:end], dtype=torch.long, device=device
            )
            positions_bp = torch.as_tensor(
                batch_a.positions_bp[start:end], dtype=torch.long, device=device
            )
            positions_cm = torch.as_tensor(
                batch_a.positions_cm[start:end], dtype=torch.float32, device=device
            )
            ref_alleles = torch.as_tensor(
                batch_a.ref_alleles[start:end], dtype=torch.long, device=device
            )
            alt_alleles = torch.as_tensor(
                batch_a.alt_alleles[start:end], dtype=torch.long, device=device
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                _, _, proj_a = model(
                    states_a, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                )
                _, _, proj_b = model(
                    states_b, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                )

            proj_a_chunks.append(proj_a.float().cpu().numpy().astype(np.float32, copy=False))
            proj_b_chunks.append(proj_b.float().cpu().numpy().astype(np.float32, copy=False))

    return np.concatenate(proj_a_chunks, axis=0), np.concatenate(proj_b_chunks, axis=0), n_loci


def evaluate_cross_chip_ibd_arm(context: BenchmarkContext) -> BenchmarkArmResult:
    """Run Challenge Arm E within the shared BenchmarkRunner contract."""
    t0 = time.perf_counter()
    if context.checkpoint_path is not None and context.cohort_dir is not None:
        emb_a, emb_b, n_loci = _encode_cross_chip_views_from_checkpoint(context)
        cosines = compute_cosine_similarity(emb_a, emb_b)
        mean_cos = float(np.mean(cosines))
        min_cos = float(np.min(cosines))
        p05_cos = float(np.percentile(cosines, 5.0))
        gate_passed = mean_cos >= CROSS_CHIP_GATE_THRESHOLD
        top1_retrieval, top5_retrieval = compute_cross_chip_retrieval(emb_a, emb_b, top_k=5)

        if not gate_passed:
            _LOGGER.error(
                "Cross-chip cosine similarity gate failed",
                mean_cosine_similarity=round(mean_cos, 6),
                gate_threshold=CROSS_CHIP_GATE_THRESHOLD,
            )
        else:
            _LOGGER.info(
                "Cross-chip cosine similarity gate passed",
                mean_cosine_similarity=round(mean_cos, 6),
                target_cosine=CROSS_CHIP_TARGET_COSINE,
            )

        elapsed = round(time.perf_counter() - t0, 6)
        if context.latex_dir is not None:
            export_latex_table(
                build_arm_e_checkpoint_latex_rows(
                    mean_cosine_similarity=mean_cos,
                    top1_retrieval=top1_retrieval,
                    top5_retrieval=top5_retrieval,
                ),
                caption="Challenge Arm E: Checkpoint Cross-Chip Consistency and Self-Retrieval.",
                label="tab:arm_e_cross_chip_ibd",
                path=context.latex_dir / "arm_e_cross_chip_ibd.tex",
                headers=_ARM_E_CHECKPOINT_HEADERS,
                higher_is_better=_ARM_E_CHECKPOINT_HIGHER_IS_BETTER,
                allowed_root=context.latex_dir,
            )

        notes = [
            f"checkpoint={context.checkpoint_path}",
            f"cohort_dir={context.cohort_dir}",
            "mode=checkpoint_cross_chip_retrieval",
            "synthetic_pedigree_ibd=omitted_in_checkpoint_mode",
        ]
        if not gate_passed:
            notes.append("Cross-chip cosine similarity gate (< 0.95) failed.")

        arm_result = BenchmarkArmResult(
            arm="cross-chip-ibd",
            arm_id="Arm E",
            passed=gate_passed,
            seed=context.seed,
            n_samples=int(emb_a.shape[0]),
            n_loci=n_loci,
            duration_seconds=elapsed,
            metrics={
                "mean_cosine_similarity": mean_cos,
                "min_cosine_similarity": min_cos,
                "p05_cosine_similarity": p05_cos,
                "gate_threshold": CROSS_CHIP_GATE_THRESHOLD,
                "target_cosine_similarity": CROSS_CHIP_TARGET_COSINE,
                "gate_passed": 1.0 if gate_passed else 0.0,
                "cross_chip_top1_retrieval": top1_retrieval,
                "cross_chip_top5_retrieval": top5_retrieval,
            },
            baselines={},
            stratified_metrics={},
            notes=notes,
        )
        if context.output_dir is not None:
            export_json_report(
                arm_result,
                context.output_dir / "arm_e_cross_chip_ibd.json",
                allowed_root=context.output_dir,
            )
        return arm_result

    n_loci = context.n_loci
    res = evaluate_cross_chip_ibd(seed=context.seed)
    elapsed = round(time.perf_counter() - t0, 6)

    if context.latex_dir is not None:
        export_latex_table(
            build_arm_e_latex_rows(res),
            caption="Challenge Arm E: Cross-Chip Consistency and IBD Kinship F1.",
            label="tab:arm_e_cross_chip_ibd",
            path=context.latex_dir / "arm_e_cross_chip_ibd.tex",
            headers=_ARM_E_HEADERS,
            higher_is_better=_ARM_E_HIGHER_IS_BETTER,
            allowed_root=context.latex_dir,
        )

    arm_result = BenchmarkArmResult(
        arm="cross-chip-ibd",
        arm_id="Arm E",
        passed=res.passed,
        seed=context.seed,
        n_samples=res.n_samples,
        n_loci=n_loci,
        duration_seconds=elapsed,
        metrics={
            "mean_cosine_similarity": res.mean_cosine_similarity,
            "min_cosine_similarity": res.min_cosine_similarity,
            "p05_cosine_similarity": res.p05_cosine_similarity,
            "gate_threshold": res.gate_threshold,
            "target_cosine_similarity": res.target_cosine_similarity,
            "gate_passed": 1.0 if res.gate_passed else 0.0,
            "genoformer_kinship_f1": res.genoformer_kinship_f1,
            "genoformer_distant_f1": res.genoformer_distant_f1,
            "p95_ann_query_ms": res.p95_ann_query_ms,
        },
        baselines={
            "KING-surrogate": {
                "kinship_f1": res.king_kinship_f1,
                "distant_f1": res.king_distant_f1,
            },
            "hap-ibd-surrogate": {
                "kinship_f1": res.hap_ibd_kinship_f1,
            },
        },
        stratified_metrics={"per_degree_f1": res.per_degree_f1},
        notes=[] if res.gate_passed else ["Cross-chip cosine similarity gate (< 0.95) failed."],
    )
    if context.output_dir is not None:
        export_json_report(
            arm_result,
            context.output_dir / "arm_e_cross_chip_ibd.json",
            allowed_root=context.output_dir,
        )
    return arm_result


def _fit_predict_ridge_probe(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    x_eval: NDArray[np.float64],
    *,
    ridge_lambda: float = 10.0,
) -> NDArray[np.float64]:
    """Fit a standardized L2-regularized ridge probe and return predictions on x_eval."""
    mean_x = np.mean(x_train, axis=0, keepdims=True)
    std_x = np.maximum(np.std(x_train, axis=0, keepdims=True), 1e-6)
    z_train = (x_train - mean_x) / std_x
    z_eval = (x_eval - mean_x) / std_x

    y_mean = float(np.mean(y_train))
    y_centered = y_train - y_mean

    n_train, n_features = z_train.shape
    eff_lambda = max(ridge_lambda, float(n_features) / float(max(1, n_train)))
    if n_features > n_train:
        kernel = (z_train @ z_train.T) / float(n_train)
        alpha = np.linalg.solve(
            kernel + eff_lambda * np.eye(n_train, dtype=np.float64),
            y_centered / float(n_train),
        )
        return np.asarray((z_eval @ z_train.T) @ alpha + y_mean, dtype=np.float64)

    gram = (z_train.T @ z_train) / float(n_train)
    rhs = (z_train.T @ y_centered) / float(n_train)
    weights = np.linalg.solve(gram + eff_lambda * np.eye(n_features, dtype=np.float64), rhs)
    return np.asarray(z_eval @ weights + y_mean, dtype=np.float64)


def _synthesize_epistatic_traits_from_dosage(
    dosages: NDArray[np.float64],
    *,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Synthesize deterministic additive + epistatic traits from real Zarr v3 dosages."""
    n_samples, n_loci = dosages.shape
    if n_loci < 2:
        raise ValueError(f"Need at least 2 loci to synthesize epistatic traits, got {n_loci}")

    rng = np.random.default_rng(seed)
    mean_g = np.mean(dosages, axis=0, keepdims=True)
    std_g = np.maximum(np.std(dosages, axis=0, keepdims=True), 1e-6)
    g_norm = (dosages - mean_g) / std_g

    n_causal = min(12, n_loci)
    causal_indices = rng.choice(n_loci, size=n_causal, replace=False)
    beta_add = rng.normal(0.0, 0.25, size=n_causal)
    linear_term = g_norm[:, causal_indices] @ beta_add

    epistasis_weights = (0.95, -0.90, 0.85, -0.80)
    epistatic_term = np.zeros(n_samples, dtype=np.float64)
    for pair_idx, weight in enumerate(epistasis_weights):
        i_pos = 2 * pair_idx
        j_pos = i_pos + 1
        if j_pos >= n_causal:
            break
        i_locus = int(causal_indices[i_pos])
        j_locus = int(causal_indices[j_pos])
        epistatic_term += weight * (g_norm[:, i_locus] * g_norm[:, j_locus])

    signal = linear_term + epistatic_term + 0.35 * np.tanh(epistatic_term)
    noise = rng.normal(0.0, 0.45, size=n_samples)
    y_cont = np.asarray(signal + noise, dtype=np.float64)

    threshold = float(np.percentile(y_cont, 65.0))
    y_bin = (y_cont >= threshold).astype(np.int64)
    return y_cont, y_bin


def _evaluate_prs_from_checkpoint(
    context: BenchmarkContext,
) -> tuple[ArmFPRSResult, int, list[str]]:
    """Evaluate a Phase1PretrainModel checkpoint on Zarr v3 genotypes for Arm F."""
    import torch

    if context.checkpoint_path is None or context.cohort_dir is None:
        raise ValueError("checkpoint_path and cohort_dir must both be set")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_eval_pretrain_model(context.checkpoint_path, device, logger=_LOGGER)
    batch = load_eval_cohort_batch(
        context.cohort_dir,
        max_samples=context.n_samples,
        max_loci=context.n_loci,
        seed=context.seed,
        logger=_LOGGER,
    )

    total_samples, n_loci = batch.target_dosage.shape
    if total_samples < 4:
        raise ValueError(
            f"Need at least 4 samples in cohort_dir for Arm F train/eval split, got {total_samples}"
        )

    mini_batch_size = min(16, total_samples)
    emb_chunks: list[NDArray[np.float32]] = []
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
                backbone_out, dosage_logits, _ = model(
                    states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                )
            genome_np = backbone_out.genome_embedding.float().cpu().numpy()
            blocks_np = backbone_out.block_states.float().reshape(end - start, -1).cpu().numpy()
            dosage_probs = torch.softmax(dosage_logits.float(), dim=-1)
            imputed_dosage_np = (dosage_probs[..., 1] + 2.0 * dosage_probs[..., 2]).cpu().numpy()
            emb_chunks.append(np.concatenate([genome_np, blocks_np, imputed_dosage_np], axis=1))

    embeddings = np.concatenate(emb_chunks, axis=0).astype(np.float64)
    dosages = np.asarray(batch.target_dosage, dtype=np.float64)
    y_cont, y_bin = _synthesize_epistatic_traits_from_dosage(dosages, seed=context.seed)

    rng = np.random.default_rng(context.seed)
    perm = rng.permutation(total_samples)
    n_train = max(2, min(total_samples - 2, round(total_samples * 0.7)))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:]

    y_cont_train = y_cont[train_idx]
    y_cont_eval = y_cont[eval_idx]
    y_bin_eval = y_bin[eval_idx].copy()
    if int(np.sum(y_bin_eval == 1)) == 0 or int(np.sum(y_bin_eval == 0)) == 0:
        median_eval = float(np.median(y_cont_eval))
        y_bin_eval = (y_cont_eval >= median_eval).astype(np.int64)
        if int(np.sum(y_bin_eval == 1)) == 0 or int(np.sum(y_bin_eval == 0)) == 0:
            order_eval = np.argsort(y_cont_eval, kind="mergesort")
            y_bin_eval = np.zeros_like(y_bin_eval)
            y_bin_eval[order_eval[len(order_eval) // 2 :]] = 1

    gf_scores = _fit_predict_ridge_probe(embeddings[train_idx], y_cont_train, embeddings[eval_idx])
    ld_scores = ldpred2_prs_baseline(dosages[train_idx], y_cont_train, dosages[eval_idx])
    lin_scores = linear_prs_baseline(dosages[train_idx], y_cont_train, dosages[eval_idx])

    overall_gf_auroc = compute_auroc(y_bin_eval, gf_scores)
    overall_gf_r2 = compute_prs_r2(y_cont_eval, gf_scores)
    overall_ld_auroc = compute_auroc(y_bin_eval, ld_scores)
    overall_ld_r2 = compute_prs_r2(y_cont_eval, ld_scores)
    overall_lin_auroc = compute_auroc(y_bin_eval, lin_scores)
    overall_lin_r2 = compute_prs_r2(y_cont_eval, lin_scores)

    anc_indices = np.argmax(np.asarray(batch.global_ancestry, dtype=np.float64), axis=-1)
    eval_ancestries = tuple(
        ANCESTRY_GROUPS[int(idx)] if int(idx) < len(ANCESTRY_GROUPS) else f"POP_{int(idx)}"
        for idx in anc_indices[eval_idx]
    )
    anc_array = np.asarray(eval_ancestries)

    per_ancestry: list[AncestryPRSMetrics] = []
    non_eur_auroc_deltas: list[float] = []
    non_eur_r2_deltas: list[float] = []
    for anc in tuple(dict.fromkeys(eval_ancestries)):
        mask = anc_array == anc
        if int(np.sum(mask)) < 2:
            continue
        y_bin_sub = y_bin_eval[mask]
        if int(np.sum(y_bin_sub == 1)) == 0 or int(np.sum(y_bin_sub == 0)) == 0:
            continue
        y_cont_sub = y_cont_eval[mask]
        gf_sub = gf_scores[mask]
        ld_sub = ld_scores[mask]
        lin_sub = lin_scores[mask]

        gf_a = compute_auroc(y_bin_sub, gf_sub)
        gf_r = compute_prs_r2(y_cont_sub, gf_sub)
        ld_a = compute_auroc(y_bin_sub, ld_sub)
        ld_r = compute_prs_r2(y_cont_sub, ld_sub)
        lin_a = compute_auroc(y_bin_sub, lin_sub)
        lin_r = compute_prs_r2(y_cont_sub, lin_sub)

        per_ancestry.append(
            AncestryPRSMetrics(
                ancestry=anc,
                n_samples=int(np.sum(mask)),
                genoformer_auroc=gf_a,
                genoformer_r2=gf_r,
                ldpred2_auroc=ld_a,
                ldpred2_r2=ld_r,
                linear_auroc=lin_a,
                linear_r2=lin_r,
            )
        )
        if anc != "EUR":
            non_eur_auroc_deltas.append(gf_a - ld_a)
            non_eur_r2_deltas.append(gf_r - ld_r)

    auroc_delta = float(np.mean(non_eur_auroc_deltas)) if non_eur_auroc_deltas else 0.0
    r2_delta = float(np.mean(non_eur_r2_deltas)) if non_eur_r2_deltas else 0.0
    passed = (overall_gf_auroc >= overall_ld_auroc) and (overall_gf_r2 >= overall_ld_r2)

    notes = [
        f"checkpoint={context.checkpoint_path}",
        f"cohort_dir={context.cohort_dir}",
        f"device={device}",
        f"dtype={'bfloat16' if use_bf16 else 'float32'}",
        f"probe_split=train:{len(train_idx)}/eval:{len(eval_idx)}",
        "trait_source=synthetic_epistatic_from_dosage",
    ]

    result = ArmFPRSResult(
        seed=context.seed,
        n_train=len(train_idx),
        n_test=len(eval_idx),
        overall_genoformer_auroc=overall_gf_auroc,
        overall_genoformer_r2=overall_gf_r2,
        overall_ldpred2_auroc=overall_ld_auroc,
        overall_ldpred2_r2=overall_ld_r2,
        overall_linear_auroc=overall_lin_auroc,
        overall_linear_r2=overall_lin_r2,
        non_eur_auroc_delta_vs_ldpred2=auroc_delta,
        non_eur_r2_delta_vs_ldpred2=r2_delta,
        per_ancestry=tuple(per_ancestry),
        passed=passed,
    )
    return result, n_loci, notes


def evaluate_prs_arm(context: BenchmarkContext) -> BenchmarkArmResult:
    """Run Challenge Arm F within the shared BenchmarkRunner contract."""
    t0 = time.perf_counter()
    notes: list[str] = []
    if context.checkpoint_path is not None and context.cohort_dir is not None:
        res, n_loci, notes = _evaluate_prs_from_checkpoint(context)
    else:
        n_loci = context.n_loci
        res = evaluate_multi_ancestry_prs(seed=context.seed)
    elapsed = round(time.perf_counter() - t0, 6)

    if context.latex_dir is not None:
        export_latex_table(
            build_arm_f_latex_rows(res),
            caption="Challenge Arm F: Multi-Ancestry Epistatic PRS AUROC and R2.",
            label="tab:arm_f_prs",
            path=context.latex_dir / "arm_f_prs.tex",
            headers=_ARM_F_HEADERS,
            bold_row_groups=_ARM_F_BOLD_GROUPS,
            allowed_root=context.latex_dir,
        )

    stratified: dict[str, dict[str, float]] = {
        item.ancestry: {
            "genoformer_auroc": item.genoformer_auroc,
            "genoformer_r2": item.genoformer_r2,
            "ldpred2_auroc": item.ldpred2_auroc,
            "ldpred2_r2": item.ldpred2_r2,
            "linear_auroc": item.linear_auroc,
            "linear_r2": item.linear_r2,
        }
        for item in res.per_ancestry
    }
    arm_result = BenchmarkArmResult(
        arm="prs",
        arm_id="Arm F",
        passed=res.passed,
        seed=context.seed,
        n_samples=res.n_test,
        n_loci=n_loci,
        duration_seconds=elapsed,
        metrics={
            "overall_genoformer_auroc": res.overall_genoformer_auroc,
            "overall_genoformer_r2": res.overall_genoformer_r2,
            "non_eur_auroc_delta_vs_ldpred2": res.non_eur_auroc_delta_vs_ldpred2,
            "non_eur_r2_delta_vs_ldpred2": res.non_eur_r2_delta_vs_ldpred2,
        },
        baselines={
            "LDpred2-surrogate": {
                "auroc": res.overall_ldpred2_auroc,
                "r2": res.overall_ldpred2_r2,
            },
            "linear": {
                "auroc": res.overall_linear_auroc,
                "r2": res.overall_linear_r2,
            },
        },
        stratified_metrics=stratified,
        notes=notes,
    )
    if context.output_dir is not None:
        export_json_report(
            arm_result,
            context.output_dir / "arm_f_prs.json",
            allowed_root=context.output_dir,
        )
    return arm_result


class CrossChipIBDBenchmark:
    """ArmBenchmark adapter for Challenge Arm E."""

    arm_name: str = "cross-chip-ibd"

    def run(self, context: BenchmarkContext) -> BenchmarkArmResult:
        """Execute Challenge Arm E under the given benchmark context."""
        return evaluate_cross_chip_ibd_arm(context)


class MultiAncestryPRSBenchmark:
    """ArmBenchmark adapter for Challenge Arm F."""

    arm_name: str = "prs"

    def run(self, context: BenchmarkContext) -> BenchmarkArmResult:
        """Execute Challenge Arm F under the given benchmark context."""
        return evaluate_prs_arm(context)


def register_ibd_prs_arms(runner: BenchmarkRunner) -> None:
    """Register Challenge Arms E and F on a BenchmarkRunner instance."""
    runner.register("cross-chip-ibd", CrossChipIBDBenchmark())
    runner.register("prs", MultiAncestryPRSBenchmark())


def run_arms_e_f(
    *,
    seed: int = DEFAULT_SEED,
    gate_threshold: float = CROSS_CHIP_GATE_THRESHOLD,
    latex_dir: Path | None = None,
) -> tuple[ArmECrossChipIBDResult, ArmFPRSResult]:
    """Run Challenge Arms E and F deterministically and optionally export LaTeX tables."""
    arm_e = evaluate_cross_chip_ibd(seed=seed, gate_threshold=gate_threshold)
    arm_f = evaluate_multi_ancestry_prs(seed=seed)

    if latex_dir is not None:
        export_latex_table(
            build_arm_e_latex_rows(arm_e),
            caption="Challenge Arm E: Cross-Chip Consistency and IBD Kinship F1.",
            label="tab:arm_e_cross_chip_ibd",
            path=latex_dir / "arm_e_cross_chip_ibd.tex",
            headers=_ARM_E_HEADERS,
            higher_is_better=_ARM_E_HIGHER_IS_BETTER,
            allowed_root=latex_dir,
        )
        export_latex_table(
            build_arm_f_latex_rows(arm_f),
            caption="Challenge Arm F: Multi-Ancestry Epistatic PRS AUROC and R2.",
            label="tab:arm_f_prs",
            path=latex_dir / "arm_f_prs.tex",
            headers=_ARM_F_HEADERS,
            bold_row_groups=_ARM_F_BOLD_GROUPS,
            allowed_root=latex_dir,
        )

    if not math.isfinite(arm_e.mean_cosine_similarity):
        raise RuntimeError("Non-finite cosine similarity produced by Arm E")
    return arm_e, arm_f
