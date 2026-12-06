"""Query PGS Catalog for permissive GRCh38 scores, download chr22 files, and evaluate vs. ridge probe."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import tempfile
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import zarr
from numpy.typing import NDArray

PGS_REST_SCORE_ALL_URL: Final[str] = "https://www.pgscatalog.org/rest/score/all"
PGS_REST_SCORE_URL_TEMPLATE: Final[str] = "https://www.pgscatalog.org/rest/score/{pgs_id}"
DEFAULT_SCORE_IDS: Final[tuple[str, ...]] = ("PGS000012", "PGS000036", "PGS000092")
VALID_BASES: Final[frozenset[str]] = frozenset({"A", "C", "G", "T"})

_RESTRICTIVE_LICENSE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bnon[- ]?commercial\b", re.IGNORECASE),
    re.compile(r"\bby[- ]?nc\b", re.IGNORECASE),
    re.compile(r"\bby[- ]?nd\b", re.IGNORECASE),
    re.compile(r"\bno[- ]?derivatives?\b", re.IGNORECASE),
    re.compile(r"\bcommercial purposes\b", re.IGNORECASE),
    re.compile(r"\bcommercial use\b", re.IGNORECASE),
    re.compile(r"\bacademic community\b", re.IGNORECASE),
    re.compile(r"\bacademic use\b", re.IGNORECASE),
    re.compile(r"\bresearch use only\b", re.IGNORECASE),
    re.compile(r"\brestricted\b", re.IGNORECASE),
    re.compile(r"\bpermission required\b", re.IGNORECASE),
    re.compile(r"\bproprietary\b", re.IGNORECASE),
    re.compile(r"\bcontact\b.*\b(commercial|licen[cs]e|partnering)\b", re.IGNORECASE),
)

_PERMISSIVE_LICENSE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bcc0\b", re.IGNORECASE),
    re.compile(r"\bpublic domain\b", re.IGNORECASE),
    re.compile(r"\bcc[- ]?by\b", re.IGNORECASE),
    re.compile(r"\bmit\b", re.IGNORECASE),
    re.compile(r"\bapache\b", re.IGNORECASE),
    re.compile(r"\bbsd\b", re.IGNORECASE),
    re.compile(r"\bunlicense\b", re.IGNORECASE),
    re.compile(r"ebi\.ac\.uk/about/terms-of-use", re.IGNORECASE),
    re.compile(r"\bebi terms of use\b", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class PGSScoringVariant:
    """Single harmonized GRCh38 variant entry from a PGS Catalog scoring file."""

    chr_name: str
    position_bp: int
    effect_allele: str
    other_allele: str
    effect_weight: float


@dataclass(frozen=True, slots=True)
class PGSOverlapResult:
    """Linear PGS scores and SNP overlap statistics on a Zarr cohort."""

    n_chr22_variants: int
    n_overlap_snps: int
    matched_positions: tuple[int, ...]
    scores: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PGSEvalMetrics:
    """Evaluation summary comparing real PGS linear scores against a ridge probe."""

    pgs_id: str
    trait_reported: str
    license_text: str
    n_chr22_variants: int
    n_overlap_snps: int
    pgs_std: float
    n_train: int
    n_eval: int
    ridge_probe_r2: float
    ridge_probe_pearson_r: float
    ridge_probe_auroc: float
    dosage_ridge_r2: float
    dosage_ridge_pearson_r: float
    dosage_ridge_auroc: float


def _validate_https_url(url: str) -> str:
    stripped = url.strip()
    if not stripped.startswith("https://"):
        raise ValueError(f"Only https:// URLs are permitted, got: {url!r}")
    return stripped


def _urlopen_https(url: str, *, timeout_s: float = 30.0) -> Any:
    checked = _validate_https_url(url)
    req = urllib.request.Request(  # noqa: S310
        checked,
        headers={"User-Agent": "genoformer-pgs-ingest/1.0", "Accept": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout_s)  # noqa: S310 - scheme validated as https://


def is_permissive_license(
    license_text: str | None,
    terms_licenses: str | None = None,
) -> bool:
    """Return True iff license/terms are non-empty, permissive, and free of non-commercial clauses."""
    combined_parts = [
        part.strip() for part in (license_text, terms_licenses) if part and part.strip()
    ]
    if not combined_parts:
        return False
    combined = " ".join(combined_parts)
    if any(pattern.search(combined) for pattern in _RESTRICTIVE_LICENSE_PATTERNS):
        return False
    return any(pattern.search(combined) for pattern in _PERMISSIVE_LICENSE_PATTERNS)


def extract_grch38_harmonized_url(record: Mapping[str, Any]) -> str | None:
    """Extract the GRCh38 harmonized scoring file URL from a PGS Catalog score record."""
    harm = record.get("ftp_harmonized_scoring_files")
    if not isinstance(harm, Mapping):
        return None
    grch38 = harm.get("GRCh38")
    if not isinstance(grch38, Mapping):
        return None
    url = grch38.get("positions")
    if not isinstance(url, str) or not url.strip():
        return None
    return url.strip()


def filter_permissive_scores(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Filter PGS Catalog API records to permissive licenses with GRCh38 harmonized URLs."""
    kept: list[dict[str, Any]] = []
    for record in records:
        lic = record.get("license")
        terms = record.get("terms_licenses")
        lic_str = lic if isinstance(lic, str) else None
        terms_str = terms if isinstance(terms, str) else None
        if not is_permissive_license(lic_str, terms_str):
            continue
        if extract_grch38_harmonized_url(record) is None:
            continue
        kept.append(dict(record))
    return kept


def fetch_pgs_score_metadata(pgs_id: str, *, timeout_s: float = 30.0) -> dict[str, Any]:
    """Fetch metadata for a single PGS Catalog score ID via the REST API."""
    url = PGS_REST_SCORE_URL_TEMPLATE.format(pgs_id=pgs_id.strip())
    with _urlopen_https(url, timeout_s=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object for {pgs_id}, got {type(payload).__name__}")
    return payload


def query_pgs_catalog_scores(
    *,
    limit: int = 100,
    min_variants: int = 5000,
    timeout_s: float = 30.0,
) -> list[dict[str, Any]]:
    """Query PGS Catalog `/rest/score/all` and return permissive GRCh38 candidates."""
    url = f"{PGS_REST_SCORE_ALL_URL}?limit={limit}"
    with _urlopen_https(url, timeout_s=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Expected 'results' list from PGS Catalog API")
    permissive = filter_permissive_scores(results)
    return [r for r in permissive if int(r.get("variants_number") or 0) >= min_variants]


def download_scoring_file(
    url: str,
    dest_path: Path,
    *,
    force: bool = False,
    timeout_s: float = 60.0,
) -> tuple[Path, str]:
    """Download a gzipped scoring file atomically and return (path, sha256)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not force:
        digest = hashlib.sha256(dest_path.read_bytes()).hexdigest()
        return dest_path, digest

    checked = _validate_https_url(url)
    req = urllib.request.Request(  # noqa: S310
        checked,
        headers={"User-Agent": "genoformer-pgs-ingest/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        data = resp.read()

    digest = hashlib.sha256(data).hexdigest()
    with tempfile.NamedTemporaryFile(
        dir=dest_path.parent,
        prefix=f".{dest_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    tmp_path.replace(dest_path)
    return dest_path, digest


def _normalize_chr(raw_chr: str) -> str:
    cleaned = raw_chr.strip()
    if cleaned.lower().startswith("chr"):
        cleaned = cleaned[3:]
    return cleaned


def parse_pgs_header_and_chr_variants(
    gz_path: Path,
    *,
    target_chr: str = "22",
) -> tuple[dict[str, str], list[PGSScoringVariant]]:
    """Parse PGS Catalog v2.0 harmonized GRCh38 scoring file header and target-chr variants."""
    norm_target = _normalize_chr(target_chr)
    header_meta: dict[str, str] = {}
    variants: list[PGSScoringVariant] = []
    col_index: dict[str, int] | None = None

    with gzip.open(gz_path, "rt", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("#"):
                stripped = line.lstrip("#").strip()
                if "=" in stripped:
                    key, value = stripped.split("=", 1)
                    header_meta[key.strip()] = value.strip()
                continue
            if col_index is None:
                columns = line.split("\t")
                col_index = {name: idx for idx, name in enumerate(columns)}
                continue

            parts = line.split("\t")
            chr_idx = col_index.get("hm_chr", col_index.get("chr_name"))
            pos_idx = col_index.get("hm_pos", col_index.get("chr_position"))
            eff_idx = col_index.get("effect_allele")
            oth_idx = col_index.get("other_allele")
            inf_oth_idx = col_index.get("hm_inferOtherAllele")
            w_idx = col_index.get("effect_weight")
            if chr_idx is None or pos_idx is None or eff_idx is None or w_idx is None:
                raise ValueError(f"Missing required PGS columns in {gz_path}: {list(col_index)}")

            if max(chr_idx, pos_idx, eff_idx, w_idx) >= len(parts):
                continue
            chrom = _normalize_chr(parts[chr_idx])
            if chrom != norm_target:
                continue

            raw_pos = parts[pos_idx].strip()
            raw_weight = parts[w_idx].strip()
            if not raw_pos or not raw_weight:
                continue
            try:
                pos_bp = int(raw_pos)
                weight = float(raw_weight)
            except ValueError:
                continue
            if not np.isfinite(weight):
                continue

            eff_allele = parts[eff_idx].strip().upper()
            other_allele = ""
            if oth_idx is not None and oth_idx < len(parts):
                other_allele = parts[oth_idx].strip().upper()
            if not other_allele and inf_oth_idx is not None and inf_oth_idx < len(parts):
                other_allele = parts[inf_oth_idx].strip().upper()

            if eff_allele not in VALID_BASES:
                continue
            if other_allele and other_allele not in VALID_BASES:
                continue

            variants.append(
                PGSScoringVariant(
                    chr_name=chrom,
                    position_bp=pos_bp,
                    effect_allele=eff_allele,
                    other_allele=other_allele,
                    effect_weight=weight,
                )
            )

    return header_meta, variants


def _decode_ascii_alleles(arr: NDArray[np.uint8]) -> NDArray[np.str_]:
    return np.asarray([chr(int(code)) for code in arr], dtype="U1")


def _read_zarr_array(group: zarr.Group, key: str, dtype: np.dtype[Any] | type[Any]) -> NDArray[Any]:
    node = group[key]
    if isinstance(node, zarr.Group):
        raise TypeError(f"Expected zarr array for {key!r}, got Group")
    return np.asarray(node[:], dtype=dtype)


def load_zarr_chr_loci_and_dosages(
    zarr_path: Path,
    *,
    target_chr: int = 22,
    max_samples: int | None = None,
    max_loci: int | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.str_], NDArray[np.str_], NDArray[np.float64]]:
    """Load GRCh38 positions, ref/alt bases, and alt allele dosages from a Zarr v3 cohort."""
    shard_path = zarr_path
    if (zarr_path / "shard_0000.zarr").is_dir():
        shard_path = zarr_path / "shard_0000.zarr"
    group = zarr.open(shard_path, mode="r")
    if not isinstance(group, zarr.Group):
        raise TypeError(f"Expected zarr.Group at {shard_path}")

    chroms = _read_zarr_array(group, "chromosomes", np.int64)
    positions_bp = _read_zarr_array(group, "positions_bp", np.int64)
    ref_raw = _read_zarr_array(group, "ref_alleles", np.uint8)
    alt_raw = _read_zarr_array(group, "alt_alleles", np.uint8)
    haps = _read_zarr_array(group, "haplotypes", np.uint8)

    if max_samples is not None:
        haps = haps[:max_samples]
    locus_mask = chroms == target_chr
    if max_loci is not None:
        idx = np.flatnonzero(locus_mask)[:max_loci]
    else:
        idx = np.flatnonzero(locus_mask)

    dosages = haps[:, idx, 0].astype(np.float64) + haps[:, idx, 1].astype(np.float64)
    return (
        positions_bp[idx],
        _decode_ascii_alleles(ref_raw[idx]),
        _decode_ascii_alleles(alt_raw[idx]),
        dosages,
    )


def compute_linear_pgs_scores(
    variants: Sequence[PGSScoringVariant],
    positions_bp: NDArray[np.int64],
    ref_bases: NDArray[np.str_],
    alt_bases: NDArray[np.str_],
    dosages: NDArray[np.float64],
) -> PGSOverlapResult:
    """Compute linear PGS scores over exact GRCh38 position + allele matches."""
    pos_to_indices: dict[int, list[int]] = {}
    for locus_idx, pos in enumerate(positions_bp):
        pos_to_indices.setdefault(int(pos), []).append(locus_idx)

    n_samples = int(dosages.shape[0])
    scores = np.zeros(n_samples, dtype=np.float64)
    matched_positions: list[int] = []

    for var in variants:
        candidate_indices = pos_to_indices.get(var.position_bp)
        if not candidate_indices:
            continue
        for locus_idx in candidate_indices:
            ref_b = str(ref_bases[locus_idx])
            alt_b = str(alt_bases[locus_idx])
            if var.effect_allele == alt_b and (not var.other_allele or var.other_allele == ref_b):
                scores += var.effect_weight * dosages[:, locus_idx]
                matched_positions.append(var.position_bp)
                break
            if var.effect_allele == ref_b and (not var.other_allele or var.other_allele == alt_b):
                scores += var.effect_weight * (2.0 - dosages[:, locus_idx])
                matched_positions.append(var.position_bp)
                break

    return PGSOverlapResult(
        n_chr22_variants=len(variants),
        n_overlap_snps=len(matched_positions),
        matched_positions=tuple(matched_positions),
        scores=scores,
    )


def fit_predict_ridge_probe(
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
    gram = (z_train.T @ z_train) / float(n_train)
    rhs = (z_train.T @ y_centered) / float(n_train)
    weights = np.linalg.solve(gram + ridge_lambda * np.eye(n_features, dtype=np.float64), rhs)
    return np.asarray(z_eval @ weights + y_mean, dtype=np.float64)


def compute_prs_r2(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Compute coefficient of determination (R^2) between y_true and y_pred."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def compute_pearson_r(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Compute Pearson correlation coefficient between y_true and y_pred."""
    y_t = y_true - np.mean(y_true)
    y_p = y_pred - np.mean(y_pred)
    denom = float(np.sqrt(np.sum(y_t**2) * np.sum(y_p**2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(y_t * y_p) / denom)


def compute_auroc(y_bin: NDArray[np.int64], y_score: NDArray[np.float64]) -> float:
    """Compute ROC-AUC via Mann-Whitney U rank statistic."""
    pos_mask = y_bin == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(y_bin) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    return (pos_rank_sum - (n_pos * (n_pos + 1) / 2.0)) / float(n_pos * n_neg)


def _extract_checkpoint_embeddings(
    checkpoint_path: Path,
    val_dir: Path,
    *,
    max_samples: int,
    max_loci: int,
    seed: int,
) -> tuple[
    NDArray[np.float64], NDArray[np.int64], NDArray[np.str_], NDArray[np.str_], NDArray[np.float64]
]:
    import torch

    from genoformer.bench.common import load_eval_cohort_batch, load_eval_pretrain_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_eval_pretrain_model(checkpoint_path, device)
    batch = load_eval_cohort_batch(
        val_dir,
        max_samples=max_samples,
        max_loci=max_loci,
        seed=seed,
    )

    total_samples = int(batch.target_dosage.shape[0])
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
                backbone_out, _, _ = model(
                    states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                )
            emb_chunks.append(backbone_out.genome_embedding.float().cpu().numpy())

    embeddings = np.concatenate(emb_chunks, axis=0).astype(np.float64)
    pos_bp = np.asarray(batch.positions_bp[0], dtype=np.int64)
    ref_bases = _decode_ascii_alleles(np.asarray(batch.ref_alleles[0], dtype=np.uint8))
    alt_bases = _decode_ascii_alleles(np.asarray(batch.alt_alleles[0], dtype=np.uint8))
    dosages = np.asarray(batch.target_dosage, dtype=np.float64)
    return embeddings, pos_bp, ref_bases, alt_bases, dosages


def evaluate_pgs_score_with_embeddings(
    *,
    pgs_id: str,
    trait_reported: str,
    license_text: str,
    variants: Sequence[PGSScoringVariant],
    embeddings: NDArray[np.float64],
    positions_bp: NDArray[np.int64],
    ref_bases: NDArray[np.str_],
    alt_bases: NDArray[np.str_],
    dosages: NDArray[np.float64],
    seed: int = 42,
) -> PGSEvalMetrics:
    """Evaluate a ridge probe on checkpoint embeddings against real PGS linear scores."""
    overlap = compute_linear_pgs_scores(variants, positions_bp, ref_bases, alt_bases, dosages)
    n_samples = int(dosages.shape[0])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_train = max(2, min(n_samples - 2, round(n_samples * 0.7)))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:]

    y_all = overlap.scores
    y_train = y_all[train_idx]
    y_eval = y_all[eval_idx]
    threshold = float(np.percentile(y_all, 65.0))
    y_bin_eval = (y_eval >= threshold).astype(np.int64)
    if int(np.sum(y_bin_eval == 1)) == 0 or int(np.sum(y_bin_eval == 0)) == 0:
        y_bin_eval = (y_eval >= float(np.median(y_eval))).astype(np.int64)

    probe_pred = fit_predict_ridge_probe(embeddings[train_idx], y_train, embeddings[eval_idx])
    dosage_pred = fit_predict_ridge_probe(dosages[train_idx], y_train, dosages[eval_idx])

    return PGSEvalMetrics(
        pgs_id=pgs_id,
        trait_reported=trait_reported,
        license_text=license_text,
        n_chr22_variants=overlap.n_chr22_variants,
        n_overlap_snps=overlap.n_overlap_snps,
        pgs_std=float(np.std(y_all)),
        n_train=n_train,
        n_eval=len(eval_idx),
        ridge_probe_r2=compute_prs_r2(y_eval, probe_pred),
        ridge_probe_pearson_r=compute_pearson_r(y_eval, probe_pred),
        ridge_probe_auroc=compute_auroc(y_bin_eval, probe_pred),
        dosage_ridge_r2=compute_prs_r2(y_eval, dosage_pred),
        dosage_ridge_pearson_r=compute_pearson_r(y_eval, dosage_pred),
        dosage_ridge_auroc=compute_auroc(y_bin_eval, dosage_pred),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score-ids",
        nargs="+",
        default=list(DEFAULT_SCORE_IDS),
        help="PGS Catalog IDs to verify permissive license and download.",
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Also query /rest/score/all to discover permissive GRCh38 scores.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/pgs_catalog"),
        help="Directory for downloaded GRCh38 harmonized scoring files.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/phase1_rtx5070_nygc_qarm/checkpoints/step_00002500"),
        help="Checkpoint directory to evaluate with ridge probe.",
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("data/real_1000g_nygc_chr22_qarm/val"),
        help="Validation Zarr v3 cohort directory.",
    )
    parser.add_argument("--max-samples", type=int, default=602)
    parser.add_argument("--max-loci", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Download permissive GRCh38 PGS files and evaluate checkpoint ridge probe vs. real PGS."""
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    if args.discover:
        discovered = query_pgs_catalog_scores(limit=100, min_variants=5000)
        candidates.extend(discovered[:3])
    else:
        for pgs_id in args.score_ids:
            meta = fetch_pgs_score_metadata(pgs_id)
            candidates.append(meta)

    permissive_records = filter_permissive_scores(candidates)
    if not permissive_records:
        raise RuntimeError("No permissive GRCh38 PGS Catalog scores passed license filtering.")

    embeddings, pos_bp, ref_bases, alt_bases, dosages = _extract_checkpoint_embeddings(
        args.checkpoint,
        args.val_dir,
        max_samples=args.max_samples,
        max_loci=args.max_loci,
        seed=args.seed,
    )

    manifest_entries: list[dict[str, Any]] = []
    eval_results: list[dict[str, Any]] = []
    for record in permissive_records:
        pgs_id = str(record["id"])
        trait = str(record.get("trait_reported") or "")
        lic_text = str(record.get("license") or "")
        url = extract_grch38_harmonized_url(record)
        if url is None:
            continue
        dest = args.output_dir / f"{pgs_id}_hmPOS_GRCh38.txt.gz"
        downloaded_path, sha256 = download_scoring_file(url, dest, force=args.force)
        header_meta, variants = parse_pgs_header_and_chr_variants(downloaded_path, target_chr="22")

        file_lic = header_meta.get("license")
        file_terms = header_meta.get("terms_licenses")
        if (file_lic or file_terms) and not is_permissive_license(file_lic or lic_text, file_terms):
            continue

        metrics = evaluate_pgs_score_with_embeddings(
            pgs_id=pgs_id,
            trait_reported=trait,
            license_text=lic_text,
            variants=variants,
            embeddings=embeddings,
            positions_bp=pos_bp,
            ref_bases=ref_bases,
            alt_bases=alt_bases,
            dosages=dosages,
            seed=args.seed,
        )
        manifest_entries.append(
            {
                "pgs_id": pgs_id,
                "trait_reported": trait,
                "license": lic_text,
                "url": url,
                "file": downloaded_path.name,
                "sha256": sha256,
                "n_chr22_variants": metrics.n_chr22_variants,
                "n_overlap_snps": metrics.n_overlap_snps,
            }
        )
        eval_results.append(
            {
                "pgs_id": metrics.pgs_id,
                "trait_reported": metrics.trait_reported,
                "n_chr22_variants": metrics.n_chr22_variants,
                "n_overlap_snps": metrics.n_overlap_snps,
                "pgs_std": round(metrics.pgs_std, 6),
                "n_train": metrics.n_train,
                "n_eval": metrics.n_eval,
                "ridge_probe_r2": round(metrics.ridge_probe_r2, 4),
                "ridge_probe_pearson_r": round(metrics.ridge_probe_pearson_r, 4),
                "ridge_probe_auroc": round(metrics.ridge_probe_auroc, 4),
                "dosage_ridge_r2": round(metrics.dosage_ridge_r2, 4),
                "dosage_ridge_pearson_r": round(metrics.dosage_ridge_pearson_r, 4),
                "dosage_ridge_auroc": round(metrics.dosage_ridge_auroc, 4),
            }
        )

    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "checkpoint": str(args.checkpoint),
        "val_dir": str(args.val_dir),
        "n_samples": int(dosages.shape[0]),
        "n_loci": int(dosages.shape[1]),
        "scores": manifest_entries,
        "evaluation": eval_results,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
