"""Run real external genomic baselines (Beagle 5.5, ADMIXTURE 1.4, KING 2.3) on Zarr v3 splits."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from genoformer.bench.ancestry import (
    compute_classification_accuracy,
    compute_cross_entropy,
    compute_dirichlet_l1_error,
)
from genoformer.bench.common import load_eval_multi_window_batches
from genoformer.bench.imputation_phasing import (
    compute_genotype_concordance,
    compute_r2,
    compute_switch_and_flip_errors,
)
from genoformer.data.loader import ChipMaskCollator, CohortSample, ZarrCohortDataset
from genoformer.data.tokens import STATE_MASK, STATE_UNPROBED

_ALLELE_STR = ("A", "C", "G", "T", "N")
_KING_DUPLICATE_THRESHOLD = 0.354


def _deduplicate_loci(
    positions_bp: np.ndarray,
    ref_alleles: np.ndarray,
    alt_alleles: np.ndarray,
) -> np.ndarray:
    """Return sorted indices of unique (pos, ref, alt) markers."""
    seen: set[tuple[int, str, str]] = set()
    keep: list[int] = []
    for loc in range(len(positions_bp)):
        pos = int(positions_bp[loc])
        ref_a = _ALLELE_STR[min(int(ref_alleles[loc]), 4)]
        alt_a = _ALLELE_STR[min(int(alt_alleles[loc]), 4)]
        if ref_a == alt_a:
            alt_a = "G" if ref_a != "G" else "A"
        key = (pos, ref_a, alt_a)
        if key not in seen:
            seen.add(key)
            keep.append(loc)
    return np.asarray(keep, dtype=np.int64)


def _to_exec_path(path: Path, wsl_distro: str | None) -> str:
    """Convert a local Path to a WSL /mnt/<drive>/... path when running inside WSL."""
    resolved = path.resolve()
    if wsl_distro is None:
        return str(resolved)
    drive = resolved.drive.rstrip(":").lower()
    if drive:
        rel = resolved.as_posix().split(":/", 1)[1]
        return f"/mnt/{drive}/{rel}"
    return resolved.as_posix()


def _build_cmd(binary: str, args: list[str], wsl_distro: str | None) -> list[str]:
    """Construct an argv list for either native execution or WSL delegation."""
    if wsl_distro is not None:
        return ["wsl", "-d", wsl_distro, "--", binary, *args]
    return [binary, *args]


def _collect_unique_samples(
    cohort_dir: Path,
    *,
    max_samples: int,
    window_size: int,
    seed: int,
) -> list[CohortSample]:
    """Stream up to max_samples unique individuals (window 0) from a Zarr v3 cohort."""
    ds = ZarrCohortDataset(
        cohort_dir,
        verify_manifest=True,
        window_size=window_size,
        window_stride=window_size,
        shuffle_shards=False,
        seed=seed,
    )
    samples: list[CohortSample] = []
    seen: set[str] = set()
    for sample in ds.iter_worker(worker_id=0, num_workers=1):
        base_id = sample.sample_id.rsplit(":w", 1)[0]
        if base_id in seen:
            continue
        seen.add(base_id)
        samples.append(sample)
        if len(samples) >= max_samples:
            break
    return samples


def _write_vcf(
    path: Path,
    *,
    chrom: int,
    positions_bp: np.ndarray,
    ref_alleles: np.ndarray,
    alt_alleles: np.ndarray,
    sample_ids: list[str],
    gt_matrix: list[list[str]],
) -> None:
    """Write a minimal valid VCFv4.2 file (loci x samples)."""
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write(f"##contig=<ID={chrom}>\n")
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t")
        fh.write("\t".join(sample_ids) + "\n")
        for locus_idx in range(len(positions_bp)):
            pos = int(positions_bp[locus_idx])
            ref_a = _ALLELE_STR[min(int(ref_alleles[locus_idx]), 4)]
            alt_a = _ALLELE_STR[min(int(alt_alleles[locus_idx]), 4)]
            if ref_a == alt_a:
                alt_a = "G" if ref_a != "G" else "A"
            row = "\t".join(gt_matrix[locus_idx])
            fh.write(f"{chrom}\t{pos}\t.\t{ref_a}\t{alt_a}\t.\tPASS\t.\tGT\t{row}\n")


def _write_plink_fileset(
    prefix: Path,
    *,
    chrom: int,
    positions_bp: np.ndarray,
    ref_alleles: np.ndarray,
    alt_alleles: np.ndarray,
    fids: list[str],
    iids: list[str],
    dosage_matrix: np.ndarray,
    missing_mask: np.ndarray,
    pop_labels: list[str] | None = None,
) -> Path:
    """Write a PLINK 1 SNP-major binary fileset (.bed/.bim/.fam and optional .pop).

    dosage_matrix and missing_mask have shape (n_samples, n_loci).
    """
    n_samples, n_loci = dosage_matrix.shape
    bed_path = prefix.with_suffix(".bed")
    bim_path = prefix.with_suffix(".bim")
    fam_path = prefix.with_suffix(".fam")

    # PLINK 1 SNP-major encoding: 0 -> 00, missing -> 01, 1 -> 10, 2 -> 11.
    codes = np.where(
        missing_mask,
        1,
        np.where(dosage_matrix == 0, 0, np.where(dosage_matrix == 1, 2, 3)),
    ).astype(np.uint8)

    pad = (-n_samples) % 4
    if pad > 0:
        codes = np.pad(codes, ((0, pad), (0, 0)), mode="constant", constant_values=0)
    # Reshape to (n_loci, n_bytes_per_snp, 4) and pack 4 samples per byte (LSB first).
    codes_t = codes.T.reshape(n_loci, -1, 4)
    packed = (
        codes_t[:, :, 0]
        | (codes_t[:, :, 1] << 2)
        | (codes_t[:, :, 2] << 4)
        | (codes_t[:, :, 3] << 6)
    ).astype(np.uint8)

    with bed_path.open("wb") as fh:
        fh.write(b"\x6c\x1b\x01")
        fh.write(packed.tobytes())

    with bim_path.open("w", encoding="utf-8", newline="\n") as fh:
        for loc in range(n_loci):
            pos = int(positions_bp[loc])
            ref_a = _ALLELE_STR[min(int(ref_alleles[loc]), 4)]
            alt_a = _ALLELE_STR[min(int(alt_alleles[loc]), 4)]
            if ref_a == alt_a:
                alt_a = "G" if ref_a != "G" else "A"
            fh.write(f"{chrom}\tchr{chrom}_{pos}_{loc}\t0\t{pos}\t{ref_a}\t{alt_a}\n")

    with fam_path.open("w", encoding="utf-8", newline="\n") as fh:
        for fid, iid in zip(fids, iids, strict=True):
            fh.write(f"{fid}\t{iid}\t0\t0\t0\t-9\n")

    if pop_labels is not None:
        pop_path = prefix.with_suffix(".pop")
        with pop_path.open("w", encoding="utf-8", newline="\n") as fh:
            for lbl in pop_labels:
                fh.write(f"{lbl}\n")

    return bed_path


def _parse_beagle_vcf(
    vcf_gz: Path,
    n_samples: int,
    n_loci: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse Beagle output VCF.gz into (dosages, hap0, hap1) of shape (n_samples, n_loci)."""
    dosages = np.zeros((n_samples, n_loci), dtype=np.float64)
    hap0 = np.zeros((n_samples, n_loci), dtype=np.int64)
    hap1 = np.zeros((n_samples, n_loci), dtype=np.int64)
    locus_idx = 0
    with gzip.open(vcf_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            if locus_idx >= n_loci:
                break
            parts = line.rstrip("\n").split("\t")
            fmt_fields = parts[8].split(":")
            gt_pos = fmt_fields.index("GT")
            ds_pos = fmt_fields.index("DS") if "DS" in fmt_fields else -1
            for s_idx in range(n_samples):
                vals = parts[9 + s_idx].split(":")
                gt = vals[gt_pos]
                sep = "|" if "|" in gt else "/"
                a0_s, a1_s = gt.split(sep, 1)
                a0 = int(a0_s) if a0_s.isdigit() else 0
                a1 = int(a1_s) if a1_s.isdigit() else 0
                hap0[s_idx, locus_idx] = a0
                hap1[s_idx, locus_idx] = a1
                if ds_pos >= 0 and ds_pos < len(vals):
                    dosages[s_idx, locus_idx] = float(vals[ds_pos])
                else:
                    dosages[s_idx, locus_idx] = float(a0 + a1)
            locus_idx += 1
    return dosages, hap0, hap1


def run_beagle_baseline(
    *,
    beagle_jar: Path,
    train_dir: Path,
    val_dir: Path,
    max_ref_samples: int,
    max_val_samples: int,
    n_loci: int,
    seed: int,
    java_bin: str = "java",
    threads: int = 4,
) -> dict[str, object]:
    """Run real Beagle 5.5 imputation & phasing on window 0 of Zarr v3 val cohort."""
    t0 = time.perf_counter()
    val_batch = load_eval_multi_window_batches(
        [val_dir],
        max_individuals=max_val_samples,
        max_windows_per_chrom=1,
        max_loci=n_loci,
        seed=seed,
    )[0]
    n_val, actual_loci = val_batch.target_dosage.shape
    chrom = int(val_batch.chromosomes[0, 0])
    positions_bp = val_batch.positions_bp[0]
    ref_alleles = val_batch.ref_alleles[0]
    alt_alleles = val_batch.alt_alleles[0]

    ref_samples = _collect_unique_samples(
        train_dir, max_samples=max_ref_samples, window_size=actual_loci, seed=seed
    )
    keep_arr = _deduplicate_loci(positions_bp, ref_alleles, alt_alleles)
    keep_loci = keep_arr.tolist()
    n_kept = len(keep_loci)

    ref_ids = [f"REF_{i}" for i in range(len(ref_samples))]
    ref_gt: list[list[str]] = [
        [f"{int(s.hap0[loc])}|{int(s.hap1[loc])}" for s in ref_samples] for loc in keep_loci
    ]

    val_ids = [f"VAL_{i}" for i in range(n_val)]
    input_states = val_batch.view_a.input_states
    true_dosage = val_batch.target_dosage
    masked_mask = (input_states == STATE_MASK) | (input_states == STATE_UNPROBED)

    val_gt: list[list[str]] = []
    for loc in keep_loci:
        row: list[str] = []
        for s_idx in range(n_val):
            if masked_mask[s_idx, loc]:
                row.append("./.")
            else:
                d = int(true_dosage[s_idx, loc])
                row.append("0/0" if d == 0 else ("0/1" if d == 1 else "1/1"))
        val_gt.append(row)

    with tempfile.TemporaryDirectory(prefix="genoformer_beagle_") as tmpdir:
        tmp = Path(tmpdir)
        ref_vcf = tmp / "ref.vcf"
        val_vcf = tmp / "val_masked.vcf"
        out_prefix = tmp / "beagle_out"

        _write_vcf(
            ref_vcf,
            chrom=chrom,
            positions_bp=positions_bp[keep_arr],
            ref_alleles=ref_alleles[keep_arr],
            alt_alleles=alt_alleles[keep_arr],
            sample_ids=ref_ids,
            gt_matrix=ref_gt,
        )
        _write_vcf(
            val_vcf,
            chrom=chrom,
            positions_bp=positions_bp[keep_arr],
            ref_alleles=ref_alleles[keep_arr],
            alt_alleles=alt_alleles[keep_arr],
            sample_ids=val_ids,
            gt_matrix=val_gt,
        )

        cmd = [
            java_bin,
            "-Xmx4g",
            "-jar",
            str(beagle_jar),
            f"gt={val_vcf}",
            f"ref={ref_vcf}",
            f"out={out_prefix}",
            f"nthreads={threads}",
            f"seed={seed}",
            "gp=true",
        ]
        # Argv array uses validated java executable and local VCF/JAR paths without a shell.
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if proc.returncode != 0:
            raise RuntimeError(
                f"Beagle exited with {proc.returncode}: {proc.stderr[-1000:] or proc.stdout[-1000:]}"
            )

        out_vcf = Path(f"{out_prefix}.vcf.gz")
        pred_dosages, pred_h0, pred_h1 = _parse_beagle_vcf(out_vcf, n_val, n_kept)

    eval_mask = (val_batch.view_a.mlm_mask | (~val_batch.view_a.probe_mask))[:, keep_arr]
    y_true_masked = true_dosage[:, keep_arr][eval_mask].astype(np.float64)
    y_pred_masked = pred_dosages[eval_mask].astype(np.float64)
    r2_overall = compute_r2(y_true_masked, y_pred_masked)
    concordance = compute_genotype_concordance(y_true_masked, y_pred_masked)

    val_samples = _collect_unique_samples(
        val_dir, max_samples=n_val, window_size=actual_loci, seed=seed
    )
    sers, fers = [], []
    for i in range(n_val):
        ser, fer = compute_switch_and_flip_errors(
            val_samples[i].hap0.astype(np.int64)[keep_arr],
            val_samples[i].hap1.astype(np.int64)[keep_arr],
            pred_h0[i],
            pred_h1[i],
        )
        sers.append(ser)
        fers.append(fer)

    return {
        "tool": "Beagle 5.5 (real JVM)",
        "beagle_jar": beagle_jar.name,
        "chrom": chrom,
        "n_ref_samples": len(ref_samples),
        "n_val_samples": n_val,
        "n_loci": n_kept,
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "arm_a_imputation": {
            "r2_overall": round(r2_overall, 6),
            "concordance": round(concordance, 6),
            "n_masked_calls": int(eval_mask.sum()),
        },
        "arm_b_phasing": {
            "switch_error_rate": round(float(np.mean(sers)), 6),
            "flip_error_rate": round(float(np.mean(fers)), 6),
        },
    }


def run_admixture_baseline(
    *,
    admixture_bin: str,
    train_dir: Path,
    val_dir: Path,
    max_ref_samples: int,
    max_val_samples: int,
    n_loci: int,
    seed: int,
    threads: int = 4,
    wsl_distro: str | None = None,
) -> dict[str, object]:
    """Run real ADMIXTURE 1.4.0 (--supervised) for Arm C Global Ancestry."""
    t0 = time.perf_counter()
    val_batch = load_eval_multi_window_batches(
        [val_dir],
        max_individuals=max_val_samples,
        max_windows_per_chrom=1,
        max_loci=n_loci,
        seed=seed,
    )[0]
    n_val, actual_loci = val_batch.target_dosage.shape
    chrom = int(val_batch.chromosomes[0, 0])
    positions_bp = val_batch.positions_bp[0]
    ref_alleles = val_batch.ref_alleles[0]
    alt_alleles = val_batch.alt_alleles[0]

    ref_samples = _collect_unique_samples(
        train_dir, max_samples=max_ref_samples, window_size=actual_loci, seed=seed
    )
    keep_arr = _deduplicate_loci(positions_bp, ref_alleles, alt_alleles)
    n_kept = len(keep_arr)

    n_ref = len(ref_samples)
    ref_dosage = np.stack(
        [s.hap0.astype(np.int64)[keep_arr] + s.hap1.astype(np.int64)[keep_arr] for s in ref_samples]
    )
    ref_missing = np.zeros_like(ref_dosage, dtype=np.bool_)
    ref_pop_indices = [int(np.argmax(s.global_ancestry)) for s in ref_samples]
    n_pops_total = int(val_batch.global_ancestry.shape[1])

    val_dosage = val_batch.target_dosage[:, keep_arr].astype(np.int64)
    val_input_states = val_batch.view_a.input_states[:, keep_arr]
    val_missing = (val_input_states == STATE_MASK) | (val_input_states == STATE_UNPROBED)

    all_dosage = np.concatenate([ref_dosage, val_dosage], axis=0)
    all_missing = np.concatenate([ref_missing, val_missing], axis=0)
    # ADMIXTURE 1.3.0 requires polymorphic loci (non-zero MAF) and fails on all-missing/monomorphic SNPs.
    poly_mask = np.zeros(n_kept, dtype=np.bool_)
    for j in range(n_kept):
        obs = all_dosage[~all_missing[:, j], j]
        if obs.size > 0 and int(obs.min()) != int(obs.max()):
            poly_mask[j] = True
    poly_idx = np.flatnonzero(poly_mask)
    all_dosage = all_dosage[:, poly_idx]
    all_missing = all_missing[:, poly_idx]
    kept_poly = keep_arr[poly_idx]
    n_kept = len(kept_poly)

    fids = [f"REF_{i}" for i in range(n_ref)] + [f"VAL_{i}" for i in range(n_val)]
    iids = list(fids)
    pop_labels = [f"POP_{p}" for p in ref_pop_indices] + ["-"] * n_val
    present_pops = sorted(set(ref_pop_indices))
    k_pops = len(present_pops)

    with tempfile.TemporaryDirectory(
        prefix="genoformer_admixture_", ignore_cleanup_errors=True
    ) as tmpdir:
        tmp = Path(tmpdir)
        prefix = tmp / "cohort"
        bed_path = _write_plink_fileset(
            prefix,
            chrom=chrom,
            positions_bp=positions_bp[kept_poly],
            ref_alleles=ref_alleles[kept_poly],
            alt_alleles=alt_alleles[kept_poly],
            fids=fids,
            iids=iids,
            dosage_matrix=all_dosage,
            missing_mask=all_missing,
            pop_labels=pop_labels,
        )
        cmd = _build_cmd(
            admixture_bin,
            [
                "--supervised",
                "-s",
                str(seed),
                f"-j{threads}",
                _to_exec_path(bed_path, wsl_distro),
                str(k_pops),
            ],
            wsl_distro,
        )
        # Argv array invokes validated ADMIXTURE binary without a shell.
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)  # noqa: S603
        if proc.returncode != 0:
            raise RuntimeError(
                f"ADMIXTURE exited with {proc.returncode}: "
                f"{proc.stderr[-1000:] or proc.stdout[-1000:]}"
            )

        q_path = tmp / f"cohort.{k_pops}.Q"
        q_mat = np.loadtxt(q_path, dtype=np.float64)
        if q_mat.ndim == 1:
            q_mat = q_mat[:, None]

    # Map each ADMIXTURE Q column to its corresponding reference super-population index.
    ref_q = q_mat[:n_ref]
    ref_pop_arr = np.asarray(ref_pop_indices, dtype=np.int64)
    col_to_pop: dict[int, int] = {}
    for pop_idx in present_pops:
        mean_q = ref_q[ref_pop_arr == pop_idx].mean(axis=0)
        best_col = int(np.argmax(mean_q))
        col_to_pop[best_col] = pop_idx

    val_q_raw = q_mat[n_ref:]
    pred_probs = np.zeros((n_val, n_pops_total), dtype=np.float64)
    for col_idx, pop_idx in col_to_pop.items():
        pred_probs[:, pop_idx] = val_q_raw[:, col_idx]
    row_sums = np.clip(pred_probs.sum(axis=1, keepdims=True), 1e-12, None)
    pred_probs = pred_probs / row_sums

    true_probs = val_batch.global_ancestry.astype(np.float64)
    acc = compute_classification_accuracy(
        np.argmax(true_probs, axis=-1), np.argmax(pred_probs, axis=-1)
    )
    dirichlet_l1 = compute_dirichlet_l1_error(true_probs, pred_probs)
    cross_ent = compute_cross_entropy(true_probs, pred_probs)

    return {
        "tool": "ADMIXTURE 1.4.0 (--supervised)",
        "chrom": chrom,
        "n_ref_samples": n_ref,
        "n_val_samples": n_val,
        "n_loci": n_kept,
        "k_populations": k_pops,
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "arm_c_global_ancestry": {
            "super_pop_accuracy": round(acc, 6),
            "dirichlet_l1_error": round(dirichlet_l1, 6),
            "cross_entropy": round(cross_ent, 6),
        },
    }


def run_king_baseline(
    *,
    king_bin: str,
    val_dir: Path,
    max_val_samples: int,
    n_loci: int,
    seed: int,
    threads: int = 4,
    wsl_distro: str | None = None,
) -> dict[str, object]:
    """Run real KING 2.3.2 (--kinship) across paired cross-chip views for Arm E."""
    t0 = time.perf_counter()
    val_samples = _collect_unique_samples(
        val_dir, max_samples=max_val_samples, window_size=n_loci, seed=seed
    )
    collator = ChipMaskCollator(
        mlm_mask_ratio_range=(0.50, 0.50),
        contrastive_pairing=True,
        seed=seed,
    )
    val_batch = collator(val_samples)
    if val_batch.view_b is None:
        raise ValueError("KING cross-chip evaluation requires paired view_a and view_b")

    n_val, _ = val_batch.target_dosage.shape
    chrom = int(val_batch.chromosomes[0, 0])
    positions_bp = val_batch.positions_bp[0]
    ref_alleles = val_batch.ref_alleles[0]
    alt_alleles = val_batch.alt_alleles[0]
    keep_arr = _deduplicate_loci(positions_bp, ref_alleles, alt_alleles)
    n_kept = len(keep_arr)

    true_dosage = val_batch.target_dosage[:, keep_arr].astype(np.int64)
    miss_a = (val_batch.view_a.input_states[:, keep_arr] == STATE_MASK) | (
        val_batch.view_a.input_states[:, keep_arr] == STATE_UNPROBED
    )
    miss_b = (val_batch.view_b.input_states[:, keep_arr] == STATE_MASK) | (
        val_batch.view_b.input_states[:, keep_arr] == STATE_UNPROBED
    )
    all_dosage = np.concatenate([true_dosage, true_dosage], axis=0)
    all_missing = np.concatenate([miss_a, miss_b], axis=0)
    ids_a = [f"A_{i}" for i in range(n_val)]
    ids_b = [f"B_{i}" for i in range(n_val)]
    fids = ids_a + ids_b
    iids = list(fids)

    with tempfile.TemporaryDirectory(
        prefix="genoformer_king_", ignore_cleanup_errors=True
    ) as tmpdir:
        tmp = Path(tmpdir)
        prefix = tmp / "crosschip"
        out_prefix = tmp / "king_out"
        bed_path = _write_plink_fileset(
            prefix,
            chrom=chrom,
            positions_bp=positions_bp[keep_arr],
            ref_alleles=ref_alleles[keep_arr],
            alt_alleles=alt_alleles[keep_arr],
            fids=fids,
            iids=iids,
            dosage_matrix=all_dosage,
            missing_mask=all_missing,
        )
        cmd = _build_cmd(
            king_bin,
            [
                "-b",
                _to_exec_path(bed_path, wsl_distro),
                "--kinship",
                "--prefix",
                _to_exec_path(out_prefix, wsl_distro),
                "--cpus",
                str(threads),
            ],
            wsl_distro,
        )
        # Argv array invokes validated KING binary without a shell.
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)  # noqa: S603
        if proc.returncode != 0:
            raise RuntimeError(
                f"KING exited with {proc.returncode}: {proc.stderr[-1000:] or proc.stdout[-1000:]}"
            )

        kin0_path = Path(f"{out_prefix}.kin0")
        kin_mat = np.full((n_val, n_val), -1.0, dtype=np.float64)
        overlap_snps: list[int] = []
        with kin0_path.open("r", encoding="utf-8") as fh:
            header = fh.readline().strip().split()
            id1_col = header.index("ID1")
            id2_col = header.index("ID2")
            nsnp_col = header.index("N_SNP")
            kin_col = header.index("Kinship")
            for line in fh:
                parts = line.strip().split()
                if not parts:
                    continue
                id1, id2 = parts[id1_col], parts[id2_col]
                kin_val = float(parts[kin_col])
                if id1.startswith("A_") and id2.startswith("B_"):
                    i, j = int(id1[2:]), int(id2[2:])
                    kin_mat[i, j] = kin_val
                    if i == j:
                        overlap_snps.append(int(parts[nsnp_col]))
                elif id1.startswith("B_") and id2.startswith("A_"):
                    i, j = int(id2[2:]), int(id1[2:])
                    kin_mat[i, j] = kin_val
                    if i == j:
                        overlap_snps.append(int(parts[nsnp_col]))

    diag = np.diag(kin_mat)
    off_mask = ~np.eye(n_val, dtype=np.bool_)
    off_diag = kin_mat[off_mask]
    top1 = float(np.mean(np.argmax(kin_mat, axis=1) == np.arange(n_val)))
    top5_idx = np.argsort(-kin_mat, axis=1)[:, : min(5, n_val)]
    top5 = float(np.mean([i in top5_idx[i] for i in range(n_val)]))

    tp = int(np.sum(diag >= _KING_DUPLICATE_THRESHOLD))
    fp = int(np.sum(off_diag >= _KING_DUPLICATE_THRESHOLD))
    fn = n_val - tp
    dup_f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    return {
        "tool": "KING 2.3.2 (--kinship)",
        "chrom": chrom,
        "n_val_samples": n_val,
        "n_loci": n_kept,
        "mean_overlap_snps": round(float(np.mean(overlap_snps)) if overlap_snps else 0.0, 1),
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "arm_e_cross_chip": {
            "mean_self_kinship": round(float(np.mean(diag)), 6),
            "mean_off_diag_kinship": round(float(np.mean(off_diag)), 6),
            "cross_chip_top1_acc": round(top1, 6),
            "cross_chip_top5_acc": round(top5, 6),
            "duplicate_f1": round(dup_f1, 6),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real external baselines on Zarr v3 cohorts.")
    parser.add_argument("--beagle-jar", type=Path, default=None)
    parser.add_argument("--admixture-bin", type=str, default=None)
    parser.add_argument("--king-bin", type=str, default=None)
    parser.add_argument("--wsl-distro", type=str, default=None)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--max-ref-samples", type=int, default=500)
    parser.add_argument("--max-val-samples", type=int, default=64)
    parser.add_argument("--n-loci", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results: dict[str, object] = {}
    if args.beagle_jar is not None:
        results["beagle"] = run_beagle_baseline(
            beagle_jar=args.beagle_jar,
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            max_ref_samples=args.max_ref_samples,
            max_val_samples=args.max_val_samples,
            n_loci=args.n_loci,
            seed=args.seed,
            threads=args.threads,
        )
    if args.admixture_bin is not None:
        results["admixture"] = run_admixture_baseline(
            admixture_bin=args.admixture_bin,
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            max_ref_samples=args.max_ref_samples,
            max_val_samples=args.max_val_samples,
            n_loci=args.n_loci,
            seed=args.seed,
            threads=args.threads,
            wsl_distro=args.wsl_distro,
        )
    if args.king_bin is not None:
        results["king"] = run_king_baseline(
            king_bin=args.king_bin,
            val_dir=args.val_dir,
            max_val_samples=args.max_val_samples,
            n_loci=args.n_loci,
            seed=args.seed,
            threads=args.threads,
            wsl_distro=args.wsl_distro,
        )
    if not results:
        raise SystemExit("Specify at least one of --beagle-jar, --admixture-bin, or --king-bin.")

    payload = json.dumps(results, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
