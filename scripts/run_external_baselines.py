"""Run real external genomic baselines (Beagle 5.5) on a Genoformer Zarr v3 split."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from genoformer.bench.common import load_eval_multi_window_batches
from genoformer.bench.imputation_phasing import (
    compute_genotype_concordance,
    compute_r2,
    compute_switch_and_flip_errors,
)
from genoformer.data.loader import ZarrCohortDataset
from genoformer.data.tokens import STATE_MASK, STATE_UNPROBED

_ALLELE_STR = ("A", "C", "G", "T", "N")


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

    # Collect phased reference samples (window 0) from train_dir.
    ref_ds = ZarrCohortDataset(
        train_dir,
        verify_manifest=True,
        window_size=actual_loci,
        window_stride=actual_loci,
        shuffle_shards=False,
        seed=seed,
    )
    ref_samples = []
    seen_ref: set[str] = set()
    for sample in ref_ds.iter_worker(worker_id=0, num_workers=1):
        base_id = sample.sample_id.rsplit(":w", 1)[0]
        if base_id in seen_ref:
            continue
        seen_ref.add(base_id)
        ref_samples.append(sample)
        if len(ref_samples) >= max_ref_samples:
            break

    # Deduplicate (pos, ref, alt) markers because Beagle rejects duplicate VCF records.
    seen_markers: set[tuple[int, str, str]] = set()
    keep_loci: list[int] = []
    for loc in range(actual_loci):
        pos = int(positions_bp[loc])
        ref_a = _ALLELE_STR[min(int(ref_alleles[loc]), 4)]
        alt_a = _ALLELE_STR[min(int(alt_alleles[loc]), 4)]
        if ref_a == alt_a:
            alt_a = "G" if ref_a != "G" else "A"
        key = (pos, ref_a, alt_a)
        if key not in seen_markers:
            seen_markers.add(key)
            keep_loci.append(loc)
    keep_arr = np.asarray(keep_loci, dtype=np.int64)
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

    # Reconstruct ground-truth haplotypes directly from Zarr val dataset for exact SER/FER.
    val_ds = ZarrCohortDataset(
        val_dir,
        verify_manifest=True,
        window_size=actual_loci,
        window_stride=actual_loci,
        shuffle_shards=False,
        seed=seed,
    )
    val_haps0, val_haps1 = [], []
    seen_val: set[str] = set()
    for sample in val_ds.iter_worker(worker_id=0, num_workers=1):
        base_id = sample.sample_id.rsplit(":w", 1)[0]
        if base_id in seen_val:
            continue
        seen_val.add(base_id)
        val_haps0.append(sample.hap0.astype(np.int64)[keep_arr])
        val_haps1.append(sample.hap1.astype(np.int64)[keep_arr])
        if len(val_haps0) >= n_val:
            break
    sers, fers = [], []
    for i in range(n_val):
        ser, fer = compute_switch_and_flip_errors(
            val_haps0[i], val_haps1[i], pred_h0[i], pred_h1[i]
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real external baselines on Zarr v3 cohorts.")
    parser.add_argument("--beagle-jar", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--max-ref-samples", type=int, default=500)
    parser.add_argument("--max-val-samples", type=int, default=64)
    parser.add_argument("--n-loci", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    result = run_beagle_baseline(
        beagle_jar=args.beagle_jar,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        max_ref_samples=args.max_ref_samples,
        max_val_samples=args.max_val_samples,
        n_loci=args.n_loci,
        seed=args.seed,
        threads=args.threads,
    )
    payload = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
