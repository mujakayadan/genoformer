"""Stream 1000 Genomes Project chr22 phased VCF + panel into Zarr v3 (`genoformer_zarr_schema = "1.0"`)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import zarr

SUPPORTED_ZARR_SCHEMA: Final[str] = "1.0"
SUPER_POPS: Final[tuple[str, ...]] = ("AFR", "EUR", "EAS", "SAS", "AMR")
SUPER_POP_TO_IDX: Final[dict[str, int]] = {pop: idx for idx, pop in enumerate(SUPER_POPS)}
VALID_BASES: Final[frozenset[str]] = frozenset({"A", "C", "G", "T"})
PHASED_GT_MAP: Final[dict[str, tuple[int, int]]] = {
    "0|0": (0, 0),
    "0|1": (0, 1),
    "1|0": (1, 0),
    "1|1": (1, 1),
}

DEFAULT_PANEL_URLS: Final[tuple[str, ...]] = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel",
    "https://ftp-trace.ncbi.nih.gov/1000genomes/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel",
)
DEFAULT_CHR22_VCF_URLS: Final[tuple[str, ...]] = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz",
    "https://ftp-trace.ncbi.nih.gov/1000genomes/ftp/release/20130502/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5a.20130502.genotypes.vcf.gz",
)


def _validate_https_url(url: str) -> str:
    """Validate that a remote URL uses HTTPS before opening."""
    if not url.startswith("https://"):
        raise ValueError(f"Only https:// URLs are permitted, got {url!r}")
    return url


def _open_https_stream(url: str, *, timeout_s: float = 60.0) -> io.BufferedIOBase:
    """Open an HTTPS response stream with a descriptive User-Agent."""
    checked = _validate_https_url(url)
    req = urllib.request.Request(checked, headers={"User-Agent": "genoformer-prepare-1000g/1.0"})  # noqa: S310
    return urllib.request.urlopen(req, timeout=timeout_s)  # noqa: S310 - scheme validated as https://


def parse_sample_panel(lines: Iterable[str]) -> dict[str, str]:
    """Parse 1000 Genomes sample panel lines into `{sample_id: super_pop}`."""
    sample_to_pop: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "sample":
            continue
        if len(parts) < 3:
            continue
        sample_id, _pop, super_pop = parts[0], parts[1], parts[2]
        if super_pop in SUPER_POP_TO_IDX:
            sample_to_pop[sample_id] = super_pop
    if not sample_to_pop:
        raise ValueError("No valid samples with recognized super-population found in panel")
    return sample_to_pop


def _build_cohort_manifest(cohort_dir: Path, shard_name: str) -> dict[str, object]:
    """Compute SHA-256 and byte sizes for all files inside a Zarr v3 shard."""
    shard_dir = cohort_dir / shard_name
    files_map: dict[str, dict[str, object]] = {}
    for file_path in sorted(p for p in shard_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(shard_dir).as_posix()
        digest = hashlib.sha256()
        size_bytes = 0
        with file_path.open("rb") as handle:
            while chunk := handle.read(65536):
                digest.update(chunk)
                size_bytes += len(chunk)
        files_map[rel] = {
            "sha256": digest.hexdigest(),
            "size_bytes": size_bytes,
        }
    return {
        "genoformer_zarr_schema": SUPPORTED_ZARR_SCHEMA,
        "hash_algorithm": "sha256",
        "shards": {
            shard_name: {
                "files": files_map,
            }
        },
    }


def _parse_variant_line(
    line: str,
    *,
    chrom_label: str,
    sample_col_indices: list[int],
    min_maf: float,
) -> tuple[int, str, str, float, np.ndarray] | None:
    """Parse one VCF body line; return `(pos_bp, ref, alt, maf, hap_row)` or None."""
    if not line or line.startswith("#"):
        return None
    fields = line.rstrip("\r\n").split("\t")
    if len(fields) < 10:
        return None

    raw_chrom = fields[0].upper().removeprefix("CHR")
    if raw_chrom != chrom_label:
        return None

    flt = fields[6]
    if flt not in ("PASS", "."):
        return None

    ref = fields[3].upper()
    alt = fields[4].upper()
    if ref not in VALID_BASES or alt not in VALID_BASES or ref == alt:
        return None

    pos_bp = int(fields[1])
    n_samples = len(sample_col_indices)
    haps = np.empty((n_samples, 2), dtype=np.uint8)
    alt_count = 0

    for out_idx, col_idx in enumerate(sample_col_indices):
        raw_gt = fields[col_idx].split(":", 1)[0]
        pair = PHASED_GT_MAP.get(raw_gt)
        if pair is None:
            return None
        h0, h1 = pair
        haps[out_idx, 0] = h0
        haps[out_idx, 1] = h1
        alt_count += h0 + h1

    af = alt_count / (2.0 * n_samples)
    maf = min(af, 1.0 - af)
    if maf < min_maf:
        return None

    return pos_bp, ref, alt, maf, haps


def convert_vcf_stream_to_zarr(
    vcf_lines: Iterable[str],
    sample_to_super_pop: Mapping[str, str],
    output_dir: Path,
    *,
    target_loci: int = 1024,
    min_maf: float = 0.05,
    chrom_id: int = 22,
    shard_id: str = "shard_0000",
) -> dict[str, object]:
    """Stream phased VCF lines into a Zarr v3 cohort shard + SHA-256 manifest.json."""
    if target_loci < 1:
        raise ValueError("target_loci must be >= 1")
    if not (0.0 <= min_maf <= 0.5):
        raise ValueError("min_maf must be in [0.0, 0.5]")

    chrom_label = str(chrom_id)
    sample_col_indices: list[int] = []
    sample_pop_indices: list[int] = []
    header_found = False

    positions_bp: list[int] = []
    ref_codes: list[int] = []
    alt_codes: list[int] = []
    mafs: list[float] = []
    hap_rows: list[np.ndarray] = []

    for line in vcf_lines:
        if line.startswith("##"):
            continue
        if line.startswith("#CHROM"):
            header_cols = line.rstrip("\r\n").split("\t")
            if len(header_cols) < 10:
                raise ValueError("VCF #CHROM header has no sample columns")
            for col_idx, sample_id in enumerate(header_cols[9:], start=9):
                super_pop = sample_to_super_pop.get(sample_id)
                if super_pop is not None:
                    sample_col_indices.append(col_idx)
                    sample_pop_indices.append(SUPER_POP_TO_IDX[super_pop])
            if not sample_col_indices:
                raise ValueError("No VCF samples matched the provided sample panel")
            header_found = True
            continue

        if not header_found:
            raise ValueError("Encountered VCF variant record before #CHROM header")

        parsed = _parse_variant_line(
            line,
            chrom_label=chrom_label,
            sample_col_indices=sample_col_indices,
            min_maf=min_maf,
        )
        if parsed is None:
            continue

        pos_bp, ref, alt, maf, haps = parsed
        positions_bp.append(pos_bp)
        ref_codes.append(ord(ref))
        alt_codes.append(ord(alt))
        mafs.append(maf)
        hap_rows.append(haps)

        if len(hap_rows) >= target_loci:
            break

    if not header_found:
        raise ValueError("VCF stream did not contain a #CHROM header")
    if not hap_rows:
        raise ValueError(
            f"No biallelic phased SNPs with MAF >= {min_maf} found on chr{chrom_label}"
        )

    n_samples = len(sample_col_indices)
    n_loci = len(hap_rows)
    n_pops = len(SUPER_POPS)

    # Stack (L, N, 2) -> (N, L, 2)
    haplotypes = np.transpose(np.stack(hap_rows, axis=0), (1, 0, 2)).astype(np.uint8, copy=False)
    pop_idx_arr = np.asarray(sample_pop_indices, dtype=np.uint8)
    lai_tracts = np.broadcast_to(pop_idx_arr[:, None, None], (n_samples, n_loci, 2)).copy()
    global_ancestry = np.zeros((n_samples, n_pops), dtype=np.float32)
    global_ancestry[np.arange(n_samples), pop_idx_arr] = 1.0

    pos_bp_arr = np.asarray(positions_bp, dtype=np.int64)
    # Approximate monotonic genetic map (chr22 ~1.4 cM/Mb)
    pos_cm_arr = ((pos_bp_arr - pos_bp_arr[0]).astype(np.float64) * 1.4e-6).astype(np.float32)
    chrom_arr = np.full(n_loci, chrom_id, dtype=np.uint8)
    ref_arr = np.asarray(ref_codes, dtype=np.uint8)
    alt_arr = np.asarray(alt_codes, dtype=np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = output_dir / f"{shard_id}.zarr"
    group = zarr.open_group(str(shard_dir), mode="w", zarr_format=3)
    group.attrs["genoformer_zarr_schema"] = SUPPORTED_ZARR_SCHEMA
    group.attrs["shard_id"] = shard_id
    group.attrs["assembly"] = "GRCh37"
    group.attrs["source"] = "1000_genomes_phase3"
    group.attrs["chromosome"] = chrom_label
    group.attrs["populations"] = list(SUPER_POPS)
    group.attrs["n_samples"] = n_samples
    group.attrs["n_loci"] = n_loci
    group.attrs["min_maf"] = float(min(mafs))
    group.attrs["created_utc"] = datetime.now(tz=UTC).isoformat()

    sample_chunk = min(n_samples, 256)
    locus_chunk = min(n_loci, 256)
    group.create_array("haplotypes", data=haplotypes, chunks=(sample_chunk, locus_chunk, 2))
    group.create_array("lai_tracts", data=lai_tracts, chunks=(sample_chunk, locus_chunk, 2))
    group.create_array("global_ancestry", data=global_ancestry, chunks=(sample_chunk, n_pops))
    group.create_array("chromosomes", data=chrom_arr, chunks=(locus_chunk,))
    group.create_array("positions_bp", data=pos_bp_arr, chunks=(locus_chunk,))
    group.create_array("positions_cm", data=pos_cm_arr, chunks=(locus_chunk,))
    group.create_array("ref_alleles", data=ref_arr, chunks=(locus_chunk,))
    group.create_array("alt_alleles", data=alt_arr, chunks=(locus_chunk,))

    manifest = _build_cohort_manifest(output_dir, f"{shard_id}.zarr")
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    pop_counts = Counter(SUPER_POPS[idx] for idx in sample_pop_indices)
    return {
        "output_dir": str(output_dir),
        "shard_dir": str(shard_dir),
        "manifest_path": str(manifest_path),
        "n_samples": n_samples,
        "n_loci": n_loci,
        "n_pops": n_pops,
        "populations": list(SUPER_POPS),
        "super_pop_counts": dict(sorted(pop_counts.items())),
        "min_maf": float(min(mafs)),
        "mean_maf": float(np.mean(mafs)),
        "max_maf": float(max(mafs)),
        "pos_bp_min": int(pos_bp_arr[0]),
        "pos_bp_max": int(pos_bp_arr[-1]),
    }


def prepare_from_local_files(
    vcf_path: Path,
    panel_path: Path,
    output_dir: Path,
    *,
    target_loci: int = 1024,
    min_maf: float = 0.05,
    chrom_id: int = 22,
    shard_id: str = "shard_0000",
) -> dict[str, object]:
    """Convert a local `.vcf` or `.vcf.gz` file and sample panel into a Zarr v3 cohort."""
    with panel_path.open("r", encoding="utf-8") as panel_handle:
        sample_to_pop = parse_sample_panel(panel_handle)

    if vcf_path.suffix == ".gz":
        with gzip.open(vcf_path, "rt", encoding="utf-8") as vcf_handle:
            return convert_vcf_stream_to_zarr(
                vcf_handle,
                sample_to_pop,
                output_dir,
                target_loci=target_loci,
                min_maf=min_maf,
                chrom_id=chrom_id,
                shard_id=shard_id,
            )
    with vcf_path.open("r", encoding="utf-8") as vcf_handle:
        return convert_vcf_stream_to_zarr(
            vcf_handle,
            sample_to_pop,
            output_dir,
            target_loci=target_loci,
            min_maf=min_maf,
            chrom_id=chrom_id,
            shard_id=shard_id,
        )


def _fetch_panel_from_mirrors(urls: tuple[str, ...]) -> dict[str, str]:
    """Download and parse the 1000G sample panel from the first reachable HTTPS mirror."""
    last_error: Exception | None = None
    for url in urls:
        try:
            with _open_https_stream(url, timeout_s=30.0) as resp:
                text = resp.read().decode("utf-8")
            return parse_sample_panel(text.splitlines())
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_error = exc
    raise RuntimeError(f"Failed to fetch 1000G sample panel from mirrors: {last_error}")


def download_and_prepare(
    output_dir: Path,
    *,
    target_loci: int = 1024,
    min_maf: float = 0.05,
    panel_urls: tuple[str, ...] = DEFAULT_PANEL_URLS,
    vcf_urls: tuple[str, ...] = DEFAULT_CHR22_VCF_URLS,
) -> dict[str, object]:
    """Stream 1000G chr22 VCF + panel over HTTPS and write a verified Zarr v3 cohort."""
    sample_to_pop = _fetch_panel_from_mirrors(panel_urls)
    last_error: Exception | None = None
    for url in vcf_urls:
        try:
            with (
                _open_https_stream(url, timeout_s=60.0) as resp,
                gzip.GzipFile(fileobj=resp, mode="rb") as gz_stream,
                io.TextIOWrapper(gz_stream, encoding="utf-8") as text_stream,
            ):
                return convert_vcf_stream_to_zarr(
                    text_stream,
                    sample_to_pop,
                    output_dir,
                    target_loci=target_loci,
                    min_maf=min_maf,
                    chrom_id=22,
                    shard_id="shard_0000",
                )
        except (urllib.error.URLError, TimeoutError, EOFError, OSError, ValueError) as exc:
            last_error = exc
    raise RuntimeError(f"Failed to stream 1000G chr22 VCF from mirrors: {last_error}")


def main() -> None:
    """CLI entry point for preparing the 1000G chr22 Zarr v3 cohort."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/real_1000g_chr22"),
        help="Output cohort directory (default: data/real_1000g_chr22)",
    )
    parser.add_argument(
        "--target-loci",
        type=int,
        default=1024,
        help="Number of common biallelic SNPs to collect (default: 1024)",
    )
    parser.add_argument(
        "--min-maf",
        type=float,
        default=0.05,
        help="Minimum minor allele frequency threshold (default: 0.05)",
    )
    args = parser.parse_args()

    summary = download_and_prepare(
        args.output_dir,
        target_loci=args.target_loci,
        min_maf=args.min_maf,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
