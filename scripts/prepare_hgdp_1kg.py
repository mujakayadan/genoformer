"""Stream gnomAD v3.1.2 HGDP+1kG chr22 phased BCF + metadata into Zarr v3 (`genoformer_zarr_schema = "1.0"`)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import struct
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import zarr

from genoformer.data.zarr_v3 import SUPPORTED_ZARR_SCHEMA, verify_cohort_manifest

HGDP_REGIONS: Final[tuple[str, ...]] = ("AFR", "AMR", "CSA", "EAS", "EUR", "MID", "OCE")
HGDP_REGION_TO_IDX: Final[dict[str, int]] = {reg: idx for idx, reg in enumerate(HGDP_REGIONS)}
VALID_BASES: Final[frozenset[str]] = frozenset({"A", "C", "G", "T"})

DEFAULT_SAMPLE_META_URL: Final[str] = (
    "https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/vcf/genomes/"
    "gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz"
)
DEFAULT_CHR22_BCF_URL: Final[str] = (
    "https://storage.googleapis.com/gcp-public-data--gnomad/resources/hgdp_1kg/"
    "phased_haplotypes_v2/hgdp1kgp_chr22.filtered.SNV_INDEL.phased.shapeit5.bcf"
)


def hgdp_bcf_url(chrom_id: int) -> str:
    """Return the gnomAD v3.1.2 HGDP+1kG phased BCF URL for autosome 1..22."""
    if not (1 <= chrom_id <= 22):
        raise ValueError(f"chrom_id must be in 1..22, got {chrom_id}")
    return (
        "https://storage.googleapis.com/gcp-public-data--gnomad/resources/hgdp_1kg/"
        f"phased_haplotypes_v2/hgdp1kgp_chr{chrom_id}.filtered.SNV_INDEL.phased.shapeit5.bcf"
    )


_BCF_TYPE_SIZES: Final[dict[int, int]] = {
    1: 1,  # int8
    2: 2,  # int16
    3: 4,  # int32
    5: 4,  # float32
    7: 1,  # char
}
_IDX_RE = re.compile(r"IDX=(\d+)")
_ID_RE = re.compile(r"ID=([^,>]+)")


def _validate_https_url(url: str) -> str:
    """Validate that a remote URL uses HTTPS before opening."""
    if not url.startswith("https://"):
        raise ValueError(f"Only https:// URLs are permitted, got {url!r}")
    return url


def _open_https_stream(url: str, *, timeout_s: float = 60.0) -> io.BufferedIOBase:
    """Open an HTTPS response stream with a descriptive User-Agent."""
    checked = _validate_https_url(url)
    req = urllib.request.Request(checked, headers={"User-Agent": "genoformer-prepare-hgdp-1kg/1.0"})  # noqa: S310
    return urllib.request.urlopen(req, timeout=timeout_s)  # noqa: S310 - scheme validated as https://


def parse_hgdp_sample_meta(
    lines: Iterable[str],
    *,
    require_high_quality: bool = True,
) -> dict[str, str]:
    """Parse gnomAD v3.1.2 HGDP+1kG sample metadata TSV lines into `sample_id -> genetic_region`."""
    idx_s: int | None = None
    idx_meta: int | None = None
    idx_hq: int | None = None
    sample_to_region: dict[str, str] = {}

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        parts = line.split("\t")
        if idx_s is None or idx_meta is None:
            if "s" not in parts or "hgdp_tgp_meta" not in parts:
                raise ValueError(
                    "Metadata TSV header missing required 's' or 'hgdp_tgp_meta' column"
                )
            idx_s = parts.index("s")
            idx_meta = parts.index("hgdp_tgp_meta")
            idx_hq = parts.index("high_quality") if "high_quality" in parts else None
            continue

        if len(parts) <= max(idx_s, idx_meta):
            continue
        if (
            require_high_quality
            and idx_hq is not None
            and len(parts) > idx_hq
            and parts[idx_hq].strip().lower() != "true"
        ):
            continue

        sample_id = parts[idx_s].strip()
        if not sample_id:
            continue
        try:
            meta_obj = json.loads(parts[idx_meta])
        except json.JSONDecodeError:
            continue
        if not isinstance(meta_obj, dict):
            continue
        region = meta_obj.get("genetic_region")
        if isinstance(region, str) and region in HGDP_REGION_TO_IDX:
            sample_to_region[sample_id] = region

    if not sample_to_region:
        raise ValueError(
            "No valid HGDP+1kG samples with recognized genetic_region found in metadata"
        )
    return sample_to_region


def _read_exact(stream: io.BufferedIOBase | gzip.GzipFile, n: int) -> bytes:
    """Read exactly `n` bytes from a binary stream, raising EOFError on partial reads."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            if not chunks:
                return b""
            raise EOFError(f"Unexpected EOF while reading {n} bytes from BCF stream")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_bcf_typed_header(buf: bytes | memoryview, pos: int) -> tuple[int, int, int]:
    """Decode a BCF typed descriptor `(type_id, count, next_pos)`."""
    tag = buf[pos]
    pos += 1
    typ = tag & 0x0F
    cnt = tag >> 4
    if cnt == 15:
        cnt_tag = buf[pos]
        pos += 1
        cnt_typ = cnt_tag & 0x0F
        if cnt_typ == 1:
            cnt = struct.unpack_from("<b", buf, pos)[0]
            pos += 1
        elif cnt_typ == 2:
            cnt = struct.unpack_from("<h", buf, pos)[0]
            pos += 2
        elif cnt_typ == 3:
            cnt = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
        else:
            raise ValueError(f"Unsupported BCF count integer type {cnt_typ}")
    return typ, cnt, pos


def _read_bcf_int_scalar(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    """Read a typed scalar integer from a BCF buffer."""
    typ, cnt, pos = _read_bcf_typed_header(buf, pos)
    if cnt != 1:
        raise ValueError(f"Expected scalar BCF integer (cnt=1), got cnt={cnt}")
    if typ == 1:
        return struct.unpack_from("<b", buf, pos)[0], pos + 1
    if typ == 2:
        return struct.unpack_from("<h", buf, pos)[0], pos + 2
    if typ == 3:
        return struct.unpack_from("<i", buf, pos)[0], pos + 4
    raise ValueError(f"Expected integer BCF type, got {typ}")


def _parse_bcf_header(
    header_text: str,
    *,
    chrom_label: str,
) -> tuple[int, int | None, int, list[str]]:
    """Extract `(target_chrom_idx, pass_filter_idx, gt_format_idx, sample_ids)` from BCF header."""
    contigs: dict[str, int] = {}
    filters: dict[str, int] = {"PASS": 0}
    formats: dict[str, int] = {}
    next_contig = 0
    next_filter = 1
    next_format = 0
    sample_ids: list[str] = []

    for raw_line in header_text.rstrip("\x00").splitlines():
        if raw_line.startswith("##contig=<"):
            id_m = _ID_RE.search(raw_line)
            if id_m:
                idx_m = _IDX_RE.search(raw_line)
                idx = int(idx_m.group(1)) if idx_m else next_contig
                contigs[id_m.group(1)] = idx
                next_contig = max(next_contig, idx + 1)
        elif raw_line.startswith("##FILTER=<"):
            id_m = _ID_RE.search(raw_line)
            if id_m:
                idx_m = _IDX_RE.search(raw_line)
                idx = (
                    int(idx_m.group(1))
                    if idx_m
                    else (0 if id_m.group(1) == "PASS" else next_filter)
                )
                filters[id_m.group(1)] = idx
                next_filter = max(next_filter, idx + 1)
        elif raw_line.startswith("##FORMAT=<"):
            id_m = _ID_RE.search(raw_line)
            if id_m:
                idx_m = _IDX_RE.search(raw_line)
                idx = int(idx_m.group(1)) if idx_m else next_format
                formats[id_m.group(1)] = idx
                next_format = max(next_format, idx + 1)
        elif raw_line.startswith("#CHROM"):
            cols = raw_line.split("\t")
            if len(cols) < 10:
                raise ValueError("BCF #CHROM header has no sample columns")
            sample_ids = cols[9:]

    if not sample_ids:
        raise ValueError("BCF header did not contain a #CHROM sample line")

    target_chrom_idx: int | None = None
    for candidate in (f"chr{chrom_label}", chrom_label, f"CHR{chrom_label}"):
        if candidate in contigs:
            target_chrom_idx = contigs[candidate]
            break
    if target_chrom_idx is None:
        raise ValueError(f"Contig chr{chrom_label} / {chrom_label} not found in BCF header")

    if "GT" not in formats:
        raise ValueError("FORMAT=GT not found in BCF header")

    return target_chrom_idx, filters.get("PASS"), formats["GT"], sample_ids


def _build_cohort_manifest(cohort_dir: Path, shard_names: str | Iterable[str]) -> dict[str, object]:
    """Compute SHA-256 and byte sizes for all files inside one or more Zarr v3 shards."""
    names = [shard_names] if isinstance(shard_names, str) else list(shard_names)
    shards_map: dict[str, dict[str, object]] = {}
    for shard_name in names:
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
        shards_map[shard_name] = {"files": files_map}
    return {
        "genoformer_zarr_schema": SUPPORTED_ZARR_SCHEMA,
        "hash_algorithm": "sha256",
        "shards": shards_map,
    }


def _write_zarr_shard(
    cohort_dir: Path,
    shard_id: str,
    *,
    haplotypes: np.ndarray,
    lai_tracts: np.ndarray,
    global_ancestry: np.ndarray,
    chromosomes: np.ndarray,
    positions_bp: np.ndarray,
    positions_cm: np.ndarray,
    ref_alleles: np.ndarray,
    alt_alleles: np.ndarray,
    chrom_label: str,
    populations: list[str],
    min_maf: float,
    assembly: str = "GRCh38",
    source: str = "gnomad_v3.1.2_hgdp_1kg",
) -> Path:
    """Write one Zarr v3 cohort shard conforming to `genoformer_zarr_schema = "1.0"`."""
    n_samples = int(haplotypes.shape[0])
    n_loci = int(haplotypes.shape[1])
    n_pops = int(global_ancestry.shape[1])

    cohort_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = cohort_dir / f"{shard_id}.zarr"
    group = zarr.open_group(str(shard_dir), mode="w", zarr_format=3)
    group.attrs["genoformer_zarr_schema"] = SUPPORTED_ZARR_SCHEMA
    group.attrs["shard_id"] = shard_id
    group.attrs["assembly"] = assembly
    group.attrs["source"] = source
    group.attrs["chromosome"] = chrom_label
    group.attrs["populations"] = populations
    group.attrs["n_samples"] = n_samples
    group.attrs["n_loci"] = n_loci
    group.attrs["min_maf"] = float(min_maf)
    group.attrs["created_utc"] = datetime.now(tz=UTC).isoformat()

    sample_chunk = min(n_samples, 256)
    locus_chunk = min(n_loci, 256)
    group.create_array("haplotypes", data=haplotypes, chunks=(sample_chunk, locus_chunk, 2))
    group.create_array("lai_tracts", data=lai_tracts, chunks=(sample_chunk, locus_chunk, 2))
    group.create_array("global_ancestry", data=global_ancestry, chunks=(sample_chunk, n_pops))
    group.create_array("chromosomes", data=chromosomes, chunks=(locus_chunk,))
    group.create_array("positions_bp", data=positions_bp, chunks=(locus_chunk,))
    group.create_array("positions_cm", data=positions_cm, chunks=(locus_chunk,))
    group.create_array("ref_alleles", data=ref_alleles, chunks=(locus_chunk,))
    group.create_array("alt_alleles", data=alt_alleles, chunks=(locus_chunk,))
    return shard_dir


def _extract_phased_gt_from_indiv(
    indiv: bytes,
    *,
    n_fmt: int,
    n_sample: int,
    gt_idx: int,
    sample_mask: np.ndarray,
) -> np.ndarray | None:
    """Extract phased biallelic `(n_matched, 2)` uint8 haplotypes from BCF `indiv` bytes."""
    off = 0
    mv = memoryview(indiv)
    for _ in range(n_fmt):
        fmt_key, off = _read_bcf_int_scalar(mv, off)
        typ, cnt, off = _read_bcf_typed_header(mv, off)
        elem_size = _BCF_TYPE_SIZES.get(typ)
        if elem_size is None:
            raise ValueError(f"Unsupported BCF FORMAT type {typ}")
        block_bytes = n_sample * cnt * elem_size
        if fmt_key == gt_idx:
            if typ != 1 or cnt != 2:
                return None
            raw = np.frombuffer(indiv, dtype=np.uint8, count=2 * n_sample, offset=off).reshape(
                n_sample, 2
            )
            matched = raw[sample_mask]
            # BCFv2.2 phased bit is bit 0 on the second haplotype allele (1 == '|').
            if not np.all((matched[:, 1] & 1) == 1):
                return None
            alleles = matched >> 1
            if not np.all((alleles == 1) | (alleles == 2)):
                return None
            return (alleles - 1).astype(np.uint8, copy=False)
        off += block_bytes
    return None


def convert_bcf_stream_to_zarr(
    bcf_stream: io.BufferedIOBase | gzip.GzipFile,
    sample_to_region: Mapping[str, str],
    output_dir: Path,
    *,
    target_loci: int = 2048,
    min_maf: float = 0.05,
    min_bp: int = 17_000_000,
    chrom_id: int = 22,
    shard_id: str = "shard_0000",
    assembly: str = "GRCh38",
    source: str = "gnomad_v3.1.2_hgdp_1kg",
) -> dict[str, object]:
    """Stream an uncompressed BCFv2.2 binary stream into a verified Zarr v3 cohort shard."""
    if target_loci < 1:
        raise ValueError("target_loci must be >= 1")
    if not (0.0 <= min_maf <= 0.5):
        raise ValueError("min_maf must be in [0.0, 0.5]")
    if min_bp < 0:
        raise ValueError("min_bp must be >= 0")

    magic = _read_exact(bcf_stream, 5)
    if len(magic) != 5 or magic[:4] != b"BCF\x02":
        raise ValueError(f"Invalid BCF magic header: {magic!r}")
    l_text_bytes = _read_exact(bcf_stream, 4)
    if len(l_text_bytes) != 4:
        raise ValueError("Truncated BCF header length")
    l_text = struct.unpack("<I", l_text_bytes)[0]
    header_bytes = _read_exact(bcf_stream, l_text)
    if len(header_bytes) != l_text:
        raise ValueError("Truncated BCF header text")
    header_text = header_bytes.decode("utf-8", errors="replace")

    chrom_label = str(chrom_id)
    target_chrom_idx, pass_filter_idx, gt_idx, sample_ids = _parse_bcf_header(
        header_text, chrom_label=chrom_label
    )

    sample_mask_list: list[bool] = []
    sample_pop_indices: list[int] = []
    for sample_id in sample_ids:
        region = sample_to_region.get(sample_id)
        if region is not None and region in HGDP_REGION_TO_IDX:
            sample_mask_list.append(True)
            sample_pop_indices.append(HGDP_REGION_TO_IDX[region])
        else:
            sample_mask_list.append(False)

    if not sample_pop_indices:
        raise ValueError("No BCF samples matched the provided HGDP+1kG metadata")

    sample_mask = np.asarray(sample_mask_list, dtype=np.bool_)
    n_matched = len(sample_pop_indices)

    positions_bp: list[int] = []
    ref_codes: list[int] = []
    alt_codes: list[int] = []
    mafs: list[float] = []
    hap_rows: list[np.ndarray] = []

    while True:
        rec_hdr = _read_exact(bcf_stream, 8)
        if not rec_hdr:
            break
        l_shared, l_indiv = struct.unpack("<II", rec_hdr)
        shared = _read_exact(bcf_stream, l_shared)
        indiv = _read_exact(bcf_stream, l_indiv)
        if len(shared) != l_shared or len(indiv) != l_indiv:
            raise EOFError("Truncated BCF variant record")

        chrom, pos_0based, _rlen, _qual, n_info_allele, n_fmt_sample = struct.unpack_from(
            "<iiifII", shared, 0
        )
        n_allele = (n_info_allele >> 16) & 0xFFFF
        n_fmt = (n_fmt_sample >> 24) & 0xFF
        n_sample = n_fmt_sample & 0xFFFFFF
        pos_bp = pos_0based + 1

        if chrom != target_chrom_idx or n_allele != 2 or pos_bp < min_bp:
            continue

        mv_shared = memoryview(shared)
        off = 24
        # Skip ID string
        _id_typ, id_len, off = _read_bcf_typed_header(mv_shared, off)
        off += id_len

        # Read REF and ALT
        _r_typ, r_len, off = _read_bcf_typed_header(mv_shared, off)
        ref = shared[off : off + r_len].decode("ascii", errors="ignore").upper()
        off += r_len
        _a_typ, a_len, off = _read_bcf_typed_header(mv_shared, off)
        alt = shared[off : off + a_len].decode("ascii", errors="ignore").upper()
        off += a_len

        if ref not in VALID_BASES or alt not in VALID_BASES or ref == alt:
            continue

        # Check FILTER (empty == '.' or single PASS index)
        flt_typ, flt_cnt, off = _read_bcf_typed_header(mv_shared, off)
        if flt_cnt > 0:
            if pass_filter_idx is None or flt_cnt != 1:
                continue
            if flt_typ == 1:
                flt_val = struct.unpack_from("<b", mv_shared, off)[0]
            elif flt_typ == 2:
                flt_val = struct.unpack_from("<h", mv_shared, off)[0]
            elif flt_typ == 3:
                flt_val = struct.unpack_from("<i", mv_shared, off)[0]
            else:
                continue
            if flt_val != pass_filter_idx:
                continue

        haps = _extract_phased_gt_from_indiv(
            indiv,
            n_fmt=n_fmt,
            n_sample=n_sample,
            gt_idx=gt_idx,
            sample_mask=sample_mask,
        )
        if haps is None:
            continue

        alt_count = int(haps.sum())
        af = alt_count / (2.0 * n_matched)
        maf = min(af, 1.0 - af)
        if maf < min_maf:
            continue

        positions_bp.append(pos_bp)
        ref_codes.append(ord(ref))
        alt_codes.append(ord(alt))
        mafs.append(maf)
        hap_rows.append(haps)

        if len(hap_rows) >= target_loci:
            break

    if not hap_rows:
        raise ValueError(
            f"No biallelic phased SNPs with MAF >= {min_maf} and pos >= {min_bp} found on chr{chrom_label}"
        )

    n_loci = len(hap_rows)
    n_pops = len(HGDP_REGIONS)

    haplotypes = np.transpose(np.stack(hap_rows, axis=0), (1, 0, 2)).astype(np.uint8, copy=False)
    pop_idx_arr = np.asarray(sample_pop_indices, dtype=np.uint8)
    lai_tracts = np.broadcast_to(pop_idx_arr[:, None, None], (n_matched, n_loci, 2)).copy()
    global_ancestry = np.zeros((n_matched, n_pops), dtype=np.float32)
    global_ancestry[np.arange(n_matched), pop_idx_arr] = 1.0

    pos_bp_arr = np.asarray(positions_bp, dtype=np.int64)
    pos_cm_arr = ((pos_bp_arr - pos_bp_arr[0]).astype(np.float64) * 1.4e-6).astype(np.float32)
    chrom_arr = np.full(n_loci, chrom_id, dtype=np.uint8)
    ref_arr = np.asarray(ref_codes, dtype=np.uint8)
    alt_arr = np.asarray(alt_codes, dtype=np.uint8)

    shard_dir = _write_zarr_shard(
        output_dir,
        shard_id,
        haplotypes=haplotypes,
        lai_tracts=lai_tracts,
        global_ancestry=global_ancestry,
        chromosomes=chrom_arr,
        positions_bp=pos_bp_arr,
        positions_cm=pos_cm_arr,
        ref_alleles=ref_arr,
        alt_alleles=alt_arr,
        chrom_label=chrom_label,
        populations=list(HGDP_REGIONS),
        min_maf=float(min(mafs)),
        assembly=assembly,
        source=source,
    )

    manifest = _build_cohort_manifest(output_dir, f"{shard_id}.zarr")
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    verify_cohort_manifest(output_dir)

    pop_counts = Counter(HGDP_REGIONS[idx] for idx in sample_pop_indices)
    return {
        "output_dir": str(output_dir),
        "shard_dir": str(shard_dir),
        "manifest_path": str(manifest_path),
        "n_samples": n_matched,
        "n_loci": n_loci,
        "n_pops": n_pops,
        "populations": list(HGDP_REGIONS),
        "region_counts": dict(sorted(pop_counts.items())),
        "min_maf": float(min(mafs)),
        "mean_maf": float(np.mean(mafs)),
        "max_maf": float(max(mafs)),
        "pos_bp_min": int(pos_bp_arr[0]),
        "pos_bp_max": int(pos_bp_arr[-1]),
    }


def prepare_from_local_files(
    bcf_path: Path,
    meta_path: Path,
    output_dir: Path,
    *,
    target_loci: int = 2048,
    min_maf: float = 0.05,
    min_bp: int = 17_000_000,
    chrom_id: int = 22,
    shard_id: str = "shard_0000",
    assembly: str = "GRCh38",
    source: str = "gnomad_v3.1.2_hgdp_1kg",
) -> dict[str, object]:
    """Convert a local `.bcf` (BGZF/gzip-compressed) and metadata TSV into a Zarr v3 cohort."""
    if meta_path.suffix in {".gz", ".bgz"}:
        with gzip.open(meta_path, "rt", encoding="utf-8") as meta_handle:
            sample_to_region = parse_hgdp_sample_meta(meta_handle)
    else:
        with meta_path.open("r", encoding="utf-8") as meta_handle:
            sample_to_region = parse_hgdp_sample_meta(meta_handle)

    with bcf_path.open("rb") as raw_handle:
        magic = raw_handle.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(bcf_path, "rb") as gz_handle:
            return convert_bcf_stream_to_zarr(
                gz_handle,
                sample_to_region,
                output_dir,
                target_loci=target_loci,
                min_maf=min_maf,
                min_bp=min_bp,
                chrom_id=chrom_id,
                shard_id=shard_id,
                assembly=assembly,
                source=source,
            )
    with bcf_path.open("rb") as bcf_handle:
        return convert_bcf_stream_to_zarr(
            bcf_handle,
            sample_to_region,
            output_dir,
            target_loci=target_loci,
            min_maf=min_maf,
            min_bp=min_bp,
            chrom_id=chrom_id,
            shard_id=shard_id,
            assembly=assembly,
            source=source,
        )


def _fetch_sample_meta(url: str) -> dict[str, str]:
    """Download and parse the gnomAD HGDP+1kG sample metadata TSV.bgz over HTTPS."""
    try:
        with (
            _open_https_stream(url, timeout_s=60.0) as resp,
            gzip.GzipFile(fileobj=resp, mode="rb") as gz_stream,
            io.TextIOWrapper(gz_stream, encoding="utf-8") as text_stream,
        ):
            return parse_hgdp_sample_meta(text_stream)
    except (urllib.error.URLError, TimeoutError, EOFError, OSError, ValueError) as exc:
        raise RuntimeError(f"Failed to fetch HGDP+1kG sample metadata from {url}: {exc}") from exc


def download_and_prepare(
    output_dir: Path,
    *,
    chrom_id: int = 22,
    target_loci: int = 2048,
    min_maf: float = 0.05,
    min_bp: int = 17_000_000,
    meta_url: str = DEFAULT_SAMPLE_META_URL,
    bcf_url: str | None = None,
) -> dict[str, object]:
    """Stream gnomAD v3.1.2 HGDP+1kG phased BCF + metadata over HTTPS into Zarr v3."""
    resolved_bcf_url = hgdp_bcf_url(chrom_id) if bcf_url is None else bcf_url
    sample_to_region = _fetch_sample_meta(meta_url)
    try:
        with (
            _open_https_stream(resolved_bcf_url, timeout_s=120.0) as resp,
            gzip.GzipFile(fileobj=resp, mode="rb") as gz_stream,
        ):
            return convert_bcf_stream_to_zarr(
                gz_stream,
                sample_to_region,
                output_dir,
                target_loci=target_loci,
                min_maf=min_maf,
                min_bp=min_bp,
                chrom_id=chrom_id,
                shard_id="shard_0000",
                assembly="GRCh38",
                source="gnomad_v3.1.2_hgdp_1kg",
            )
    except (urllib.error.URLError, TimeoutError, EOFError, OSError, ValueError) as exc:
        raise RuntimeError(
            f"Failed to stream HGDP+1kG chr{chrom_id} BCF from {resolved_bcf_url}: {exc}"
        ) from exc


def _read_zarr_array(group: zarr.Group, name: str, dtype: type[np.generic]) -> np.ndarray:
    """Read a Zarr v3 child array into a NumPy array with the requested dtype."""
    node = group[name]
    if not isinstance(node, zarr.Array):
        raise TypeError(f"Expected Zarr array at {name!r}, got {type(node).__name__}")
    return np.asarray(node[:], dtype=dtype)


def split_zarr_cohort(
    source_dir: Path,
    split_output_dir: Path,
    *,
    seed: int = 42,
    val_fraction: float = 0.15,
    train_shard_size: int = 500,
) -> dict[str, object]:
    """Deterministically split a Zarr v3 cohort into stratified train/ and val/ cohorts."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must be in (0.0, 1.0)")
    if train_shard_size < 1:
        raise ValueError("train_shard_size must be >= 1")

    shard_dirs = sorted(p for p in source_dir.glob("*.zarr") if p.is_dir())
    if not shard_dirs:
        raise FileNotFoundError(f"No .zarr shards found in {source_dir}")

    haps_list: list[np.ndarray] = []
    lai_list: list[np.ndarray] = []
    anc_list: list[np.ndarray] = []
    first_group = zarr.open_group(str(shard_dirs[0]), mode="r")
    chrom_label = str(first_group.attrs.get("chromosome", "22"))
    raw_pops = first_group.attrs.get("populations")
    populations = [str(p) for p in raw_pops] if isinstance(raw_pops, list) else list(HGDP_REGIONS)
    raw_min_maf = first_group.attrs.get("min_maf", 0.05)
    min_maf = float(raw_min_maf) if isinstance(raw_min_maf, (int, float)) else 0.05
    assembly = str(first_group.attrs.get("assembly", "GRCh38"))
    source_attr = str(first_group.attrs.get("source", "gnomad_v3.1.2_hgdp_1kg"))

    chromosomes = _read_zarr_array(first_group, "chromosomes", np.uint8)
    positions_bp = _read_zarr_array(first_group, "positions_bp", np.int64)
    positions_cm = _read_zarr_array(first_group, "positions_cm", np.float32)
    ref_alleles = _read_zarr_array(first_group, "ref_alleles", np.uint8)
    alt_alleles = _read_zarr_array(first_group, "alt_alleles", np.uint8)

    for shard_path in shard_dirs:
        grp = zarr.open_group(str(shard_path), mode="r")
        haps_list.append(_read_zarr_array(grp, "haplotypes", np.uint8))
        lai_list.append(_read_zarr_array(grp, "lai_tracts", np.uint8))
        anc_list.append(_read_zarr_array(grp, "global_ancestry", np.float32))

    haplotypes = np.concatenate(haps_list, axis=0)
    lai_tracts = np.concatenate(lai_list, axis=0)
    global_ancestry = np.concatenate(anc_list, axis=0)

    n_total = int(haplotypes.shape[0])
    if n_total < 2:
        raise ValueError(f"Need at least 2 samples to split, got {n_total}")

    pop_labels = np.argmax(global_ancestry, axis=1)
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    for pop_idx in sorted(int(x) for x in np.unique(pop_labels)):
        reg_indices = np.flatnonzero(pop_labels == pop_idx)
        reg_perm = reg_indices[rng.permutation(len(reg_indices))]
        if len(reg_perm) == 1:
            train_parts.append(reg_perm)
            continue
        n_val_reg = max(1, min(len(reg_perm) - 1, round(len(reg_perm) * val_fraction)))
        val_parts.append(reg_perm[:n_val_reg])
        train_parts.append(reg_perm[n_val_reg:])

    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.intp)
    if len(val_idx) == 0:
        raise ValueError("Validation split is empty; increase val_fraction or sample count")

    # Shuffle across regions so shards are well-mixed.
    train_idx = train_idx[rng.permutation(len(train_idx))]
    val_idx = val_idx[rng.permutation(len(val_idx))]

    def _write_split(split_name: str, indices: np.ndarray, shard_size: int) -> dict[str, object]:
        out_dir = split_output_dir / split_name
        shard_names: list[str] = []
        for shard_num, start in enumerate(range(0, len(indices), shard_size)):
            chunk_idx = indices[start : start + shard_size]
            shard_id = f"shard_{shard_num:04d}"
            _write_zarr_shard(
                out_dir,
                shard_id,
                haplotypes=haplotypes[chunk_idx],
                lai_tracts=lai_tracts[chunk_idx],
                global_ancestry=global_ancestry[chunk_idx],
                chromosomes=chromosomes,
                positions_bp=positions_bp,
                positions_cm=positions_cm,
                ref_alleles=ref_alleles,
                alt_alleles=alt_alleles,
                chrom_label=chrom_label,
                populations=populations,
                min_maf=min_maf,
                assembly=assembly,
                source=source_attr,
            )
            shard_names.append(f"{shard_id}.zarr")
        manifest = _build_cohort_manifest(out_dir, shard_names)
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        verify_cohort_manifest(out_dir)
        split_pops = pop_labels[indices]
        region_counts = {
            populations[idx]: int(np.sum(split_pops == idx))
            for idx in sorted(int(x) for x in np.unique(split_pops))
        }
        return {
            "dir": str(out_dir),
            "n_samples": len(indices),
            "n_loci": int(haplotypes.shape[1]),
            "n_shards": len(shard_names),
            "shards": shard_names,
            "manifest_path": str(manifest_path),
            "region_counts": region_counts,
        }

    train_info = _write_split("train", train_idx, train_shard_size)
    val_info = _write_split("val", val_idx, len(val_idx))
    return {
        "source_dir": str(source_dir),
        "split_output_dir": str(split_output_dir),
        "seed": seed,
        "val_fraction": val_fraction,
        "n_total": n_total,
        "n_loci": int(haplotypes.shape[1]),
        "pos_bp_min": int(positions_bp[0]),
        "pos_bp_max": int(positions_bp[-1]),
        "train": train_info,
        "val": val_info,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for gnomAD v3.1.2 HGDP+1kG chr22 data ingestion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/real_hgdp_1kg_chr22"),
        help="Output Zarr v3 cohort directory (default: data/real_hgdp_1kg_chr22)",
    )
    parser.add_argument(
        "--chrom",
        type=int,
        default=22,
        help="Autosome number 1..22 to ingest (default: 22)",
    )
    parser.add_argument(
        "--loci",
        type=int,
        default=2048,
        help="Number of common biallelic SNPs to stream from chr22 (default: 2048)",
    )
    parser.add_argument(
        "--min-maf",
        type=float,
        default=0.05,
        help="Minimum minor allele frequency filter (default: 0.05)",
    )
    parser.add_argument(
        "--min-bp",
        type=int,
        default=17_000_000,
        help="Minimum 1-based GRCh38 position in bp (default: 17000000)",
    )
    parser.add_argument(
        "--bcf",
        type=Path,
        default=None,
        help="Optional local .bcf path instead of streaming from gnomAD GCS",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Optional local sample metadata .tsv / .tsv.bgz path",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="Split ingested cohort into stratified train/ and val/ subdirectories under --out",
    )
    parser.add_argument(
        "--split-from",
        type=Path,
        default=None,
        help="Optional existing Zarr cohort directory to split into --out/{train,val}",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Validation fraction when splitting (default: 0.15)",
    )
    parser.add_argument(
        "--train-shard-size",
        type=int,
        default=500,
        help="Samples per train shard when splitting (default: 500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic stratified splitting (default: 42)",
    )
    args = parser.parse_args(argv)

    if args.split_from is not None:
        summary = split_zarr_cohort(
            args.split_from,
            args.out,
            seed=args.seed,
            val_fraction=args.val_fraction,
            train_shard_size=args.train_shard_size,
        )
    elif args.split:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            if args.bcf is not None or args.meta is not None:
                if args.bcf is None or args.meta is None:
                    parser.error("--bcf and --meta must be provided together")
                raw_summary = prepare_from_local_files(
                    args.bcf,
                    args.meta,
                    tmp_path,
                    chrom_id=args.chrom,
                    target_loci=args.loci,
                    min_maf=args.min_maf,
                    min_bp=args.min_bp,
                )
            else:
                raw_summary = download_and_prepare(
                    tmp_path,
                    chrom_id=args.chrom,
                    target_loci=args.loci,
                    min_maf=args.min_maf,
                    min_bp=args.min_bp,
                )
            split_summary = split_zarr_cohort(
                tmp_path,
                args.out,
                seed=args.seed,
                val_fraction=args.val_fraction,
                train_shard_size=args.train_shard_size,
            )
            summary = {**split_summary, "ingest": raw_summary}
    elif args.bcf is not None or args.meta is not None:
        if args.bcf is None or args.meta is None:
            parser.error("--bcf and --meta must be provided together")
        summary = prepare_from_local_files(
            args.bcf,
            args.meta,
            args.out,
            chrom_id=args.chrom,
            target_loci=args.loci,
            min_maf=args.min_maf,
            min_bp=args.min_bp,
        )
    else:
        summary = download_and_prepare(
            args.out,
            chrom_id=args.chrom,
            target_loci=args.loci,
            min_maf=args.min_maf,
            min_bp=args.min_bp,
        )

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
