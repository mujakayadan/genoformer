"""Streaming bounded parsers for DTC microarray exports and VCF files."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from genoformer.logger import StructuredLogger
from genoformer.tokenizer.validation import (
    BoundaryLimits,
    BoundedLineReader,
    TokenizerValidationError,
    normalize_chromosome,
    validate_dtc_allele,
    validate_input_path,
    validate_position,
    validate_rsid,
    validate_vcf_alt,
    validate_vcf_ref,
)
from genoformer.tokenizer.vocab import GenomeBuild, RawVariantCall, VendorChip

VendorArg = Literal[
    "auto",
    "23andme",
    "23andme_v3",
    "23andme_v4",
    "23andme_v5",
    "ancestrydna",
    "ancestrydna_v1",
    "ancestrydna_v2",
    "ftdna",
]

_DTC_MISSING = frozenset({"-", "--", "0", "00"})
_DTC_INDEL_CHARS = frozenset({"I", "D"})
_DTC_BASES = frozenset({"A", "C", "G", "T"})


@dataclass(frozen=True, slots=True)
class ParsedInput:
    """Validated variant calls and provenance metadata from a DTC or VCF file."""

    vendor: VendorChip
    source_build: GenomeBuild
    calls: tuple[RawVariantCall, ...]
    input_sha256: str
    total_rows: int
    sample_id: str | None = None


def _infer_build_from_text(line_lower: str) -> GenomeBuild | None:
    if "grch38" in line_lower or "hg38" in line_lower or "build 38" in line_lower:
        return "GRCh38"
    if (
        "grch37" in line_lower
        or "hg19" in line_lower
        or "build 37" in line_lower
        or "b37" in line_lower
    ):
        return "GRCh37"
    return None


def _detect_format_from_lines(lines: list[str]) -> tuple[VendorChip, GenomeBuild]:
    detected_vendor: VendorChip | None = None
    detected_build: GenomeBuild | None = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        lower = stripped.lower()

        if detected_build is None:
            detected_build = _infer_build_from_text(lower)

        if stripped.startswith("##"):
            if "fileformat=vcf" in lower:
                detected_vendor = "vcf"
            if "length=249250621" in lower and detected_build is None:
                detected_build = "GRCh37"
            elif "length=248956422" in lower and detected_build is None:
                detected_build = "GRCh38"
            continue

        if stripped.startswith("#CHROM\t") or stripped == "#CHROM":
            detected_vendor = "vcf"
            break

        if stripped.startswith("#"):
            if "23andme" in lower:
                if "v3" in lower:
                    detected_vendor = "23andme_v3"
                elif "v4" in lower:
                    detected_vendor = "23andme_v4"
                else:
                    detected_vendor = "23andme_v5"
            elif "ancestrydna" in lower:
                if "v1" in lower or "1.0" in lower:
                    detected_vendor = "ancestrydna_v1"
                else:
                    detected_vendor = "ancestrydna_v2"
            elif "familytreedna" in lower or "ftdna" in lower:
                detected_vendor = "ftdna"
            continue

        # Inspect header or first data row shape.
        if "," in stripped and "\t" not in stripped:
            parts = next(csv.reader([stripped]))
            if len(parts) == 4:
                if detected_vendor is None:
                    detected_vendor = "ftdna"
                break
        tab_parts = stripped.split("\t")
        if len(tab_parts) == 5:
            if detected_vendor is None:
                detected_vendor = "ancestrydna_v2"
            break
        if len(tab_parts) == 4:
            if detected_vendor is None:
                detected_vendor = "23andme_v5"
            break
        if len(tab_parts) >= 8:
            detected_vendor = "vcf"
            break

    if detected_vendor is None:
        raise TokenizerValidationError("unable to detect DTC or VCF format from input headers")

    if detected_build is None:
        # VCF files target GRCh38 by default; legacy DTC exports default to GRCh37 unless stated.
        detected_build = "GRCh38" if detected_vendor == "vcf" else "GRCh37"

    return detected_vendor, detected_build


def detect_vendor_format(
    path: Path,
    *,
    limits: BoundaryLimits | None = None,
    allowed_root: Path | None = None,
) -> tuple[VendorChip, GenomeBuild]:
    """Inspect bounded header lines to detect vendor chip format and reference build."""
    effective_limits = limits or BoundaryLimits()
    safe_path = validate_input_path(
        path,
        allowed_root=allowed_root,
        max_file_bytes=effective_limits.max_file_bytes,
    )
    probe_limits = BoundaryLimits(
        max_file_bytes=effective_limits.max_file_bytes,
        max_decompressed_bytes=effective_limits.max_decompressed_bytes,
        max_rows=min(effective_limits.max_rows, 16_384),
        max_line_length=effective_limits.max_line_length,
        max_allele_length=effective_limits.max_allele_length,
        max_rsid_length=effective_limits.max_rsid_length,
    )
    reader = BoundedLineReader(safe_path, limits=probe_limits)
    preview: list[str] = []
    for _, line in reader:
        preview.append(line)
        if line.startswith("#CHROM\t") or line == "#CHROM":
            break
        if not line.startswith("#") and line.strip() and len(preview) >= 2:
            break
    return _detect_format_from_lines(preview)


def _normalize_vendor_arg(vendor: VendorArg, detected: VendorChip) -> VendorChip:
    if vendor == "auto":
        return detected
    if vendor == "23andme":
        return detected if detected.startswith("23andme_") else "23andme_v5"
    if vendor == "ancestrydna":
        return detected if detected.startswith("ancestrydna_") else "ancestrydna_v2"
    return vendor


def _parse_single_genotype_str(
    genotype: str,
    *,
    line_number: int,
) -> tuple[tuple[str, ...], bool]:
    """Parse a 23andMe/FTDNA genotype string into normalized alleles and indel flag."""
    if genotype in _DTC_MISSING:
        return ("-", "-"), False

    if len(genotype) == 1:
        if genotype in _DTC_INDEL_CHARS:
            return (genotype,), True
        if genotype in _DTC_BASES:
            return (genotype,), False
        raise TokenizerValidationError(
            f"unsupported single-character DTC genotype '{genotype}'",
            line_number=line_number,
            field="genotype",
        )

    if len(genotype) == 2:
        a1, a2 = genotype[0], genotype[1]
        if a1 in _DTC_INDEL_CHARS or a2 in _DTC_INDEL_CHARS:
            if {a1, a2} <= _DTC_INDEL_CHARS:
                return (a1, a2), True
            raise TokenizerValidationError(
                f"mixed indel/SNP DTC genotype '{genotype}'",
                line_number=line_number,
                field="genotype",
            )
        if a1 in _DTC_BASES and a2 in _DTC_BASES:
            return (a1, a2), False
        raise TokenizerValidationError(
            f"unsupported diploid DTC genotype '{genotype}'",
            line_number=line_number,
            field="genotype",
        )

    raise TokenizerValidationError(
        f"unexpected DTC genotype length ({len(genotype)}) for '{genotype[:16]}'",
        line_number=line_number,
        field="genotype",
    )


def _parse_ancestry_alleles(
    raw_a1: str,
    raw_a2: str,
    *,
    line_number: int,
    max_allele_length: int,
) -> tuple[tuple[str, ...], bool]:
    a1 = validate_dtc_allele(raw_a1, max_length=max_allele_length, line_number=line_number)
    a2 = validate_dtc_allele(raw_a2, max_length=max_allele_length, line_number=line_number)
    if a1 in _DTC_MISSING or a2 in _DTC_MISSING:
        return ("-", "-"), False
    if len(a1) != 1 or len(a2) != 1:
        raise TokenizerValidationError(
            f"unexpected AncestryDNA allele length: '{a1}/{a2}'",
            line_number=line_number,
            field="allele",
        )
    if a1 in _DTC_INDEL_CHARS or a2 in _DTC_INDEL_CHARS:
        if {a1, a2} <= _DTC_INDEL_CHARS:
            return (a1, a2), True
        raise TokenizerValidationError(
            f"mixed indel/SNP AncestryDNA genotype '{a1}/{a2}'",
            line_number=line_number,
            field="allele",
        )
    if a1 in _DTC_BASES and a2 in _DTC_BASES:
        return (a1, a2), False
    raise TokenizerValidationError(
        f"unsupported AncestryDNA alleles '{a1}/{a2}'",
        line_number=line_number,
        field="allele",
    )


def parse_dtc_file(
    path: Path,
    *,
    vendor: VendorArg = "auto",
    source_build: GenomeBuild | None = None,
    limits: BoundaryLimits | None = None,
    allowed_root: Path | None = None,
    logger: StructuredLogger | None = None,
) -> ParsedInput:
    """Stream and validate a 23andMe, AncestryDNA, or FamilyTreeDNA raw export."""
    effective_limits = limits or BoundaryLimits()
    safe_path = validate_input_path(
        path,
        allowed_root=allowed_root,
        max_file_bytes=effective_limits.max_file_bytes,
    )
    detected_vendor, detected_build = detect_vendor_format(
        safe_path,
        limits=effective_limits,
        allowed_root=allowed_root,
    )
    resolved_vendor = _normalize_vendor_arg(vendor, detected_vendor)
    if resolved_vendor == "vcf":
        raise TokenizerValidationError(
            "VCF file passed to parse_dtc_file; use parse_vcf_file instead",
            field="vendor",
        )
    resolved_build = source_build or detected_build

    calls: list[RawVariantCall] = []
    reader = BoundedLineReader(safe_path, limits=effective_limits)
    header_checked = False

    for line_num, raw_line in reader:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if resolved_vendor == "ftdna":
            fields = next(csv.reader([stripped]))
            if not header_checked and fields and fields[0].strip().lower() == "rsid":
                header_checked = True
                continue
            header_checked = True
            if len(fields) != 4:
                raise TokenizerValidationError(
                    f"expected 4 FTDNA CSV columns, got {len(fields)}",
                    line_number=line_num,
                    field="columns",
                )
            raw_rsid, raw_chrom, raw_pos, raw_gt = fields
            rsid = validate_rsid(
                raw_rsid,
                max_length=effective_limits.max_rsid_length,
                line_number=line_num,
            )
            chrom = normalize_chromosome(raw_chrom, line_number=line_num)
            pos = validate_position(raw_pos, chrom, line_number=line_num)
            gt_clean = validate_dtc_allele(
                raw_gt,
                max_length=effective_limits.max_allele_length,
                line_number=line_num,
            )
            alleles, is_indel = _parse_single_genotype_str(gt_clean, line_number=line_num)
            calls.append(
                RawVariantCall(
                    rsid=rsid,
                    chrom=chrom,
                    pos=pos,
                    alleles=alleles,
                    is_indel=is_indel,
                    line_number=line_num,
                )
            )
            continue

        fields = stripped.split("\t")
        if not header_checked and fields and fields[0].strip().lower() == "rsid":
            header_checked = True
            continue
        header_checked = True

        if resolved_vendor.startswith("ancestrydna_"):
            if len(fields) != 5:
                raise TokenizerValidationError(
                    f"expected 5 AncestryDNA tab columns, got {len(fields)}",
                    line_number=line_num,
                    field="columns",
                )
            raw_rsid, raw_chrom, raw_pos, raw_a1, raw_a2 = fields
            rsid = validate_rsid(
                raw_rsid,
                max_length=effective_limits.max_rsid_length,
                line_number=line_num,
            )
            chrom = normalize_chromosome(raw_chrom, line_number=line_num)
            pos = validate_position(raw_pos, chrom, line_number=line_num)
            alleles, is_indel = _parse_ancestry_alleles(
                raw_a1,
                raw_a2,
                line_number=line_num,
                max_allele_length=effective_limits.max_allele_length,
            )
            calls.append(
                RawVariantCall(
                    rsid=rsid,
                    chrom=chrom,
                    pos=pos,
                    alleles=alleles,
                    is_indel=is_indel,
                    line_number=line_num,
                )
            )
            continue

        # 23andMe v3 / v4 / v5
        if len(fields) != 4:
            raise TokenizerValidationError(
                f"expected 4 23andMe tab columns, got {len(fields)}",
                line_number=line_num,
                field="columns",
            )
        raw_rsid, raw_chrom, raw_pos, raw_gt = fields
        rsid = validate_rsid(
            raw_rsid,
            max_length=effective_limits.max_rsid_length,
            line_number=line_num,
        )
        chrom = normalize_chromosome(raw_chrom, line_number=line_num)
        pos = validate_position(raw_pos, chrom, line_number=line_num)
        gt_clean = validate_dtc_allele(
            raw_gt,
            max_length=effective_limits.max_allele_length,
            line_number=line_num,
        )
        alleles, is_indel = _parse_single_genotype_str(gt_clean, line_number=line_num)
        calls.append(
            RawVariantCall(
                rsid=rsid,
                chrom=chrom,
                pos=pos,
                alleles=alleles,
                is_indel=is_indel,
                line_number=line_num,
            )
        )

    if not calls:
        raise TokenizerValidationError("DTC input contains zero variant records", field="rows")

    if logger is not None:
        logger.info(
            "Parsed DTC input",
            vendor=resolved_vendor,
            source_build=resolved_build,
            rows=len(calls),
            sha256=reader.sha256_hex,
        )

    return ParsedInput(
        vendor=resolved_vendor,
        source_build=resolved_build,
        calls=tuple(calls),
        input_sha256=reader.sha256_hex,
        total_rows=len(calls),
    )


def _parse_vcf_gt(
    gt_raw: str,
    *,
    num_alleles: int,
    line_number: int,
) -> tuple[tuple[int, ...] | None, bool]:
    if not gt_raw or gt_raw in {".", "./.", ".|."}:
        return None, False

    if "|" in gt_raw:
        phased = True
        parts = gt_raw.split("|")
    elif "/" in gt_raw:
        phased = False
        parts = gt_raw.split("/")
    else:
        phased = False
        parts = [gt_raw]

    if len(parts) not in {1, 2}:
        raise TokenizerValidationError(
            f"unsupported VCF ploidy in GT '{gt_raw}'",
            line_number=line_number,
            field="gt",
        )
    if any(part == "." for part in parts):
        return None, phased

    indices: list[int] = []
    for part in parts:
        if not part.isdigit():
            raise TokenizerValidationError(
                f"invalid VCF GT allele index '{part}'",
                line_number=line_number,
                field="gt",
            )
        idx = int(part)
        if idx < 0 or idx >= num_alleles:
            raise TokenizerValidationError(
                f"VCF GT allele index {idx} out of bounds for {num_alleles} alleles",
                line_number=line_number,
                field="gt",
            )
        indices.append(idx)
    return tuple(indices), phased


def parse_vcf_file(
    path: Path,
    *,
    sample_id: str | None = None,
    source_build: GenomeBuild | None = None,
    limits: BoundaryLimits | None = None,
    allowed_root: Path | None = None,
    logger: StructuredLogger | None = None,
) -> ParsedInput:
    """Stream and validate a VCF/VCF.GZ file for a single target sample."""
    effective_limits = limits or BoundaryLimits()
    safe_path = validate_input_path(
        path,
        allowed_root=allowed_root,
        max_file_bytes=effective_limits.max_file_bytes,
    )

    reader = BoundedLineReader(safe_path, limits=effective_limits)
    resolved_build: GenomeBuild | None = source_build
    sample_col_idx: int | None = None
    resolved_sample: str | None = sample_id
    saw_chrom_header = False
    calls: list[RawVariantCall] = []

    for line_num, raw_line in reader:
        stripped = raw_line.strip()
        if not stripped:
            continue

        if stripped.startswith("##"):
            if resolved_build is None:
                lower = stripped.lower()
                resolved_build = _infer_build_from_text(lower)
                if resolved_build is None and "length=249250621" in lower:
                    resolved_build = "GRCh37"
            continue

        if stripped.startswith("#CHROM"):
            header_cols = stripped.split("\t")
            if len(header_cols) < 10:
                raise TokenizerValidationError(
                    "VCF header must include FORMAT and at least one sample column",
                    line_number=line_num,
                    field="header",
                )
            samples = header_cols[9:]
            if sample_id is None:
                sample_col_idx = 9
                resolved_sample = samples[0]
            else:
                if sample_id not in samples:
                    raise TokenizerValidationError(
                        f"sample '{sample_id}' not found in VCF header",
                        line_number=line_num,
                        field="sample_id",
                    )
                sample_col_idx = 9 + samples.index(sample_id)
            saw_chrom_header = True
            continue

        if stripped.startswith("#"):
            continue

        if not saw_chrom_header or sample_col_idx is None:
            raise TokenizerValidationError(
                "VCF data record encountered before #CHROM header",
                line_number=line_num,
                field="header",
            )

        cols = stripped.split("\t")
        if len(cols) <= sample_col_idx:
            raise TokenizerValidationError(
                f"VCF row has {len(cols)} columns, expected > {sample_col_idx}",
                line_number=line_num,
                field="columns",
            )

        chrom = normalize_chromosome(cols[0], line_number=line_num)
        pos = validate_position(cols[1], chrom, line_number=line_num)
        rsid = validate_rsid(
            cols[2],
            max_length=effective_limits.max_rsid_length,
            line_number=line_num,
        )
        ref = validate_vcf_ref(
            cols[3],
            max_length=effective_limits.max_allele_length,
            line_number=line_num,
        )
        alt_str = validate_vcf_alt(
            cols[4],
            max_length=effective_limits.max_allele_length,
            line_number=line_num,
        )
        alt_alleles = tuple(alt_str.split(","))
        all_alleles = (ref, *alt_alleles)

        format_fields = cols[8].split(":")
        sample_fields = cols[sample_col_idx].split(":")
        if "GT" not in format_fields:
            gt_indices: tuple[int, ...] | None = None
            phased = False
        else:
            gt_pos = format_fields.index("GT")
            gt_raw = sample_fields[gt_pos] if gt_pos < len(sample_fields) else "."
            gt_indices, phased = _parse_vcf_gt(
                gt_raw,
                num_alleles=len(all_alleles),
                line_number=line_num,
            )

        is_indel = len(ref) != 1 or any(len(alt) != 1 or alt == "*" for alt in alt_alleles)
        if gt_indices is not None and len(alt_alleles) > 1:
            # Check if only chosen alleles are single-base or indel.
            chosen = {all_alleles[idx] for idx in gt_indices}
            is_indel = len(ref) != 1 or any(len(a) != 1 or a == "*" for a in chosen)

        calls.append(
            RawVariantCall(
                rsid=rsid,
                chrom=chrom,
                pos=pos,
                alleles=all_alleles,
                phased=phased,
                gt_indices=gt_indices,
                is_indel=is_indel,
                strand="+",
                line_number=line_num,
            )
        )

    if not saw_chrom_header or not calls:
        raise TokenizerValidationError("VCF input contains zero variant records", field="rows")

    final_build: GenomeBuild = resolved_build or "GRCh38"
    if logger is not None:
        logger.info(
            "Parsed VCF input",
            sample_id=resolved_sample,
            source_build=final_build,
            rows=len(calls),
            sha256=reader.sha256_hex,
        )

    return ParsedInput(
        vendor="vcf",
        source_build=final_build,
        calls=tuple(calls),
        input_sha256=reader.sha256_hex,
        total_rows=len(calls),
        sample_id=resolved_sample,
    )
