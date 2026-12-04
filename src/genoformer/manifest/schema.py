"""Schema definitions, constants, and boundary validators for the canonical manifest."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ASSEMBLY: Final[str] = "GRCh38"
MANIFEST_SCHEMA_VERSION: Final[str] = "1.0"

CANONICAL_CHROMOSOMES: Final[tuple[str, ...]] = (
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18",
    "19",
    "20",
    "21",
    "22",
    "X",
    "Y",
    "MT",
)

CHROMOSOME_TO_INDEX: Final[dict[str, int]] = {
    chrom: idx for idx, chrom in enumerate(CANONICAL_CHROMOSOMES)
}

DEFAULT_CHIP_NAMES: Final[tuple[str, ...]] = (
    "23andme_v5",
    "ancestrydna_v2",
    "ftdna",
)

MAX_INPUT_FILE_BYTES: Final[int] = 512 * 1024 * 1024
MAX_INPUT_ROWS: Final[int] = 20_000_000
MAX_BP_GRCh38: Final[int] = 4_294_967_295

_ALLELE_RE: Final[re.Pattern[str]] = re.compile(r"^[ACGT]{1,1024}$")
_RSID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_CHIP_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")


class ManifestError(Exception):
    """Base exception for canonical manifest operations."""


class ManifestValidationError(ManifestError, ValueError):
    """Raised when untrusted manifest or genetic-map inputs fail validation."""


class ManifestIntegrityError(ManifestError, ValueError):
    """Raised when SHA-256 verification detects manifest corruption or tampering."""


@dataclass(frozen=True, slots=True)
class RawVariant:
    """Validated input variant record prior to union merging and cM interpolation."""

    chrom: str
    bp_grch38: int
    ref: str
    alt: str
    rsid: str | None = None
    af: float | None = None


@dataclass(frozen=True, slots=True)
class CanonicalLocus:
    """Single canonical biallelic locus in the GRCh38 union manifest."""

    locus_id: int
    chrom: str
    chrom_idx: int
    bp_grch38: int
    cm: float
    ref: str
    alt: str
    rsid: str | None
    af: float | None
    chip_masks: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class ManifestMetadata:
    """Deterministic summary metadata and SHA-256 digests for a manifest artifact."""

    schema_version: str
    assembly: str
    num_loci: int
    chip_names: tuple[str, ...]
    chrom_counts: dict[str, int]
    content_sha256: str
    file_sha256: str | None = None


def validate_nonempty_path(path: Path) -> Path:
    """Validate that a filesystem path is non-empty and free of null bytes."""
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise ManifestValidationError("Path must be non-empty and free of null bytes")
    return path


def validate_input_file(path: Path, *, max_bytes: int = MAX_INPUT_FILE_BYTES) -> Path:
    """Validate an untrusted input file path and enforce maximum byte size."""
    checked = validate_nonempty_path(path)
    if not checked.exists() or not checked.is_file():
        raise ManifestValidationError(f"Input file does not exist or is not a file: {checked}")
    size = checked.stat().st_size
    if size > max_bytes:
        raise ManifestValidationError(
            f"Input file {checked} exceeds size limit ({size} > {max_bytes} bytes)"
        )
    return checked


def normalize_chromosome(raw: str) -> str:
    """Normalize chromosome identifiers to canonical GRCh38 labels (1..22, X, Y, MT)."""
    cleaned = raw.strip().upper()
    if cleaned.startswith("CHR"):
        cleaned = cleaned[3:]
    if cleaned == "M":
        cleaned = "MT"
    if cleaned not in CHROMOSOME_TO_INDEX:
        raise ManifestValidationError(f"Unsupported chromosome identifier: {raw!r}")
    return cleaned


def normalize_allele(raw: str, *, field_name: str = "allele") -> str:
    """Validate and normalize a biallelic nucleotide allele string."""
    cleaned = raw.strip().upper()
    if not _ALLELE_RE.match(cleaned):
        raise ManifestValidationError(f"Invalid {field_name} allele {raw!r}; expected [ACGT]+")
    return cleaned


def normalize_rsid(raw: str | None) -> str | None:
    """Normalize an optional variant identifier, rejecting invalid characters."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned == ".":
        return None
    if not _RSID_RE.match(cleaned):
        raise ManifestValidationError(f"Invalid rsID identifier: {raw!r}")
    return cleaned


def validate_bp(bp: int) -> int:
    """Validate a 1-based GRCh38 physical base-pair coordinate."""
    if isinstance(bp, bool) or not isinstance(bp, int):
        raise ManifestValidationError(f"Base-pair position must be an integer, got {type(bp)}")
    if bp < 1 or bp > MAX_BP_GRCh38:
        raise ManifestValidationError(
            f"GRCh38 bp coordinate out of bounds [1, {MAX_BP_GRCh38}]: {bp}"
        )
    return bp


def validate_cm(cm: float) -> float:
    """Validate a finite non-negative centiMorgan genetic map coordinate."""
    if isinstance(cm, bool) or not isinstance(cm, int | float):
        raise ManifestValidationError(f"cM value must be numeric, got {type(cm)}")
    value = float(cm)
    if not math.isfinite(value) or value < 0.0:
        raise ManifestValidationError(f"cM coordinate must be finite and >= 0.0, got {cm!r}")
    return value


def validate_af(af: float | None) -> float | None:
    """Validate an optional alternate allele frequency in [0.0, 1.0]."""
    if af is None:
        return None
    if isinstance(af, bool) or not isinstance(af, int | float):
        raise ManifestValidationError(f"Allele frequency must be numeric, got {type(af)}")
    value = float(af)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ManifestValidationError(f"Allele frequency must be finite in [0.0, 1.0], got {af!r}")
    return value


def normalize_chip_name(raw: str) -> str:
    """Normalize and validate a vendor chip mask identifier."""
    cleaned = raw.strip().lower()
    if not _CHIP_NAME_RE.match(cleaned):
        raise ManifestValidationError(
            f"Invalid chip name {raw!r}; expected lowercase alphanumeric/underscore identifier"
        )
    return cleaned


def chip_mask_column(chip_name: str) -> str:
    """Return the canonical boolean mask column name for a vendor chip."""
    return f"mask_{normalize_chip_name(chip_name)}"


def validate_raw_variant(variant: RawVariant) -> RawVariant:
    """Return a normalized and validated RawVariant, rejecting multiallelic or invalid fields."""
    chrom = normalize_chromosome(variant.chrom)
    bp = validate_bp(variant.bp_grch38)
    ref = normalize_allele(variant.ref, field_name="ref")
    alt = normalize_allele(variant.alt, field_name="alt")
    if ref == alt:
        raise ManifestValidationError(
            f"Biallelic variant at {chrom}:{bp} must have ref != alt (got {ref}/{alt})"
        )
    rsid = normalize_rsid(variant.rsid)
    af = validate_af(variant.af)
    return RawVariant(chrom=chrom, bp_grch38=bp, ref=ref, alt=alt, rsid=rsid, af=af)
