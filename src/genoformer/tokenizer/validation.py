"""Strict untrusted input boundary validation for DTC and VCF files."""

import gzip
import hashlib
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from genoformer.tokenizer.vocab import GRCh38_CHROM_LENGTHS

_DTC_ALLELE_RE = re.compile(r"^[ACGTID0-9-]+$")
_VCF_REF_RE = re.compile(r"^[ACGTN]+$")
_VCF_ALT_RE = re.compile(r"^[ACGTN*]+(,[ACGTN*]+)*$")
_RSID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_POS_RE = re.compile(r"^[0-9]+$")
_GZIP_MAGIC = b"\x1f\x8b"

_DTC_NUMERIC_CHROM_MAP: dict[str, str] = {
    "23": "X",
    "24": "Y",
    "25": "X",
    "26": "MT",
}


class TokenizerValidationError(ValueError):
    """Raised when an untrusted input fails boundary or schema validation."""

    def __init__(
        self,
        message: str,
        *,
        line_number: int | None = None,
        field: str | None = None,
    ) -> None:
        self.line_number = line_number
        self.field = field
        prefix_parts: list[str] = []
        if line_number is not None and line_number > 0:
            prefix_parts.append(f"line {line_number}")
        if field is not None:
            prefix_parts.append(f"field '{field}'")
        prefix = f"[{', '.join(prefix_parts)}] " if prefix_parts else ""
        super().__init__(f"{prefix}{message}")


@dataclass(frozen=True, slots=True)
class BoundaryLimits:
    """Resource and schema limits enforced before parser memory allocation."""

    max_file_bytes: int = 256 * 1024 * 1024
    max_decompressed_bytes: int = 512 * 1024 * 1024
    max_rows: int = 10_000_000
    max_line_length: int = 65_536
    max_allele_length: int = 256
    max_rsid_length: int = 64


def validate_input_path(
    path: Path,
    *,
    allowed_root: Path | None = None,
    max_file_bytes: int = 256 * 1024 * 1024,
) -> Path:
    """Validate path safety, containment within allowed_root, and file size."""
    raw_str = str(path)
    if not raw_str.strip() or "\x00" in raw_str:
        raise TokenizerValidationError(
            "input path must be non-empty and free of null bytes", field="path"
        )

    resolved = path.resolve()
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise TokenizerValidationError(
                f"path escapes allowed root directory: {resolved}",
                field="path",
            )

    if not resolved.exists():
        raise TokenizerValidationError(f"input file does not exist: {resolved}", field="path")
    if not resolved.is_file():
        raise TokenizerValidationError(
            f"input path is not a regular file: {resolved}", field="path"
        )

    file_size = resolved.stat().st_size
    if file_size <= 0:
        raise TokenizerValidationError("input file is empty", field="path")
    if file_size > max_file_bytes:
        raise TokenizerValidationError(
            f"input file size {file_size} exceeds limit {max_file_bytes} bytes",
            field="path",
        )
    return resolved


def normalize_chromosome(raw_chrom: str, *, line_number: int = 0) -> str:
    """Normalize and validate chromosome identifier against the GRCh38 whitelist."""
    cleaned = raw_chrom.strip()
    if not cleaned:
        raise TokenizerValidationError(
            "empty chromosome identifier", line_number=line_number, field="chrom"
        )

    if cleaned.lower().startswith("chr"):
        cleaned = cleaned[3:]

    upper = cleaned.upper()
    if upper == "M":
        upper = "MT"
    elif upper in _DTC_NUMERIC_CHROM_MAP:
        upper = _DTC_NUMERIC_CHROM_MAP[upper]

    if upper not in GRCh38_CHROM_LENGTHS:
        raise TokenizerValidationError(
            f"unsupported chromosome '{raw_chrom}'",
            line_number=line_number,
            field="chrom",
        )
    return upper


def validate_position(raw_pos: str, chrom: str, *, line_number: int = 0) -> int:
    """Validate 1-based physical position within GRCh38 chromosome bounds."""
    cleaned = raw_pos.strip()
    if not _POS_RE.match(cleaned):
        raise TokenizerValidationError(
            f"invalid genomic position '{raw_pos}'",
            line_number=line_number,
            field="pos",
        )
    pos = int(cleaned)
    max_bp = GRCh38_CHROM_LENGTHS[chrom]
    if pos < 1 or pos > max_bp:
        raise TokenizerValidationError(
            f"position {pos} out of GRCh38 bounds [1, {max_bp}] for chr{chrom}",
            line_number=line_number,
            field="pos",
        )
    return pos


def validate_rsid(
    raw_rsid: str,
    *,
    max_length: int = 64,
    line_number: int = 0,
) -> str:
    """Validate variant identifier string at the input boundary."""
    cleaned = raw_rsid.strip()
    if not cleaned or len(cleaned) > max_length or not _RSID_RE.match(cleaned):
        raise TokenizerValidationError(
            f"invalid variant identifier '{raw_rsid[:32]}'",
            line_number=line_number,
            field="rsid",
        )
    return cleaned


def validate_dtc_allele(
    raw_allele: str,
    *,
    max_length: int = 256,
    line_number: int = 0,
) -> str:
    """Validate a DTC allele or genotype token against [ACGTID0-9-]+."""
    cleaned = raw_allele.strip().upper()
    if not cleaned or len(cleaned) > max_length or not _DTC_ALLELE_RE.match(cleaned):
        raise TokenizerValidationError(
            f"invalid DTC allele/genotype '{raw_allele[:32]}'",
            line_number=line_number,
            field="allele",
        )
    return cleaned


def validate_vcf_ref(
    raw_ref: str,
    *,
    max_length: int = 256,
    line_number: int = 0,
) -> str:
    """Validate a VCF REF allele string."""
    cleaned = raw_ref.strip().upper()
    if not cleaned or len(cleaned) > max_length or not _VCF_REF_RE.match(cleaned):
        raise TokenizerValidationError(
            f"invalid VCF REF allele '{raw_ref[:32]}'",
            line_number=line_number,
            field="ref",
        )
    return cleaned


def validate_vcf_alt(
    raw_alt: str,
    *,
    max_length: int = 256,
    line_number: int = 0,
) -> str:
    """Validate a VCF ALT allele string (single or comma-separated biallelic/multiallelic)."""
    cleaned = raw_alt.strip().upper()
    if not cleaned or len(cleaned) > max_length or not _VCF_ALT_RE.match(cleaned):
        raise TokenizerValidationError(
            f"invalid VCF ALT allele '{raw_alt[:32]}'",
            line_number=line_number,
            field="alt",
        )
    return cleaned


class _ByteLineStream(Protocol):
    def readline(self, size: int = -1, /) -> bytes: ...


class BoundedLineReader:
    """Streaming line reader enforcing line length, decompressed bytes, and row caps."""

    def __init__(self, path: Path, *, limits: BoundaryLimits) -> None:
        self._path = path
        self._limits = limits
        self._hasher = hashlib.sha256()
        self.decompressed_bytes = 0
        self.line_count = 0

    @property
    def sha256_hex(self) -> str:
        """Return hex SHA-256 digest of the raw input file bytes read."""
        return self._hasher.hexdigest()

    def _iter_raw_lines(
        self, stream: _ByteLineStream, *, is_gzip: bool
    ) -> Iterator[tuple[int, str]]:
        read_limit = self._limits.max_line_length + 1
        while True:
            raw_line = stream.readline(read_limit)
            if not raw_line:
                break
            if len(raw_line) > self._limits.max_line_length and not raw_line.endswith(b"\n"):
                raise TokenizerValidationError(
                    f"line exceeds maximum length of {self._limits.max_line_length} bytes",
                    line_number=self.line_count + 1,
                    field="line",
                )
            self.line_count += 1
            if self.line_count > self._limits.max_rows:
                raise TokenizerValidationError(
                    f"row count exceeds maximum limit of {self._limits.max_rows}",
                    line_number=self.line_count,
                    field="rows",
                )
            self.decompressed_bytes += len(raw_line)
            if self.decompressed_bytes > self._limits.max_decompressed_bytes:
                raise TokenizerValidationError(
                    f"decompressed input exceeds limit of {self._limits.max_decompressed_bytes} bytes",
                    line_number=self.line_count,
                    field="size",
                )
            if not is_gzip:
                self._hasher.update(raw_line)
            try:
                decoded = raw_line.decode("utf-8").rstrip("\r\n")
            except UnicodeDecodeError as exc:
                raise TokenizerValidationError(
                    "input contains invalid UTF-8 bytes",
                    line_number=self.line_count,
                    field="encoding",
                ) from exc
            yield self.line_count, decoded

    def __iter__(self) -> Iterator[tuple[int, str]]:
        with self._path.open("rb") as raw_handle:
            magic = raw_handle.read(2)
            raw_handle.seek(0)
            is_gzip = magic == _GZIP_MAGIC or self._path.suffix.lower() == ".gz"

            if is_gzip:
                # Hash compressed bytes sequentially in bounded chunks first or via wrapper.
                while True:
                    chunk = raw_handle.read(1024 * 1024)
                    if not chunk:
                        break
                    self._hasher.update(chunk)
                raw_handle.seek(0)
                try:
                    with gzip.GzipFile(fileobj=raw_handle, mode="rb") as gz_stream:
                        yield from self._iter_raw_lines(gz_stream, is_gzip=True)
                except (OSError, zlib.error, EOFError) as exc:
                    raise TokenizerValidationError(
                        f"corrupt gzip stream: {exc}",
                        line_number=self.line_count + 1,
                        field="gzip",
                    ) from exc
            else:
                yield from self._iter_raw_lines(raw_handle, is_gzip=False)
