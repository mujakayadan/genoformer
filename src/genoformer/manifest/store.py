"""Canonical manifest storage with SHA-256 verification, mmap lookup, and Parquet I/O."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import mmap
import struct
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Final, Self, cast

from genoformer.logger import StructuredLogger
from genoformer.manifest.schema import (
    ASSEMBLY,
    CANONICAL_CHROMOSOMES,
    CHROMOSOME_TO_INDEX,
    MANIFEST_SCHEMA_VERSION,
    MAX_INPUT_FILE_BYTES,
    CanonicalLocus,
    ManifestIntegrityError,
    ManifestMetadata,
    ManifestValidationError,
    chip_mask_column,
    normalize_allele,
    normalize_chip_name,
    normalize_chromosome,
    normalize_rsid,
    validate_af,
    validate_bp,
    validate_cm,
    validate_input_file,
    validate_nonempty_path,
)

_MAGIC: Final[bytes] = b"GFMANIF1"
_HEADER_STRUCT: Final[struct.Struct] = struct.Struct("<8sHHQHHQQI20x")
_HEADER_SIZE: Final[int] = _HEADER_STRUCT.size  # 64 bytes
_VERSION_MAJOR: Final[int] = 1
_VERSION_MINOR: Final[int] = 0
_HASH_CHUNK_BYTES: Final[int] = 1024 * 1024


def _align8(offset: int) -> int:
    return (offset + 7) & ~7


def _pad8_bytes(data: bytes) -> bytes:
    rem = len(data) % 8
    return data if rem == 0 else data + (b"\x00" * (8 - rem))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _write_sidecar_metadata(target: Path, meta: ManifestMetadata, file_sha: str) -> None:
    sidecar = _sidecar_path(target)
    sidecar.write_text(
        json.dumps(
            {
                "schema_version": meta.schema_version,
                "assembly": meta.assembly,
                "num_loci": meta.num_loci,
                "chip_names": list(meta.chip_names),
                "chrom_counts": meta.chrom_counts,
                "content_sha256": meta.content_sha256,
                "file_sha256": file_sha,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _verify_artifact_sha256(
    target: Path,
    *,
    expected_sha256: str | None,
    verify_sha256: bool,
    log: StructuredLogger,
) -> dict[str, object] | None:
    sidecar = _sidecar_path(target)
    sidecar_data: dict[str, object] | None = None
    if sidecar.exists():
        sidecar_data = json.loads(sidecar.read_text(encoding="utf-8"))

    if not verify_sha256:
        return sidecar_data

    actual_file_sha = _sha256_file(target)
    expected_file_sha = expected_sha256
    if expected_file_sha is None and sidecar_data is not None:
        raw_sidecar_sha = sidecar_data.get("file_sha256")
        if isinstance(raw_sidecar_sha, str):
            expected_file_sha = raw_sidecar_sha

    if expected_file_sha is None:
        log.error("Missing expected SHA-256 digest for manifest verification", path=str(target))
        raise ManifestIntegrityError(
            f"Cannot verify SHA-256 for {target}: missing sidecar and expected_sha256"
        )
    if actual_file_sha != expected_file_sha:
        log.error(
            "Manifest SHA-256 verification failed",
            path=str(target),
            expected_sha256=expected_file_sha,
            actual_sha256=actual_file_sha,
        )
        raise ManifestIntegrityError(
            f"Manifest file SHA-256 mismatch for {target}: "
            f"expected {expected_file_sha}, got {actual_file_sha}"
        )
    return sidecar_data


def _sidecar_path(artifact_path: Path) -> Path:
    return Path(f"{artifact_path}.manifest.json")


def _import_polars() -> Any:
    try:
        return importlib.import_module("polars")
    except ModuleNotFoundError as exc:
        raise RuntimeError("polars is required for Parquet/DataFrame manifest operations") from exc


def _pack_manifest_buffer(
    loci: Sequence[CanonicalLocus],
    chip_names: tuple[str, ...],
) -> tuple[bytes, dict[str, int], dict[str, tuple[int, int]]]:
    """Serialize sorted CanonicalLocus rows into the aligned SoA binary buffer."""
    num_loci = len(loci)
    num_chips = len(chip_names)
    mask_row_bytes = (num_chips + 7) // 8 if num_chips > 0 else 0

    meta_payload = json.dumps(
        {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "assembly": ASSEMBLY,
            "chip_names": list(chip_names),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    meta_padded = _pad8_bytes(meta_payload)

    chrom_buf = bytearray(num_loci)
    bp_buf = bytearray(4 * num_loci)
    cm_buf = bytearray(8 * num_loci)
    af_buf = bytearray(4 * num_loci)
    mask_buf = bytearray(num_loci * mask_row_bytes)
    str_off_buf = bytearray(4 * (num_loci + 1))
    str_pool = bytearray()

    chrom_counts: dict[str, int] = {}
    chrom_slices: dict[str, tuple[int, int]] = {}
    current_chrom: str | None = None
    chrom_start = 0

    bp_mv = memoryview(bp_buf).cast("I")
    cm_mv = memoryview(cm_buf).cast("d")
    af_mv = memoryview(af_buf).cast("f")
    str_off_mv = memoryview(str_off_buf).cast("I")

    for idx, locus in enumerate(loci):
        if locus.locus_id != idx:
            raise ManifestValidationError(
                f"Expected contiguous locus_id {idx}, got {locus.locus_id}"
            )
        chrom_buf[idx] = locus.chrom_idx
        bp_mv[idx] = locus.bp_grch38
        cm_mv[idx] = locus.cm
        af_mv[idx] = math.nan if locus.af is None else locus.af

        if len(locus.chip_masks) != num_chips:
            raise ManifestValidationError(
                f"Locus {idx} chip_masks length {len(locus.chip_masks)} != {num_chips}"
            )
        row_base = idx * mask_row_bytes
        for chip_idx, probed in enumerate(locus.chip_masks):
            if probed:
                mask_buf[row_base + (chip_idx >> 3)] |= 1 << (chip_idx & 7)

        str_off_mv[idx] = len(str_pool)
        rsid_part = "" if locus.rsid is None else locus.rsid
        str_pool.extend(f"{locus.ref}\t{locus.alt}\t{rsid_part}".encode())

        if locus.chrom != current_chrom:
            if current_chrom is not None:
                chrom_slices[current_chrom] = (chrom_start, idx)
                chrom_counts[current_chrom] = idx - chrom_start
            current_chrom = locus.chrom
            chrom_start = idx

    if current_chrom is not None:
        chrom_slices[current_chrom] = (chrom_start, num_loci)
        chrom_counts[current_chrom] = num_loci - chrom_start

    if len(str_pool) > 4_294_967_295:
        raise ManifestValidationError("Manifest string pool exceeds uint32 addressable limit")
    str_off_mv[num_loci] = len(str_pool)

    # Release typed memoryviews before reading underlying buffers.
    bp_mv.release()
    cm_mv.release()
    af_mv.release()
    str_off_mv.release()

    chrom_padded = _pad8_bytes(bytes(chrom_buf))
    bp_padded = _pad8_bytes(bytes(bp_buf))
    cm_padded = bytes(cm_buf)
    af_padded = _pad8_bytes(bytes(af_buf))
    mask_padded = _pad8_bytes(bytes(mask_buf))
    str_off_padded = _pad8_bytes(bytes(str_off_buf))
    str_pool_padded = _pad8_bytes(bytes(str_pool))

    str_pool_offset = (
        _HEADER_SIZE
        + len(meta_padded)
        + len(chrom_padded)
        + len(bp_padded)
        + len(cm_padded)
        + len(af_padded)
        + len(mask_padded)
        + len(str_off_padded)
    )

    header = _HEADER_STRUCT.pack(
        _MAGIC,
        _VERSION_MAJOR,
        _VERSION_MINOR,
        num_loci,
        num_chips,
        mask_row_bytes,
        str_pool_offset,
        len(str_pool),
        len(meta_payload),
    )

    full_buffer = b"".join(
        [
            header,
            meta_padded,
            chrom_padded,
            bp_padded,
            cm_padded,
            af_padded,
            mask_padded,
            str_off_padded,
            str_pool_padded,
        ]
    )
    return full_buffer, chrom_counts, chrom_slices


class CanonicalManifest:
    """Deterministic GRCh38 biallelic union manifest with SHA-256 and mmap lookup."""

    def __init__(
        self,
        *,
        buffer: bytes | bytearray | mmap.mmap,
        file_handle: IO[bytes] | None = None,
        mmap_handle: mmap.mmap | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._buffer: bytes | bytearray | mmap.mmap | None = buffer
        self._file_handle = file_handle
        self._mmap_handle = mmap_handle
        self._logger = logger or StructuredLogger("genoformer.manifest.store")
        self._closed = False
        self._rsid_index: dict[str, tuple[int, ...]] | None = None

        self._root_view = memoryview(buffer)
        if len(self._root_view) < _HEADER_SIZE:
            self.close()
            raise ManifestValidationError("Manifest buffer smaller than binary header")

        (
            magic,
            major,
            minor,
            num_loci,
            num_chips,
            mask_row_bytes,
            str_pool_offset,
            str_pool_bytes,
            meta_bytes_len,
        ) = _HEADER_STRUCT.unpack_from(self._root_view, 0)

        if magic != _MAGIC:
            self.close()
            raise ManifestValidationError(f"Invalid manifest magic bytes: {magic!r}")
        if (major, minor) != (_VERSION_MAJOR, _VERSION_MINOR):
            self.close()
            raise ManifestValidationError(f"Unsupported manifest binary version: {major}.{minor}")

        meta_start = _HEADER_SIZE
        meta_end = meta_start + meta_bytes_len
        if meta_end > len(self._root_view):
            self.close()
            raise ManifestValidationError("Corrupted manifest metadata bounds")

        try:
            meta_obj = json.loads(bytes(self._root_view[meta_start:meta_end]).decode("utf-8"))
            if not isinstance(meta_obj, dict):
                raise TypeError("Manifest metadata header must be a JSON object")
            raw_chips = meta_obj["chip_names"]
            if not isinstance(raw_chips, list):
                raise TypeError("Manifest chip_names header must be a list")
            self.chip_names: tuple[str, ...] = tuple(normalize_chip_name(c) for c in raw_chips)
            self.schema_version: str = str(meta_obj["schema_version"])
            self.assembly: str = str(meta_obj["assembly"])
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            self.close()
            raise ManifestValidationError(f"Corrupted manifest metadata header: {exc}") from exc

        if len(self.chip_names) != num_chips:
            self.close()
            raise ManifestValidationError("Manifest chip count mismatch in header")
        self._chip_to_idx: dict[str, int] = {name: idx for idx, name in enumerate(self.chip_names)}
        self.num_loci: int = int(num_loci)
        self._mask_row_bytes: int = int(mask_row_bytes)

        cursor = _align8(meta_end)
        chrom_end = cursor + self.num_loci
        bp_start = _align8(chrom_end)
        bp_end = bp_start + 4 * self.num_loci
        cm_start = _align8(bp_end)
        cm_end = cm_start + 8 * self.num_loci
        af_start = _align8(cm_end)
        af_end = af_start + 4 * self.num_loci
        mask_start = _align8(af_end)
        mask_end = mask_start + self.num_loci * self._mask_row_bytes
        str_off_start = _align8(mask_end)
        str_off_end = str_off_start + 4 * (self.num_loci + 1)
        expected_pool_start = _align8(str_off_end)

        if str_pool_offset != expected_pool_start:
            self.close()
            raise ManifestValidationError("Corrupted manifest section offsets")
        if str_pool_offset + str_pool_bytes > len(self._root_view):
            self.close()
            raise ManifestValidationError("Corrupted manifest string pool bounds")

        self._chrom_view = self._root_view[cursor:chrom_end]
        self._bp_view = self._root_view[bp_start:bp_end].cast("I")
        self._cm_view = self._root_view[cm_start:cm_end].cast("d")
        self._af_view = self._root_view[af_start:af_end].cast("f")
        self._mask_view = self._root_view[mask_start:mask_end]
        self._str_off_view = self._root_view[str_off_start:str_off_end].cast("I")
        self._str_pool_view = self._root_view[str_pool_offset : str_pool_offset + str_pool_bytes]

        self._chrom_slices, self._chrom_counts = self._index_chromosomes()
        self.content_sha256: str = self.compute_content_sha256()

    def _index_chromosomes(self) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
        slices: dict[str, tuple[int, int]] = {}
        counts: dict[str, int] = {}
        if self.num_loci == 0:
            return slices, counts

        prev_chrom_idx = -1
        prev_bp = -1
        prev_cm = -1.0
        start_idx = 0

        for idx in range(self.num_loci):
            c_idx = int(self._chrom_view[idx])
            if c_idx >= len(CANONICAL_CHROMOSOMES):
                self.close()
                raise ManifestValidationError(f"Invalid chromosome index {c_idx} at locus {idx}")
            bp = int(self._bp_view[idx])
            cm = float(self._cm_view[idx])
            if not math.isfinite(cm) or cm < 0.0:
                self.close()
                raise ManifestValidationError(f"Invalid cM value {cm!r} at locus {idx}")

            if c_idx < prev_chrom_idx:
                self.close()
                raise ManifestValidationError(f"Non-monotonic chromosome order at locus {idx}")
            if c_idx != prev_chrom_idx:
                if prev_chrom_idx >= 0:
                    prev_name = CANONICAL_CHROMOSOMES[prev_chrom_idx]
                    slices[prev_name] = (start_idx, idx)
                    counts[prev_name] = idx - start_idx
                start_idx = idx
                prev_chrom_idx = c_idx
                prev_bp = bp
                prev_cm = cm
            else:
                if bp < prev_bp:
                    self.close()
                    raise ManifestValidationError(
                        f"Non-monotonic bp order on chrom {CANONICAL_CHROMOSOMES[c_idx]} at locus {idx}"
                    )
                if cm < prev_cm:
                    self.close()
                    raise ManifestValidationError(
                        f"Non-monotonic cM order on chrom {CANONICAL_CHROMOSOMES[c_idx]} at locus {idx}"
                    )
                prev_bp = bp
                prev_cm = cm

        last_name = CANONICAL_CHROMOSOMES[prev_chrom_idx]
        slices[last_name] = (start_idx, self.num_loci)
        counts[last_name] = self.num_loci - start_idx
        return slices, counts

    @classmethod
    def from_loci(
        cls,
        loci: Sequence[CanonicalLocus],
        *,
        chip_names: Sequence[str],
        logger: StructuredLogger | None = None,
    ) -> CanonicalManifest:
        """Construct an in-memory CanonicalManifest from sorted CanonicalLocus items."""
        norm_chips = tuple(normalize_chip_name(c) for c in chip_names)
        if len(set(norm_chips)) != len(norm_chips):
            raise ManifestValidationError(f"Duplicate chip names in {chip_names!r}")
        buf, _, _ = _pack_manifest_buffer(loci, norm_chips)
        return cls(buffer=buf, logger=logger)

    def __len__(self) -> int:
        return self.num_loci

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Release any memory-mapped views and open file handles."""
        if self._closed:
            return
        self._closed = True
        for view_name in (
            "_chrom_view",
            "_bp_view",
            "_cm_view",
            "_af_view",
            "_mask_view",
            "_str_off_view",
            "_str_pool_view",
            "_root_view",
        ):
            view = getattr(self, view_name, None)
            if isinstance(view, memoryview):
                view.release()
                setattr(self, view_name, None)
        if self._mmap_handle is not None:
            self._mmap_handle.close()
            self._mmap_handle = None
        if self._file_handle is not None:
            self._file_handle.close()
            self._file_handle = None
        self._buffer = None

    def _ensure_open(self) -> None:
        if self._closed:
            raise ManifestValidationError("CanonicalManifest has been closed")

    def compute_content_sha256(self) -> str:
        """Compute deterministic SHA-256 digest over the canonical binary payload."""
        self._ensure_open()
        digest = hashlib.sha256()
        digest.update(self._root_view)
        return digest.hexdigest()

    def verify_integrity(self, expected_sha256: str | None = None) -> str:
        """Verify live manifest content SHA-256 against stored and optional expected digests."""
        actual = self.compute_content_sha256()
        if actual != self.content_sha256:
            raise ManifestIntegrityError(
                f"Manifest content SHA-256 changed: expected {self.content_sha256}, got {actual}"
            )
        if expected_sha256 is not None and actual != expected_sha256:
            raise ManifestIntegrityError(
                f"Manifest SHA-256 mismatch: expected {expected_sha256}, got {actual}"
            )
        return actual

    def metadata(self, *, file_sha256: str | None = None) -> ManifestMetadata:
        """Return immutable metadata summary for this manifest."""
        self._ensure_open()
        return ManifestMetadata(
            schema_version=self.schema_version,
            assembly=self.assembly,
            num_loci=self.num_loci,
            chip_names=self.chip_names,
            chrom_counts=dict(self._chrom_counts),
            content_sha256=self.content_sha256,
            file_sha256=file_sha256,
        )

    def chrom_slice(self, chrom: str) -> tuple[int, int]:
        """Return the half-open [start, end) locus index range for a chromosome."""
        self._ensure_open()
        norm_chrom = normalize_chromosome(chrom)
        return self._chrom_slices.get(norm_chrom, (0, 0))

    def _decode_strings(self, locus_id: int) -> tuple[str, str, str | None]:
        start = int(self._str_off_view[locus_id])
        end = int(self._str_off_view[locus_id + 1])
        raw = bytes(self._str_pool_view[start:end]).decode("utf-8")
        ref, alt, rsid_raw = raw.split("\t")
        return ref, alt, (rsid_raw if rsid_raw else None)

    def _decode_masks(self, locus_id: int) -> tuple[bool, ...]:
        if not self.chip_names:
            return ()
        row_base = locus_id * self._mask_row_bytes
        return tuple(
            bool(self._mask_view[row_base + (chip_idx >> 3)] & (1 << (chip_idx & 7)))
            for chip_idx in range(len(self.chip_names))
        )

    def lookup_by_index(self, locus_id: int) -> CanonicalLocus:
        """Return the CanonicalLocus at 0-based canonical locus_id."""
        self._ensure_open()
        if locus_id < 0 or locus_id >= self.num_loci:
            raise IndexError(f"locus_id {locus_id} out of range [0, {self.num_loci})")
        chrom_idx = int(self._chrom_view[locus_id])
        bp = int(self._bp_view[locus_id])
        cm = float(self._cm_view[locus_id])
        af_raw = float(self._af_view[locus_id])
        af: float | None = None if math.isnan(af_raw) else af_raw
        ref, alt, rsid = self._decode_strings(locus_id)
        masks = self._decode_masks(locus_id)
        return CanonicalLocus(
            locus_id=locus_id,
            chrom=CANONICAL_CHROMOSOMES[chrom_idx],
            chrom_idx=chrom_idx,
            bp_grch38=bp,
            cm=cm,
            ref=ref,
            alt=alt,
            rsid=rsid,
            af=af,
            chip_masks=masks,
        )

    def lookup_by_position(self, chrom: str, bp_grch38: int) -> list[CanonicalLocus]:
        """Binary-search all canonical loci at exact (chrom, bp_grch38)."""
        self._ensure_open()
        bp = validate_bp(bp_grch38)
        lo, hi = self.chrom_slice(chrom)
        if lo == hi:
            return []
        bp_seq = cast(Sequence[int], self._bp_view)
        left = bisect_left(bp_seq, bp, lo, hi)
        if left >= hi or int(self._bp_view[left]) != bp:
            return []
        right = bisect_right(bp_seq, bp, left, hi)
        return [self.lookup_by_index(idx) for idx in range(left, right)]

    def lookup_variant(
        self, chrom: str, bp_grch38: int, ref: str, alt: str
    ) -> CanonicalLocus | None:
        """Binary-search an exact canonical biallelic variant by (chrom, bp_grch38, ref, alt)."""
        norm_ref = normalize_allele(ref, field_name="ref")
        norm_alt = normalize_allele(alt, field_name="alt")
        for candidate in self.lookup_by_position(chrom, bp_grch38):
            if candidate.ref == norm_ref and candidate.alt == norm_alt:
                return candidate
        return None

    def lookup_range(self, chrom: str, start_bp: int, end_bp: int) -> list[CanonicalLocus]:
        """Binary-search all canonical loci on chrom with start_bp <= bp_grch38 <= end_bp."""
        self._ensure_open()
        start = validate_bp(start_bp)
        end = validate_bp(end_bp)
        if end < start:
            raise ManifestValidationError(f"Invalid range [{start_bp}, {end_bp}]: end < start")
        lo, hi = self.chrom_slice(chrom)
        if lo == hi:
            return []
        bp_seq = cast(Sequence[int], self._bp_view)
        left = bisect_left(bp_seq, start, lo, hi)
        right = bisect_right(bp_seq, end, left, hi)
        return [self.lookup_by_index(idx) for idx in range(left, right)]

    def _build_rsid_index(self) -> dict[str, tuple[int, ...]]:
        grouped: dict[str, list[int]] = {}
        for idx in range(self.num_loci):
            _, _, rsid = self._decode_strings(idx)
            if rsid is not None:
                grouped.setdefault(rsid, []).append(idx)
        return {key: tuple(indices) for key, indices in grouped.items()}

    def lookup_by_rsid(self, rsid: str) -> list[CanonicalLocus]:
        """Lookup canonical loci matching an rsID via lazy-built hash index."""
        self._ensure_open()
        norm = normalize_rsid(rsid)
        if norm is None:
            return []
        if self._rsid_index is None:
            self._rsid_index = self._build_rsid_index()
        indices = self._rsid_index.get(norm, ())
        return [self.lookup_by_index(idx) for idx in indices]

    def has_chip_probe(self, locus_id: int, chip_name: str) -> bool:
        """Return whether locus_id is probed on the given vendor chip."""
        self._ensure_open()
        if locus_id < 0 or locus_id >= self.num_loci:
            raise IndexError(f"locus_id {locus_id} out of range [0, {self.num_loci})")
        norm_chip = normalize_chip_name(chip_name)
        chip_idx = self._chip_to_idx.get(norm_chip)
        if chip_idx is None:
            raise ManifestValidationError(f"Unknown chip mask {chip_name!r}")
        byte_val = self._mask_view[locus_id * self._mask_row_bytes + (chip_idx >> 3)]
        return bool(byte_val & (1 << (chip_idx & 7)))

    def chip_mask(self, chip_name: str) -> list[bool]:
        """Return the full boolean probe mask across all canonical loci for one chip."""
        self._ensure_open()
        norm_chip = normalize_chip_name(chip_name)
        chip_idx = self._chip_to_idx.get(norm_chip)
        if chip_idx is None:
            raise ManifestValidationError(f"Unknown chip mask {chip_name!r}")
        byte_offset = chip_idx >> 3
        bit_mask = 1 << (chip_idx & 7)
        stride = self._mask_row_bytes
        return [
            bool(self._mask_view[idx * stride + byte_offset] & bit_mask)
            for idx in range(self.num_loci)
        ]

    def chip_probe_count(self, chip_name: str) -> int:
        """Count how many canonical loci are active on the named chip."""
        return sum(self.chip_mask(chip_name))

    def save_binary(self, path: Path) -> ManifestMetadata:
        """Persist the manifest as a deterministic mmap-ready .gmf file and SHA-256 sidecar."""
        self._ensure_open()
        target = validate_nonempty_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = bytes(self._root_view)
        target.write_bytes(raw_bytes)
        file_sha = hashlib.sha256(raw_bytes).hexdigest()

        meta = self.metadata(file_sha256=file_sha)
        _write_sidecar_metadata(target, meta, file_sha)
        self._logger.info(
            "Saved binary canonical manifest",
            path=str(target),
            num_loci=meta.num_loci,
            content_sha256=meta.content_sha256,
        )
        return meta

    @classmethod
    def load_mmap(
        cls,
        path: Path,
        *,
        expected_sha256: str | None = None,
        verify_sha256: bool = True,
        max_bytes: int = MAX_INPUT_FILE_BYTES,
        logger: StructuredLogger | None = None,
    ) -> CanonicalManifest:
        """Memory-map a binary .gmf manifest after SHA-256 integrity verification."""
        log = logger or StructuredLogger("genoformer.manifest.store")
        target = validate_input_file(path, max_bytes=max_bytes)
        sidecar_data = _verify_artifact_sha256(
            target,
            expected_sha256=expected_sha256,
            verify_sha256=verify_sha256,
            log=log,
        )

        file_size = target.stat().st_size
        if file_size < _HEADER_SIZE:
            raise ManifestValidationError(f"Manifest file too small: {target}")

        handle = target.open("rb")
        try:
            mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            handle.close()
            raise

        try:
            manifest = cls(buffer=mm, file_handle=handle, mmap_handle=mm, logger=log)
        except Exception:
            mm.close()
            handle.close()
            raise

        if verify_sha256 and sidecar_data is not None:
            expected_content_sha = sidecar_data.get("content_sha256")
            if (
                isinstance(expected_content_sha, str)
                and manifest.content_sha256 != expected_content_sha
            ):
                manifest.close()
                raise ManifestIntegrityError(
                    f"Manifest content SHA-256 mismatch: expected {expected_content_sha}, "
                    f"got {manifest.content_sha256}"
                )

        log.info(
            "Loaded memory-mapped canonical manifest",
            path=str(target),
            num_loci=manifest.num_loci,
            content_sha256=manifest.content_sha256,
        )
        return manifest

    def to_polars(self) -> Any:
        """Convert this manifest to a typed Polars DataFrame with CHIP_MASK columns."""
        self._ensure_open()
        pl = _import_polars()

        loci = [self.lookup_by_index(idx) for idx in range(self.num_loci)]
        data: dict[str, object] = {
            "locus_id": pl.Series("locus_id", [loc.locus_id for loc in loci], dtype=pl.UInt32),
            "chrom": pl.Series("chrom", [loc.chrom for loc in loci], dtype=pl.String),
            "chrom_idx": pl.Series("chrom_idx", [loc.chrom_idx for loc in loci], dtype=pl.UInt8),
            "bp_grch38": pl.Series("bp_grch38", [loc.bp_grch38 for loc in loci], dtype=pl.UInt32),
            "cm": pl.Series("cm", [loc.cm for loc in loci], dtype=pl.Float64),
            "ref": pl.Series("ref", [loc.ref for loc in loci], dtype=pl.String),
            "alt": pl.Series("alt", [loc.alt for loc in loci], dtype=pl.String),
            "rsid": pl.Series("rsid", [loc.rsid for loc in loci], dtype=pl.String),
            "af": pl.Series("af", [loc.af for loc in loci], dtype=pl.Float32),
        }
        for chip_idx, chip_name in enumerate(self.chip_names):
            col_name = chip_mask_column(chip_name)
            data[col_name] = pl.Series(
                col_name,
                [loc.chip_masks[chip_idx] for loc in loci],
                dtype=pl.Boolean,
            )
        return pl.DataFrame(data)

    def save_parquet(self, path: Path) -> ManifestMetadata:
        """Persist the manifest as a Parquet file with a SHA-256 verification sidecar."""
        self._ensure_open()
        target = validate_nonempty_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame = self.to_polars()
        frame.write_parquet(target)
        file_sha = _sha256_file(target)

        meta = self.metadata(file_sha256=file_sha)
        _write_sidecar_metadata(target, meta, file_sha)
        self._logger.info(
            "Saved Parquet canonical manifest",
            path=str(target),
            num_loci=meta.num_loci,
            file_sha256=file_sha,
        )
        return meta

    @classmethod
    def load_parquet(
        cls,
        path: Path,
        *,
        expected_sha256: str | None = None,
        verify_sha256: bool = True,
        max_bytes: int = MAX_INPUT_FILE_BYTES,
        logger: StructuredLogger | None = None,
    ) -> CanonicalManifest:
        """Load a Parquet manifest via Polars and verify SHA-256 integrity."""
        log = logger or StructuredLogger("genoformer.manifest.store")
        target = validate_input_file(path, max_bytes=max_bytes)
        pl = _import_polars()

        sidecar_data = _verify_artifact_sha256(
            target,
            expected_sha256=expected_sha256,
            verify_sha256=verify_sha256,
            log=log,
        )

        frame = pl.read_parquet(target)
        mask_cols = [col for col in frame.columns if col.startswith("mask_")]
        chip_names = tuple(col.removeprefix("mask_") for col in mask_cols)

        loci: list[CanonicalLocus] = []
        for idx, row in enumerate(frame.iter_rows(named=True)):
            chrom = normalize_chromosome(str(row["chrom"]))
            chrom_idx = CHROMOSOME_TO_INDEX[chrom]
            bp = validate_bp(int(row["bp_grch38"]))
            cm = validate_cm(float(row["cm"]))
            ref = normalize_allele(str(row["ref"]), field_name="ref")
            alt = normalize_allele(str(row["alt"]), field_name="alt")
            if ref == alt:
                raise ManifestValidationError(
                    f"Biallelic Parquet locus at {chrom}:{bp} must have ref != alt (got {ref}/{alt})"
                )
            rsid = normalize_rsid(row["rsid"])
            raw_af = row["af"]
            af: float | None = None if raw_af is None else validate_af(float(raw_af))
            masks = tuple(bool(row[col]) for col in mask_cols)
            loci.append(
                CanonicalLocus(
                    locus_id=idx,
                    chrom=chrom,
                    chrom_idx=chrom_idx,
                    bp_grch38=bp,
                    cm=cm,
                    ref=ref,
                    alt=alt,
                    rsid=rsid,
                    af=af,
                    chip_masks=masks,
                )
            )

        manifest = cls.from_loci(loci, chip_names=chip_names, logger=log)
        if verify_sha256 and sidecar_data is not None:
            expected_content_sha = sidecar_data.get("content_sha256")
            if isinstance(expected_content_sha, str):
                manifest.verify_integrity(expected_content_sha)
        return manifest
