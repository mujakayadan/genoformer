"""Chunked Zarr v3 directory store reader and SHA-256 manifest verifier."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_ZARR_SCHEMA = "1.0"

_DTYPE_SPECS: dict[str, tuple[str, int]] = {
    "uint8": ("B", 1),
    "int32": ("<i", 4),
    "int64": ("<q", 8),
    "float32": ("<f", 4),
}


def _product(values: Sequence[int]) -> int:
    """Return integer product of shape dimensions."""
    total = 1
    for value in values:
        total *= value
    return total


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return C-contiguous element strides for a shape tuple."""
    result = [1] * len(shape)
    running = 1
    for axis in range(len(shape) - 1, -1, -1):
        result[axis] = running
        running *= shape[axis]
    return tuple(result)


def _decode_chunk_bytes(
    raw: bytes,
    data_type: str,
    endian: str,
    n_elements: int,
) -> list[int] | list[float]:
    """Decode raw chunk bytes into a flat typed list."""
    fmt_char, itemsize = _DTYPE_SPECS[data_type]
    expected_bytes = n_elements * itemsize
    if len(raw) != expected_bytes:
        raise ValueError(f"Corrupt Zarr chunk: expected {expected_bytes} bytes, found {len(raw)}")
    if data_type == "uint8":
        return list(raw)
    prefix = ">" if endian == "big" else "<"
    unpacker = struct.Struct(f"{prefix}{n_elements}{fmt_char[-1]}")
    return list(unpacker.unpack(raw))


@dataclass(frozen=True, slots=True)
class ZarrV3Array:
    """Chunk-streaming reader for a Zarr v3 regular-grid directory array."""

    path: Path
    shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    data_type: str
    fill_value: int | float
    separator: str
    use_gzip: bool
    endian: str
    attributes: dict[str, object]

    @classmethod
    def open(cls, array_dir: Path) -> ZarrV3Array:
        """Load and validate Zarr v3 array metadata from zarr.json."""
        meta_path = array_dir / "zarr.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing Zarr v3 array metadata: {meta_path}")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Malformed Zarr v3 array metadata JSON in {meta_path}") from exc
        if (
            not isinstance(meta, dict)
            or meta.get("zarr_format") != 3
            or meta.get("node_type") != "array"
        ):
            raise ValueError(f"Invalid Zarr v3 array metadata in {meta_path}")

        data_type = str(meta.get("data_type"))
        if data_type not in _DTYPE_SPECS:
            raise ValueError(f"Unsupported Zarr data_type {data_type!r} in {meta_path}")

        try:
            shape = tuple(int(dim) for dim in meta["shape"])
            chunk_grid = meta["chunk_grid"]
            if not isinstance(chunk_grid, dict) or chunk_grid.get("name") != "regular":
                raise ValueError(f"Unsupported chunk_grid in {meta_path}")
            chunk_shape = tuple(int(dim) for dim in chunk_grid["configuration"]["chunk_shape"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid shape or chunk_grid in {meta_path}") from exc

        if (
            len(shape) != len(chunk_shape)
            or any(d < 0 for d in shape)
            or any(c <= 0 for c in chunk_shape)
        ):
            raise ValueError(f"Invalid shape {shape} or chunk_shape {chunk_shape} in {meta_path}")

        encoding = meta.get("chunk_key_encoding", {"name": "default", "configuration": {}})
        if not isinstance(encoding, dict) or encoding.get("name") != "default":
            raise ValueError(f"Unsupported chunk_key_encoding in {meta_path}")
        enc_cfg = encoding.get("configuration", {})
        separator = str(enc_cfg.get("separator", "/") if isinstance(enc_cfg, dict) else "/")

        use_gzip = False
        endian = "little"
        codecs = meta.get("codecs", [])
        if not isinstance(codecs, list):
            raise ValueError(f"Invalid codecs list in {meta_path}")
        for codec in codecs:
            if not isinstance(codec, dict):
                raise ValueError(f"Invalid codec entry in {meta_path}")
            name = codec.get("name")
            cfg = codec.get("configuration", {})
            if name == "bytes":
                endian = str(cfg.get("endian", "little") if isinstance(cfg, dict) else "little")
            elif name == "gzip":
                use_gzip = True
            else:
                raise ValueError(f"Unsupported Zarr v3 codec {name!r} in {meta_path}")

        raw_fill = meta.get("fill_value", 0)
        try:
            fill_value: int | float = float(raw_fill) if data_type == "float32" else int(raw_fill)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid fill_value {raw_fill!r} in {meta_path}") from exc
        if isinstance(fill_value, float) and not math.isfinite(fill_value):
            raise ValueError(f"Non-finite fill_value in {meta_path}")

        raw_attrs = meta.get("attributes", {})
        attrs = dict(raw_attrs) if isinstance(raw_attrs, dict) else {}
        return cls(
            path=array_dir,
            shape=shape,
            chunk_shape=chunk_shape,
            data_type=data_type,
            fill_value=fill_value,
            separator=separator,
            use_gzip=use_gzip,
            endian=endian,
            attributes=attrs,
        )

    def _read_chunk(self, coord: tuple[int, ...]) -> list[int] | list[float]:
        """Read and decompress a single chunk, returning fill values when uninitialized."""
        chunk_elems = _product(self.chunk_shape)
        if not coord:
            chunk_file = self.path / "c"
        elif self.separator == "/":
            chunk_file = self.path / "c" / Path(*(str(idx) for idx in coord))
        else:
            chunk_file = self.path / ("c" + self.separator + self.separator.join(map(str, coord)))

        if not chunk_file.is_file():
            return [self.fill_value] * chunk_elems  # type: ignore[return-value] - homogeneous fill list matches runtime data_type

        payload = chunk_file.read_bytes()
        if self.use_gzip:
            try:
                payload = gzip.decompress(payload)
            except (EOFError, OSError, ValueError) as exc:
                raise ValueError(f"Corrupt gzip Zarr chunk: {chunk_file}") from exc
        return _decode_chunk_bytes(payload, self.data_type, self.endian, chunk_elems)

    def read_all(self) -> list[int] | list[float]:
        """Read the full array into a flat row-major list."""
        if not self.shape or _product(self.shape) == 0:
            return []
        return self.read_axis0_slice(0, self.shape[0])

    def read_axis0_slice(self, start: int, stop: int) -> list[int] | list[float]:
        """Stream rows [start, stop) along axis 0 by reading only overlapping chunks."""
        if not self.shape:
            raise ValueError("Cannot slice a 0-dimensional array")
        if start < 0 or stop > self.shape[0] or start > stop:
            raise IndexError(f"Slice [{start}:{stop}] out of bounds for shape {self.shape}")
        if start == stop or _product(self.shape) == 0:
            return []

        slice_shape = (stop - start, *self.shape[1:])
        total_out = _product(slice_shape)
        output: list[int | float] = [self.fill_value] * total_out
        out_strides = _strides(slice_shape)
        chunk_strides = _strides(self.chunk_shape)

        c0_start = start // self.chunk_shape[0]
        c0_end = math.ceil(stop / self.chunk_shape[0])
        tail_grid = tuple(
            math.ceil(dim / cdim)
            for dim, cdim in zip(self.shape[1:], self.chunk_shape[1:], strict=True)
        )

        tail_coords: list[tuple[int, ...]] = [()]
        for dim_chunks in tail_grid:
            tail_coords = [(*prefix, idx) for prefix in tail_coords for idx in range(dim_chunks)]

        ndim = len(self.shape)
        for c0 in range(c0_start, c0_end):
            row_base = c0 * self.chunk_shape[0]
            local_r0 = max(start, row_base) - row_base
            local_r1 = min(stop, row_base + self.chunk_shape[0], self.shape[0]) - row_base
            for tail in tail_coords:
                coord = (c0, *tail)
                chunk_data = self._read_chunk(coord)
                if ndim == 1:
                    out_start = row_base + local_r0 - start
                    length = local_r1 - local_r0
                    output[out_start : out_start + length] = chunk_data[local_r0:local_r1]
                elif ndim == 2:
                    c1 = tail[0]
                    col_base = c1 * self.chunk_shape[1]
                    col_len = min(self.chunk_shape[1], self.shape[1] - col_base)
                    for r_idx in range(local_r0, local_r1):
                        out_row = row_base + r_idx - start
                        src_pos = r_idx * chunk_strides[0]
                        dst_pos = out_row * out_strides[0] + col_base
                        output[dst_pos : dst_pos + col_len] = chunk_data[
                            src_pos : src_pos + col_len
                        ]
                elif ndim == 3:
                    c1, c2 = tail
                    col1_base = c1 * self.chunk_shape[1]
                    col1_len = min(self.chunk_shape[1], self.shape[1] - col1_base)
                    col2_base = c2 * self.chunk_shape[2]
                    col2_len = min(self.chunk_shape[2], self.shape[2] - col2_base)
                    for r_idx in range(local_r0, local_r1):
                        out_row = row_base + r_idx - start
                        for j_idx in range(col1_len):
                            src_pos = r_idx * chunk_strides[0] + j_idx * chunk_strides[1]
                            dst_pos = (
                                out_row * out_strides[0]
                                + (col1_base + j_idx) * out_strides[1]
                                + col2_base
                            )
                            output[dst_pos : dst_pos + col2_len] = chunk_data[
                                src_pos : src_pos + col2_len
                            ]
                else:
                    raise ValueError(f"Unsupported Zarr array rank {ndim}")
        return output  # type: ignore[return-value] - element types match self.data_type


@dataclass(frozen=True, slots=True)
class ZarrV3Group:
    """Reader for a Zarr v3 directory group."""

    path: Path
    attributes: dict[str, object]

    @classmethod
    def open(cls, group_dir: Path) -> ZarrV3Group:
        """Open a Zarr v3 group directory and validate zarr.json."""
        meta_path = group_dir / "zarr.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing Zarr v3 group metadata: {meta_path}")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Malformed Zarr v3 group metadata JSON in {meta_path}") from exc
        if (
            not isinstance(meta, dict)
            or meta.get("zarr_format") != 3
            or meta.get("node_type") != "group"
        ):
            raise ValueError(f"Invalid Zarr v3 group metadata in {meta_path}")
        raw_attrs = meta.get("attributes", {})
        attrs = dict(raw_attrs) if isinstance(raw_attrs, dict) else {}
        return cls(path=group_dir, attributes=attrs)

    def open_array(self, name: str) -> ZarrV3Array:
        """Open a child Zarr v3 array by relative name."""
        return ZarrV3Array.open(self.path / name)

    def open_group(self, name: str) -> ZarrV3Group:
        """Open a child Zarr v3 subgroup by relative name."""
        return ZarrV3Group.open(self.path / name)

    def has_child(self, name: str) -> bool:
        """Return True when a child group or array exists under this group."""
        return (self.path / name / "zarr.json").is_file()


def verify_cohort_manifest(cohort_dir: Path) -> bool:
    """Verify SHA-256 checksums for every shard file listed in manifest.json."""
    manifest_path = cohort_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {cohort_dir}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Malformed manifest.json in {cohort_dir}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Manifest root must be a JSON object")
    if payload.get("genoformer_zarr_schema") != SUPPORTED_ZARR_SCHEMA:
        raise ValueError(f"Unsupported manifest schema: {payload.get('genoformer_zarr_schema')!r}")
    if payload.get("hash_algorithm") != "sha256":
        raise ValueError(f"Unsupported hash algorithm: {payload.get('hash_algorithm')!r}")
    shards = payload.get("shards")
    if not isinstance(shards, dict):
        raise ValueError("Manifest 'shards' entry must be a mapping")

    for shard_name, shard_entry in shards.items():
        shard_path = cohort_dir / str(shard_name)
        if not shard_path.is_dir():
            raise FileNotFoundError(f"Missing shard directory: {shard_path}")
        files = shard_entry.get("files") if isinstance(shard_entry, dict) else None
        if not isinstance(files, dict):
            raise ValueError(f"Invalid files map for shard {shard_name}")
        for rel_path, entry in files.items():
            resolved = (shard_path / str(rel_path)).resolve()
            if not resolved.is_relative_to(shard_path.resolve()):
                raise ValueError(f"Manifest path traversal detected: {rel_path}")
            if not resolved.is_file():
                raise FileNotFoundError(f"Missing shard file: {resolved}")
            digest = hashlib.sha256()
            size_bytes = 0
            with resolved.open("rb") as handle:
                while chunk := handle.read(65536):
                    digest.update(chunk)
                    size_bytes += len(chunk)
            if digest.hexdigest() != entry.get("sha256") or size_bytes != entry.get("size_bytes"):
                raise ValueError(f"SHA-256 checksum mismatch for {shard_name}/{rel_path}")
    return True
