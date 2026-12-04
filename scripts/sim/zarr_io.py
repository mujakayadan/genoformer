"""Pure-Python Zarr v3 directory store writer and SHA-256 manifest utilities."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

ZARR_SCHEMA_VERSION = "1.0"

ZarrDType = Literal["uint8", "int32", "int64", "float32"]

_STRUCT_FORMATS: dict[ZarrDType, tuple[str, int | float]] = {
    "uint8": ("B", 0),
    "int32": ("<i", 0),
    "int64": ("<q", 0),
    "float32": ("<f", 0.0),
}


def _product(values: Sequence[int]) -> int:
    """Compute the integer product of dimension sizes."""
    total = 1
    for val in values:
        total *= val
    return total


def _iter_chunk_coords(grid_shape: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Return row-major chunk coordinates for an N-dimensional chunk grid."""
    if not grid_shape:
        return [()]
    coords: list[tuple[int, ...]] = [()]
    for dim_count in grid_shape:
        if dim_count <= 0:
            return []
        coords = [(*prefix, idx) for prefix in coords for idx in range(dim_count)]
    return coords


def _chunk_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Compute C-order flat element strides for each dimension."""
    strides: list[int] = [1] * len(shape)
    running = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = running
        running *= shape[axis]
    return tuple(strides)


def _encode_chunk_bytes(
    data: Sequence[int | float],
    shape: tuple[int, ...],
    chunk_shape: tuple[int, ...],
    chunk_coord: tuple[int, ...],
    data_type: ZarrDType,
    data_strides: tuple[int, ...],
) -> bytes:
    """Pack one fixed-size Zarr v3 chunk in C-contiguous little-endian order."""
    fmt_char, fill_val = _STRUCT_FORMATS[data_type]
    total_chunk_elems = _product(chunk_shape)
    chunk_values: list[int | float] = [fill_val] * total_chunk_elems
    chunk_strides = _chunk_strides(chunk_shape)

    starts = [coord * cdim for coord, cdim in zip(chunk_coord, chunk_shape, strict=True)]
    limits = [
        min(dim - start, cdim) for dim, start, cdim in zip(shape, starts, chunk_shape, strict=True)
    ]

    if all(limit > 0 for limit in limits):
        ndim = len(shape)
        if ndim == 1:
            s0 = starts[0]
            l0 = limits[0]
            chunk_values[:l0] = data[s0 : s0 + l0]
        elif ndim == 2:
            s0, s1 = starts
            l0, l1 = limits
            d_stride0 = data_strides[0]
            c_stride0 = chunk_strides[0]
            for i0 in range(l0):
                src_base = (s0 + i0) * d_stride0 + s1
                dst_base = i0 * c_stride0
                chunk_values[dst_base : dst_base + l1] = data[src_base : src_base + l1]
        elif ndim == 3:
            s0, s1, s2 = starts
            l0, l1, l2 = limits
            d_stride0, d_stride1, _ = data_strides
            c_stride0, c_stride1, _ = chunk_strides
            for i0 in range(l0):
                src_i0 = (s0 + i0) * d_stride0
                dst_i0 = i0 * c_stride0
                for i1 in range(l1):
                    src_base = src_i0 + (s1 + i1) * d_stride1 + s2
                    dst_base = dst_i0 + i1 * c_stride1
                    chunk_values[dst_base : dst_base + l2] = data[src_base : src_base + l2]
        else:
            raise ValueError(f"Unsupported array rank {ndim}; expected 1D, 2D, or 3D")

    if data_type == "uint8":
        return bytes(int(v) & 0xFF for v in chunk_values)
    packer = struct.Struct(f"<{total_chunk_elems}{fmt_char[-1]}")
    return packer.pack(*chunk_values)


def write_zarr_v3_group(group_dir: Path, attributes: Mapping[str, object]) -> None:
    """Create or update a Zarr v3 group directory with zarr.json metadata."""
    group_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": dict(attributes),
    }
    (group_dir / "zarr.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_zarr_v3_array(
    array_dir: Path,
    data: Sequence[int | float],
    shape: tuple[int, ...],
    data_type: ZarrDType,
    chunk_shape: tuple[int, ...],
    attributes: Mapping[str, object] | None = None,
) -> None:
    """Write a Zarr v3 regular-grid gzip-compressed array to a directory store."""
    if len(shape) != len(chunk_shape):
        raise ValueError("shape and chunk_shape must have identical rank")
    if any(dim < 0 for dim in shape):
        raise ValueError("shape dimensions must be non-negative")
    if any(cdim <= 0 for cdim in chunk_shape):
        raise ValueError("chunk_shape dimensions must be positive")
    expected_elems = _product(shape)
    if len(data) != expected_elems:
        raise ValueError(f"Expected {expected_elems} elements for shape {shape}, got {len(data)}")

    array_dir.mkdir(parents=True, exist_ok=True)
    _, fill_value = _STRUCT_FORMATS[data_type]
    bytes_codec: dict[str, object] = (
        {"name": "bytes"}
        if data_type == "uint8"
        else {"name": "bytes", "configuration": {"endian": "little"}}
    )
    metadata = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(shape),
        "data_type": data_type,
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": list(chunk_shape)},
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"},
        },
        "fill_value": fill_value,
        "codecs": [
            bytes_codec,
            {"name": "gzip", "configuration": {"level": 5}},
        ],
        "attributes": {} if attributes is None else dict(attributes),
    }
    (array_dir / "zarr.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if expected_elems == 0:
        return

    grid_shape = tuple(math.ceil(dim / cdim) for dim, cdim in zip(shape, chunk_shape, strict=True))
    data_strides = _chunk_strides(shape)
    for coord in _iter_chunk_coords(grid_shape):
        raw = _encode_chunk_bytes(data, shape, chunk_shape, coord, data_type, data_strides)
        compressed = gzip.compress(raw, compresslevel=5, mtime=0)
        chunk_path = array_dir / "c" / Path(*(str(idx) for idx in coord))
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path.write_bytes(compressed)


def _sha256_file(path: Path) -> tuple[str, int]:
    """Compute SHA-256 hex digest and byte size for a file."""
    digest = hashlib.sha256()
    size_bytes = 0
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
            size_bytes += len(chunk)
    return digest.hexdigest(), size_bytes


def write_sha256_manifest(cohort_dir: Path, shard_names: Sequence[str]) -> Path:
    """Compute deterministic SHA-256 digests for all files inside Zarr shards."""
    shards_payload: dict[str, dict[str, object]] = {}
    for shard_name in sorted(shard_names):
        shard_path = cohort_dir / shard_name
        if not shard_path.is_dir():
            raise FileNotFoundError(f"Expected shard directory missing: {shard_path}")
        files_payload: dict[str, dict[str, object]] = {}
        file_paths = sorted(
            (p for p in shard_path.rglob("*") if p.is_file()),
            key=lambda p: p.relative_to(shard_path).as_posix(),
        )
        for file_path in file_paths:
            rel_key = file_path.relative_to(shard_path).as_posix()
            sha_hex, size_bytes = _sha256_file(file_path)
            files_payload[rel_key] = {
                "sha256": sha_hex,
                "size_bytes": size_bytes,
            }
        shards_payload[shard_name] = {"files": files_payload}

    manifest_path = cohort_dir / "manifest.json"
    manifest = {
        "genoformer_zarr_schema": ZARR_SCHEMA_VERSION,
        "hash_algorithm": "sha256",
        "shards": shards_payload,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def verify_sha256_manifest(cohort_dir: Path) -> bool:
    """Verify every shard file matches its recorded SHA-256 digest and size."""
    manifest_path = cohort_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {cohort_dir}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("genoformer_zarr_schema") != ZARR_SCHEMA_VERSION:
        raise ValueError(f"Unsupported manifest schema: {payload.get('genoformer_zarr_schema')!r}")
    if payload.get("hash_algorithm") != "sha256":
        raise ValueError(f"Unsupported hash algorithm: {payload.get('hash_algorithm')!r}")

    shards = payload.get("shards")
    if not isinstance(shards, dict):
        raise ValueError("Manifest 'shards' entry must be an object")

    for shard_name, shard_entry in shards.items():
        shard_path = cohort_dir / str(shard_name)
        if not shard_path.is_dir():
            raise FileNotFoundError(f"Missing shard directory: {shard_path}")
        files = shard_entry.get("files") if isinstance(shard_entry, dict) else None
        if not isinstance(files, dict):
            raise ValueError(f"Invalid files map for shard {shard_name}")
        for rel_path, entry in files.items():
            file_path = shard_path / str(rel_path)
            if not file_path.is_file():
                raise FileNotFoundError(f"Missing shard file: {file_path}")
            actual_sha, actual_size = _sha256_file(file_path)
            if actual_sha != entry.get("sha256") or actual_size != entry.get("size_bytes"):
                raise ValueError(f"SHA-256 checksum mismatch for {shard_name}/{rel_path}")
    return True
