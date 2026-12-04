"""Zarr v3 shard opening and SHA-256 manifest verification utilities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import zarr

SUPPORTED_ZARR_SCHEMA = "1.0"


def is_remote_uri(location: Path | str) -> bool:
    """Return True when a shard or cohort location uses a remote URI scheme."""
    text = str(location)
    return "://" in text and not text.startswith("file://")


def open_zarr_group(
    location: Path | str,
    *,
    storage_options: Mapping[str, object] | None = None,
) -> zarr.Group:
    """Open a Zarr v3 group from local disk or remote object storage."""
    target = str(location)
    if not target.strip() or "\x00" in target:
        raise ValueError("Zarr location must be non-empty and free of null bytes")
    if not is_remote_uri(location):
        local_path = Path(location)
        if not local_path.exists():
            raise FileNotFoundError(f"Zarr path does not exist: {local_path}")
        if not (local_path / "zarr.json").is_file():
            raise FileNotFoundError(f"Missing Zarr v3 group metadata: {local_path / 'zarr.json'}")
    opts = None if storage_options is None else dict(storage_options)
    try:
        group = zarr.open_group(target, mode="r", storage_options=opts)
    except Exception as exc:
        raise ValueError(f"Failed to open Zarr v3 group at {target}") from exc
    if group.metadata.zarr_format != 3:
        raise ValueError(f"Expected Zarr format 3 at {target}, got {group.metadata.zarr_format!r}")
    return group


def open_cohort_shard(
    location: Path | str,
    *,
    storage_options: Mapping[str, object] | None = None,
) -> zarr.Group:
    """Open a Zarr v3 cohort shard and validate `genoformer_zarr_schema = "1.0"`."""
    group = open_zarr_group(location, storage_options=storage_options)
    schema = group.attrs.get("genoformer_zarr_schema")
    if schema != SUPPORTED_ZARR_SCHEMA:
        raise ValueError(
            f"Shard {location} has schema {schema!r}; expected {SUPPORTED_ZARR_SCHEMA!r}"
        )
    return group


def open_zarr_array(group: zarr.Group, name: str) -> zarr.Array:
    """Open a child Zarr array by relative path and validate its type."""
    if name not in group:
        raise FileNotFoundError(f"Missing Zarr array {name!r}")
    node = group[name]
    if not isinstance(node, zarr.Array):
        raise ValueError(f"Expected Zarr array at {name!r}, found {type(node).__name__}")
    return node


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

    cohort_root = cohort_dir.resolve()
    for shard_name, shard_entry in shards.items():
        shard_path = (cohort_dir / str(shard_name)).resolve()
        if not shard_path.is_relative_to(cohort_root):
            raise ValueError(f"Manifest shard path traversal detected: {shard_name}")
        if not shard_path.is_dir():
            raise FileNotFoundError(f"Missing shard directory: {shard_path}")
        files = shard_entry.get("files") if isinstance(shard_entry, dict) else None
        if not isinstance(files, dict):
            raise ValueError(f"Invalid files map for shard {shard_name}")
        for rel_path, entry in files.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid manifest entry for {shard_name}/{rel_path}")
            resolved = (shard_path / str(rel_path)).resolve()
            if not resolved.is_relative_to(shard_path):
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


def read_group_subarray(group: zarr.Group, sub_path: str) -> zarr.Group | None:
    """Return a child Zarr subgroup if present, otherwise None."""
    if sub_path not in group:
        return None
    node = group[sub_path]
    if not isinstance(node, zarr.Group):
        raise ValueError(f"Expected Zarr group at {sub_path!r}, found {type(node).__name__}")
    return node
