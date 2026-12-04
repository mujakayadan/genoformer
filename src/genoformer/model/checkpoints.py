"""Safe safetensors model checkpointing with JSON metadata and SHA-256 verification."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from genoformer.logger import StructuredLogger

CHECKPOINT_SCHEMA_VERSION: Final[str] = "1.0"
CHECKPOINT_FORMAT: Final[str] = "safetensors"
WEIGHTS_FILENAME: Final[str] = "model.safetensors"
METADATA_FILENAME: Final[str] = "metadata.json"
MANIFEST_FILENAME: Final[str] = "manifest.json"
_HASH_CHUNK_BYTES: Final[int] = 1024 * 1024
_FORBIDDEN_CHECKPOINT_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".pt", ".pth", ".pkl", ".pickle", ".bin", ".ckpt"}
)


class CheckpointIntegrityError(ValueError):
    """Raised when checkpoint format, manifest, or SHA-256 verification fails."""


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    """Verified checkpoint tensors, metadata, and manifest payload."""

    tensors: dict[str, torch.Tensor]
    metadata: dict[str, object]
    manifest: dict[str, object]
    checkpoint_dir: Path


def _validate_checkpoint_dir(path: Path | str) -> Path:
    """Validate a checkpoint directory path and reject unsafe pickle-style filenames."""
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise CheckpointIntegrityError("Checkpoint path must be non-empty and free of null bytes")
    candidate = Path(raw)
    if candidate.suffix.lower() in _FORBIDDEN_CHECKPOINT_SUFFIXES:
        raise CheckpointIntegrityError(
            f"Unsupported checkpoint suffix {candidate.suffix!r}; "
            "only safetensors checkpoint directories are permitted"
        )
    return candidate


def _sha256_and_size(path: Path) -> tuple[str, int]:
    """Compute SHA-256 hex digest and byte length of a file."""
    digest = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


def _prepare_state_dict(
    target: nn.Module | Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Extract detached contiguous CPU tensors without sharing storage pointers."""
    raw_state = target.state_dict() if isinstance(target, nn.Module) else dict(target)
    if not raw_state:
        raise ValueError("Cannot save an empty checkpoint state dictionary")

    seen_ptrs: set[tuple[int, int]] = set()
    tensors: dict[str, torch.Tensor] = {}
    for name, tensor in raw_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Checkpoint entry {name!r} must be a torch.Tensor")
        detached = tensor.detach().cpu().contiguous()
        ptr_key = (detached.data_ptr(), detached.numel())
        if ptr_key in seen_ptrs:
            detached = detached.clone()
        else:
            seen_ptrs.add(ptr_key)
        tensors[name] = detached
    return tensors


def save_checkpoint(
    target: nn.Module | Mapping[str, torch.Tensor],
    checkpoint_dir: Path | str,
    *,
    step: int | None = None,
    epoch: int | None = None,
    config: Mapping[str, object] | None = None,
    extra_metadata: Mapping[str, object] | None = None,
    logger: StructuredLogger | None = None,
) -> Path:
    """Save model weights strictly as safetensors with JSON metadata and SHA-256 manifest."""
    log = logger if logger is not None else StructuredLogger("genoformer.checkpoints")
    target_dir = _validate_checkpoint_dir(checkpoint_dir)
    if target_dir.exists() and not target_dir.is_dir():
        raise CheckpointIntegrityError(
            f"Checkpoint target exists and is not a directory: {target_dir}"
        )
    target_dir.mkdir(parents=True, exist_ok=True)

    tensors = _prepare_state_dict(target)
    weights_path = target_dir / WEIGHTS_FILENAME
    metadata_path = target_dir / METADATA_FILENAME
    manifest_path = target_dir / MANIFEST_FILENAME

    safetensors_header_meta: dict[str, str] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "format": CHECKPOINT_FORMAT,
    }
    if step is not None:
        safetensors_header_meta["step"] = str(step)
    if epoch is not None:
        safetensors_header_meta["epoch"] = str(epoch)

    save_file(tensors, str(weights_path), metadata=safetensors_header_meta)

    tensor_index = {
        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        for name, tensor in sorted(tensors.items())
    }
    metadata_payload: dict[str, object] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "format": CHECKPOINT_FORMAT,
        "created_at": datetime.now(UTC).isoformat(),
        "step": step,
        "epoch": epoch,
        "config": dict(config) if config is not None else None,
        "extra": dict(extra_metadata) if extra_metadata is not None else {},
        "tensors": tensor_index,
    }
    metadata_path.write_text(
        json.dumps(metadata_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    weights_sha, weights_size = _sha256_and_size(weights_path)
    meta_sha, meta_size = _sha256_and_size(metadata_path)
    manifest_payload: dict[str, object] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "format": CHECKPOINT_FORMAT,
        "hash_algorithm": "sha256",
        "files": {
            WEIGHTS_FILENAME: {"sha256": weights_sha, "size_bytes": weights_size},
            METADATA_FILENAME: {"sha256": meta_sha, "size_bytes": meta_size},
        },
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    log.info(
        "Saved safetensors checkpoint",
        checkpoint_dir=str(target_dir),
        tensor_count=len(tensors),
        weights_sha256=weights_sha,
        step=step,
    )
    return target_dir


def verify_checkpoint_manifest(
    checkpoint_dir: Path | str,
    *,
    logger: StructuredLogger | None = None,
) -> dict[str, object]:
    """Verify checkpoint directory structure and SHA-256 digests before weight loading."""
    log = logger if logger is not None else StructuredLogger("genoformer.checkpoints")
    target_dir = _validate_checkpoint_dir(checkpoint_dir)
    if not target_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {target_dir}")
    if not target_dir.is_dir():
        raise CheckpointIntegrityError(f"Checkpoint path must be a directory: {target_dir}")

    manifest_path = target_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise CheckpointIntegrityError(f"Missing {MANIFEST_FILENAME} in {target_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CheckpointIntegrityError(f"Malformed {MANIFEST_FILENAME} in {target_dir}") from exc

    if not isinstance(manifest, dict):
        raise CheckpointIntegrityError("Checkpoint manifest root must be a JSON object")
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointIntegrityError(
            f"Unsupported checkpoint schema version: {manifest.get('schema_version')!r}"
        )
    if manifest.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointIntegrityError(f"Unsupported checkpoint format: {manifest.get('format')!r}")
    if manifest.get("hash_algorithm") != "sha256":
        raise CheckpointIntegrityError(
            f"Unsupported checkpoint hash algorithm: {manifest.get('hash_algorithm')!r}"
        )

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise CheckpointIntegrityError("Checkpoint manifest 'files' must be a JSON object")
    if WEIGHTS_FILENAME not in files or METADATA_FILENAME not in files:
        raise CheckpointIntegrityError(
            f"Checkpoint manifest must cover both {WEIGHTS_FILENAME} and {METADATA_FILENAME}"
        )

    root_resolved = target_dir.resolve()
    for rel_name, entry in files.items():
        if not isinstance(rel_name, str) or not rel_name or "\x00" in rel_name:
            raise CheckpointIntegrityError("Invalid filename entry in checkpoint manifest")
        if Path(rel_name).is_absolute():
            raise CheckpointIntegrityError(f"Absolute path forbidden in manifest: {rel_name}")
        resolved = (target_dir / rel_name).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise CheckpointIntegrityError(f"Manifest path traversal detected: {rel_name}")
        if not resolved.is_file():
            raise CheckpointIntegrityError(f"Missing checkpoint artifact: {rel_name}")
        if not isinstance(entry, dict):
            raise CheckpointIntegrityError(f"Invalid manifest entry for {rel_name}")

        expected_sha = entry.get("sha256")
        expected_size = entry.get("size_bytes")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise CheckpointIntegrityError(f"Invalid sha256 digest in manifest for {rel_name}")
        if not isinstance(expected_size, int) or expected_size < 0:
            raise CheckpointIntegrityError(f"Invalid size_bytes in manifest for {rel_name}")

        actual_sha, actual_size = _sha256_and_size(resolved)
        if not hmac.compare_digest(actual_sha, expected_sha) or actual_size != expected_size:
            log.error(
                "Checkpoint SHA-256 verification failed",
                checkpoint_dir=str(target_dir),
                artifact=rel_name,
                expected_sha256=expected_sha,
                actual_sha256=actual_sha,
                expected_size=expected_size,
                actual_size=actual_size,
            )
            raise CheckpointIntegrityError(
                f"SHA-256 checksum or size mismatch for checkpoint artifact {rel_name!r}"
            )

    return manifest


def load_checkpoint(
    checkpoint_dir: Path | str,
    *,
    model: nn.Module | None = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
    verify_sha256: bool = True,
    logger: StructuredLogger | None = None,
) -> LoadedCheckpoint:
    """Verify and load a safetensors checkpoint without any pickle deserialization."""
    log = logger if logger is not None else StructuredLogger("genoformer.checkpoints")
    target_dir = _validate_checkpoint_dir(checkpoint_dir)

    if verify_sha256:
        manifest = verify_checkpoint_manifest(target_dir, logger=log)
    else:
        manifest_path = target_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise CheckpointIntegrityError(f"Missing {MANIFEST_FILENAME} in {target_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise CheckpointIntegrityError("Checkpoint manifest root must be a JSON object")

    metadata_path = target_dir / METADATA_FILENAME
    weights_path = target_dir / WEIGHTS_FILENAME
    if not metadata_path.is_file() or not weights_path.is_file():
        raise CheckpointIntegrityError(
            f"Incomplete checkpoint in {target_dir}: missing weights or metadata"
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CheckpointIntegrityError(f"Malformed {METADATA_FILENAME} in {target_dir}") from exc
    if not isinstance(metadata, dict):
        raise CheckpointIntegrityError("Checkpoint metadata root must be a JSON object")

    device_str = str(device)
    tensors = load_file(str(weights_path), device=device_str)

    if model is not None:
        model.load_state_dict(tensors, strict=strict)

    log.info(
        "Loaded verified safetensors checkpoint",
        checkpoint_dir=str(target_dir),
        tensor_count=len(tensors),
        device=device_str,
        verified_sha256=verify_sha256,
    )
    return LoadedCheckpoint(
        tensors=tensors,
        metadata=metadata,
        manifest=manifest,
        checkpoint_dir=target_dir,
    )
