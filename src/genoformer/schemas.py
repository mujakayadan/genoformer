"""Pydantic boundary schemas for Genoformer CLI commands and API payloads."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

VendorFormat = Literal["auto", "23andme", "ancestrydna", "ftdna", "vcf"]
ChallengeArm = Literal[
    "all", "imputation", "phasing", "global-ancestry", "lai", "cross-chip-ibd", "prs"
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _validate_nonempty_path(value: Path) -> Path:
    """Reject empty paths and null-byte path injections at CLI boundaries."""
    raw = str(value)
    if not raw.strip() or "\x00" in raw:
        raise ValueError("path must be non-empty and free of null bytes")
    return value


class TokenizeConfig(_StrictModel):
    """Input validation schema for cross-chip SNP tokenization."""

    input_path: Path
    output_path: Path
    manifest_path: Path | None = None
    vendor: VendorFormat = "auto"
    sample_id: str | None = None
    dry_run: bool = False

    @field_validator("input_path", "output_path")
    @classmethod
    def _check_paths(cls, value: Path) -> Path:
        return _validate_nonempty_path(value)

    @field_validator("manifest_path")
    @classmethod
    def _check_optional_manifest(cls, value: Path | None) -> Path | None:
        return None if value is None else _validate_nonempty_path(value)


class TrainConfig(_StrictModel):
    """Configuration boundary for Phase 1/2 foundation pretraining."""

    config_path: Path
    gpus: int = Field(default=1, ge=1, le=64)
    dry_run: bool = False

    @field_validator("config_path")
    @classmethod
    def _check_config_path(cls, value: Path) -> Path:
        return _validate_nonempty_path(value)


class PredictConfig(_StrictModel):
    """Configuration boundary for single-genome multi-task inference."""

    input_path: Path
    checkpoint_path: Path
    manifest_path: Path | None = None
    output_dir: Path = Path("predictions")
    sample_id: str = "SAMPLE_0"
    vendor: VendorFormat = "auto"
    ibd_search: bool = False
    qdrant_url: str | None = None
    ibd_index_path: Path | None = None
    top_k: int = Field(default=10, ge=1, le=1000)
    dry_run: bool = False

    @field_validator("input_path", "checkpoint_path", "output_dir")
    @classmethod
    def _check_paths(cls, value: Path) -> Path:
        return _validate_nonempty_path(value)

    @field_validator("manifest_path", "ibd_index_path")
    @classmethod
    def _check_optional_paths(cls, value: Path | None) -> Path | None:
        return None if value is None else _validate_nonempty_path(value)


class IbdSearchConfig(_StrictModel):
    """Configuration boundary for pairwise IBD vector search."""

    query_path: Path
    checkpoint_path: Path | None = None
    manifest_path: Path | None = None
    index_path: Path | None = None
    qdrant_url: str | None = None
    sample_id: str = "QUERY_0"
    top_k: int = Field(default=10, ge=1, le=1000)
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)
    dry_run: bool = False

    @field_validator("query_path")
    @classmethod
    def _check_query_path(cls, value: Path) -> Path:
        return _validate_nonempty_path(value)

    @field_validator("checkpoint_path", "manifest_path", "index_path")
    @classmethod
    def _check_optional_paths(cls, value: Path | None) -> Path | None:
        return None if value is None else _validate_nonempty_path(value)


class BenchConfig(_StrictModel):
    """Configuration boundary for Challenge Arm benchmark execution."""

    arm: ChallengeArm = "all"
    checkpoint_path: Path
    cohort_dir: Path | None = None
    output_dir: Path | None = None
    seed: int = Field(default=42, ge=0)
    n_samples: int = Field(default=256, ge=2)
    n_loci: int = Field(default=256, ge=16)
    dry_run: bool = False

    @field_validator("checkpoint_path")
    @classmethod
    def _check_checkpoint_path(cls, value: Path) -> Path:
        return _validate_nonempty_path(value)

    @field_validator("cohort_dir", "output_dir")
    @classmethod
    def _check_optional_paths(cls, value: Path | None) -> Path | None:
        return None if value is None else _validate_nonempty_path(value)


class CommandResponse(_StrictModel):
    """Structured stdout payload returned by CLI subcommands."""

    command: str
    status: Literal["ok", "ready"]
    config: dict[str, object]
    result: dict[str, object] | None = None
