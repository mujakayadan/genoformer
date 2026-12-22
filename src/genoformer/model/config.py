"""Pydantic configuration schemas for Genoformer model components."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from genoformer.data.tokens import STATE_VOCAB_SIZE
from genoformer.tokenizer.vocab import CANONICAL_CHROMS, AlleleCode


class GenoformerModelConfig(BaseModel):
    """Validated hyperparameter configuration for the Genoformer backbone and embeddings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vocab_size: int = Field(default=STATE_VOCAB_SIZE, ge=1)
    n_alleles: int = Field(default=len(AlleleCode), ge=len(AlleleCode))
    n_chromosomes: int = Field(default=len(CANONICAL_CHROMS), ge=1)
    d_model: int = Field(default=256, gt=0)
    n_heads: int = Field(default=8, gt=0)
    n_local_layers: int = Field(default=6, ge=1)
    n_global_layers: int = Field(default=2, ge=0)
    window_size: int = Field(default=512, ge=1)
    block_size: int | None = Field(default=None, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    attention_dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    mlp_ratio: float = Field(default=4.0, gt=0.0)
    coord_num_frequencies: int = Field(default=16, ge=1)
    rel_bias_hidden_dim: int = Field(default=32, gt=0)
    max_log_bp_scale: float = Field(default=20.0, gt=0.0)
    max_cm_scale: float = Field(default=5.0, gt=0.0)
    max_bp_length: int = Field(default=250_000_000, gt=0)
    layer_norm_eps: float = Field(default=1e-5, gt=0.0)
    n_ancestry_pops: int = Field(default=5, ge=2)
    ibd_dim: int = Field(default=128, gt=0)
    n_covariates: int = Field(default=0, ge=0)
    use_natten: bool = True

    @model_validator(mode="after")
    def _validate_head_divisibility(self) -> GenoformerModelConfig:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        return self

    @property
    def head_dim(self) -> int:
        """Return per-head embedding dimension."""
        return self.d_model // self.n_heads

    @property
    def mlp_hidden_dim(self) -> int:
        """Return feed-forward hidden dimension derived from mlp_ratio."""
        return max(1, round(self.d_model * self.mlp_ratio))
