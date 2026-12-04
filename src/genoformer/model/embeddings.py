"""Factorized SNP embeddings and continuous (delta_log_bp, delta_cm) relative attention bias."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from genoformer.data.tokens import STATE_VOCAB_SIZE
from genoformer.logger import StructuredLogger
from genoformer.model.config import GenoformerModelConfig
from genoformer.tokenizer.vocab import (
    CANONICAL_CHROMS,
    STATE_VOCAB,
    AlleleCode,
    GRCh38_CHROM_LENGTHS,
)

# Canonical length table indexed by 1-based chrom ID (0 reserved for padding/unknown).
_CHROM_LENGTH_LIST: tuple[int, ...] = tuple(
    GRCh38_CHROM_LENGTHS[chrom] for chrom in CANONICAL_CHROMS
)
_MAX_CANONICAL_BP: int = max(_CHROM_LENGTH_LIST)

# Vectorized lookup mapping both AlleleCode (0..4) and ASCII codes ('A','C','G','T','I','D') to 0..4.
_ALLELE_LUT_VALUES: list[int] = [-1] * 256
for _code in range(len(AlleleCode)):
    _ALLELE_LUT_VALUES[_code] = _code
_ALLELE_LUT_VALUES[ord("A")] = int(AlleleCode.A)
_ALLELE_LUT_VALUES[ord("C")] = int(AlleleCode.C)
_ALLELE_LUT_VALUES[ord("G")] = int(AlleleCode.G)
_ALLELE_LUT_VALUES[ord("T")] = int(AlleleCode.T)
_ALLELE_LUT_VALUES[ord("I")] = int(AlleleCode.INDEL)
_ALLELE_LUT_VALUES[ord("D")] = int(AlleleCode.INDEL)


def _check_non_empty_2d(tensor: Tensor, name: str) -> tuple[int, int]:
    """Validate that tensor is 2D (B, L) with B >= 1 and L >= 1."""
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D (B, L), got shape {tuple(tensor.shape)}")
    batch_size, seq_len = tensor.shape
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(tensor.shape)}")
    return int(batch_size), int(seq_len)


def _check_integer_dtype(tensor: Tensor, name: str) -> None:
    """Reject floating-point or boolean tensors where discrete IDs are expected."""
    if tensor.is_floating_point() or tensor.dtype == torch.bool:
        raise ValueError(f"{name} must have an integer dtype, got {tensor.dtype}")


def normalize_bp_tensor(
    chrom_ids: Tensor,
    positions_bp: Tensor,
    *,
    default_chrom_length: int = _MAX_CANONICAL_BP,
) -> Tensor:
    """Normalize integer GRCh38 physical positions into [0.0, 1.0] per chromosome ID."""
    if chrom_ids.shape != positions_bp.shape:
        raise ValueError(
            f"chrom_ids shape {tuple(chrom_ids.shape)} != positions_bp shape {tuple(positions_bp.shape)}"
        )
    if default_chrom_length <= 0:
        raise ValueError(f"default_chrom_length must be > 0, got {default_chrom_length}")
    _check_integer_dtype(chrom_ids, "chrom_ids")
    _check_integer_dtype(positions_bp, "positions_bp")

    max_chrom = len(_CHROM_LENGTH_LIST)
    chrom_long = chrom_ids.to(dtype=torch.long)
    if bool(((chrom_long < 0) | (chrom_long > max_chrom)).any()):
        raise ValueError(f"chrom_ids must be in [0, {max_chrom}]")
    if bool((positions_bp < 0).any()):
        raise ValueError("positions_bp must be non-negative")

    lengths = torch.tensor(
        [default_chrom_length, *_CHROM_LENGTH_LIST],
        dtype=torch.float32,
        device=positions_bp.device,
    )
    denom = lengths[chrom_long]
    norm = positions_bp.to(dtype=torch.float32) / denom
    return norm.clamp(0.0, 1.0)


def encode_allele_tensor(alleles: Tensor, *, lut: Tensor | None = None) -> Tensor:
    """Canonicalize AlleleCode (0..4) or ASCII uint8 allele tensors into int64 codes in [0, 4]."""
    _check_integer_dtype(alleles, "alleles")
    alleles_long = alleles.to(dtype=torch.long)
    if bool(((alleles_long < 0) | (alleles_long >= 256)).any()):
        raise ValueError("alleles must contain values in [0, 255]")
    lookup = (
        torch.tensor(_ALLELE_LUT_VALUES, dtype=torch.long, device=alleles.device)
        if lut is None
        else lut
    )
    encoded = lookup[alleles_long]
    if bool((encoded < 0).any()):
        raise ValueError("alleles contains unrecognized allele codes")
    return encoded


class _SinusoidalCoordinateEncoder(nn.Module):
    """Multi-scale Fourier feature encoder projecting scalar coordinates to d_model."""

    freqs: Tensor

    def __init__(
        self,
        d_model: int,
        num_frequencies: int,
        *,
        min_freq: float,
        max_freq: float,
        input_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_scale = input_scale
        freqs = torch.exp(
            torch.linspace(
                math.log(min_freq),
                math.log(max_freq),
                steps=num_frequencies,
                dtype=torch.float32,
            )
        )
        self.register_buffer("freqs", freqs, persistent=False)
        in_features = 1 + 2 * num_frequencies
        self.proj = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, values: Tensor) -> Tensor:
        """Encode scalar coordinate tensor of shape (B, L) into (B, L, d_model)."""
        scaled = values.to(dtype=torch.float32)
        phases = scaled.unsqueeze(-1) * self.freqs
        features = torch.cat(
            (
                (scaled * self.input_scale).unsqueeze(-1),
                torch.sin(phases),
                torch.cos(phases),
            ),
            dim=-1,
        )
        target_dtype = next(self.proj.parameters()).dtype
        return self.proj(features.to(dtype=target_dtype))


class FactorizedSNPEmbedding(nn.Module):
    """Factorized locus + state embedding decoupling genomic coordinates from discrete genotype states."""

    allele_lut: Tensor

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        logger: StructuredLogger | None = None,
    ) -> None:
        super().__init__()
        if len(STATE_VOCAB) != STATE_VOCAB_SIZE:
            raise ValueError(
                f"STATE_VOCAB length ({len(STATE_VOCAB)}) != STATE_VOCAB_SIZE ({STATE_VOCAB_SIZE})"
            )

        self.config = config
        self.logger = logger or StructuredLogger("genoformer.model.embeddings")

        self.state_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.chrom_embedding = nn.Embedding(config.n_chromosomes + 1, config.d_model)
        self.bp_encoder = _SinusoidalCoordinateEncoder(
            config.d_model,
            config.coord_num_frequencies,
            min_freq=math.pi,
            max_freq=math.pi * (2.0 ** max(config.coord_num_frequencies - 1, 0)),
        )
        self.cm_encoder = _SinusoidalCoordinateEncoder(
            config.d_model,
            config.coord_num_frequencies,
            min_freq=0.01,
            max_freq=100.0,
            input_scale=1.0 / config.max_cm_scale,
        )
        self.ref_embedding = nn.Embedding(config.n_alleles, config.d_model)
        self.alt_embedding = nn.Embedding(config.n_alleles, config.d_model)
        self.allele_proj = nn.Linear(config.d_model * 2, config.d_model)
        self.norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

        self.register_buffer(
            "allele_lut",
            torch.tensor(_ALLELE_LUT_VALUES, dtype=torch.long),
            persistent=False,
        )

        self.logger.info(
            "Initialized FactorizedSNPEmbedding",
            d_model=config.d_model,
            vocab_size=config.vocab_size,
            n_chromosomes=config.n_chromosomes,
            n_alleles=config.n_alleles,
        )

    def _fail(self, message: str, **fields: object) -> ValueError:
        self.logger.error(message, **fields)
        return ValueError(message)

    def forward(
        self,
        states: Tensor,
        chrom_ids: Tensor,
        norm_bp: Tensor,
        positions_cm: Tensor,
        ref_alleles: Tensor,
        alt_alleles: Tensor,
    ) -> Tensor:
        """Embed factorized locus coordinates, alleles, and discrete genotype/mask states into (B, L, d_model)."""
        expected_shape = _check_non_empty_2d(states, "states")
        for tensor, name in (
            (chrom_ids, "chrom_ids"),
            (norm_bp, "norm_bp"),
            (positions_cm, "positions_cm"),
            (ref_alleles, "ref_alleles"),
            (alt_alleles, "alt_alleles"),
        ):
            if tuple(tensor.shape) != expected_shape:
                raise self._fail(
                    f"{name} shape {tuple(tensor.shape)} does not match states shape {expected_shape}",
                    field=name,
                )

        _check_integer_dtype(states, "states")
        _check_integer_dtype(chrom_ids, "chrom_ids")

        states_long = states.to(dtype=torch.long)
        if bool(((states_long < 0) | (states_long >= self.config.vocab_size)).any()):
            raise self._fail(
                f"states must be in [0, {self.config.vocab_size})",
                vocab_size=self.config.vocab_size,
            )

        chrom_long = chrom_ids.to(dtype=torch.long)
        if bool(((chrom_long < 0) | (chrom_long > self.config.n_chromosomes)).any()):
            raise self._fail(
                f"chrom_ids must be in [0, {self.config.n_chromosomes}]",
                n_chromosomes=self.config.n_chromosomes,
            )

        if not bool(torch.isfinite(norm_bp).all()):
            raise self._fail("norm_bp contains non-finite values")
        if bool(((norm_bp < 0.0) | (norm_bp > 1.0)).any()):
            raise self._fail("norm_bp values must lie in [0.0, 1.0]")

        if not bool(torch.isfinite(positions_cm).all()):
            raise self._fail("positions_cm contains non-finite values")
        if bool((positions_cm < 0.0).any()):
            raise self._fail("positions_cm values must be >= 0.0")

        ref_codes = encode_allele_tensor(ref_alleles, lut=self.allele_lut)
        alt_codes = encode_allele_tensor(alt_alleles, lut=self.allele_lut)

        state_vec = self.state_embedding(states_long)
        chrom_vec = self.chrom_embedding(chrom_long)
        bp_vec = self.bp_encoder(norm_bp)
        cm_vec = self.cm_encoder(positions_cm)
        allele_pair = torch.cat(
            (self.ref_embedding(ref_codes), self.alt_embedding(alt_codes)),
            dim=-1,
        )
        allele_vec = self.allele_proj(allele_pair)

        combined = state_vec + chrom_vec + bp_vec + cm_vec + allele_vec
        return self.dropout(self.norm(combined))


class ContinuousGenomicRelativeBias(nn.Module):
    """Learned per-head relative attention bias over continuous (delta_log_bp, delta_cm) distances."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        logger: StructuredLogger | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.max_log_bp_scale = config.max_log_bp_scale
        self.max_cm_scale = config.max_cm_scale
        self.logger = logger or StructuredLogger("genoformer.model.embeddings")

        # 5 features: signed/abs scaled delta_log_bp, signed/abs scaled delta_cm, same_chrom indicator.
        self.mlp = nn.Sequential(
            nn.Linear(5, config.rel_bias_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.rel_bias_hidden_dim, config.n_heads),
        )
        self.cross_chrom_bias = nn.Parameter(torch.full((config.n_heads,), -2.0))

        self.logger.info(
            "Initialized ContinuousGenomicRelativeBias",
            n_heads=config.n_heads,
            hidden_dim=config.rel_bias_hidden_dim,
        )

    def bias_from_log_deltas(
        self,
        delta_log_bp: Tensor,
        delta_cm: Tensor,
        *,
        same_chrom: Tensor | None = None,
    ) -> Tensor:
        """Compute bias of shape (*batch, n_heads, Q, K) from precomputed (delta_log_bp, delta_cm)."""
        if delta_log_bp.shape != delta_cm.shape:
            raise ValueError(
                f"delta_log_bp shape {tuple(delta_log_bp.shape)} != delta_cm shape {tuple(delta_cm.shape)}"
            )
        if delta_log_bp.ndim < 2 or delta_log_bp.numel() == 0:
            raise ValueError(
                f"delta_log_bp must be non-empty with ndim >= 2 (*batch, Q, K), got {tuple(delta_log_bp.shape)}"
            )
        if not bool(torch.isfinite(delta_log_bp).all()) or not bool(torch.isfinite(delta_cm).all()):
            raise ValueError("delta_log_bp and delta_cm must contain only finite values")

        log_bp_f = delta_log_bp.to(dtype=torch.float32)
        cm_f = delta_cm.to(dtype=torch.float32)

        if same_chrom is None:
            same_chrom_f = torch.ones_like(log_bp_f)
        else:
            if same_chrom.shape != delta_log_bp.shape:
                raise ValueError(
                    f"same_chrom shape {tuple(same_chrom.shape)} != delta_log_bp shape {tuple(delta_log_bp.shape)}"
                )
            same_chrom_f = same_chrom.to(dtype=torch.float32)

        features = torch.stack(
            (
                log_bp_f / self.max_log_bp_scale,
                log_bp_f.abs() / self.max_log_bp_scale,
                cm_f / self.max_cm_scale,
                cm_f.abs() / self.max_cm_scale,
                same_chrom_f,
            ),
            dim=-1,
        )
        target_dtype = next(self.mlp.parameters()).dtype
        bias = self.mlp(features.to(dtype=target_dtype))
        if same_chrom is not None:
            bias = (
                bias
                + (1.0 - same_chrom_f).to(dtype=bias.dtype).unsqueeze(-1) * self.cross_chrom_bias
            )
        return bias.movedim(-1, -3)

    def bias_from_deltas(
        self,
        delta_bp: Tensor,
        delta_cm: Tensor,
        *,
        same_chrom: Tensor | None = None,
    ) -> Tensor:
        """Compute bias of shape (*batch, n_heads, Q, K) from raw signed (delta_bp, delta_cm)."""
        if delta_bp.shape != delta_cm.shape:
            raise ValueError(
                f"delta_bp shape {tuple(delta_bp.shape)} != delta_cm shape {tuple(delta_cm.shape)}"
            )
        delta_bp_f = delta_bp.to(dtype=torch.float32)
        if not bool(torch.isfinite(delta_bp_f).all()):
            raise ValueError("delta_bp must contain only finite values")
        delta_log_bp = torch.sign(delta_bp_f) * torch.log1p(delta_bp_f.abs())
        return self.bias_from_log_deltas(delta_log_bp, delta_cm, same_chrom=same_chrom)

    def forward(
        self,
        positions_bp: Tensor,
        positions_cm: Tensor,
        key_positions_bp: Tensor | None = None,
        key_positions_cm: Tensor | None = None,
        chrom_ids: Tensor | None = None,
        key_chrom_ids: Tensor | None = None,
    ) -> Tensor:
        """Compute pairwise (*batch, n_heads, Q, K) relative bias from query and key coordinates."""
        if (key_positions_bp is None) != (key_positions_cm is None):
            raise ValueError(
                "key_positions_bp and key_positions_cm must both be provided or both be None"
            )
        k_bp = positions_bp if key_positions_bp is None else key_positions_bp
        k_cm = positions_cm if key_positions_cm is None else key_positions_cm

        if positions_bp.ndim < 1 or positions_bp.numel() == 0:
            raise ValueError(
                f"positions_bp must be non-empty, got shape {tuple(positions_bp.shape)}"
            )
        if positions_bp.shape != positions_cm.shape:
            raise ValueError(
                f"positions_bp shape {tuple(positions_bp.shape)} != positions_cm shape {tuple(positions_cm.shape)}"
            )
        if k_bp.shape != k_cm.shape or k_bp.numel() == 0:
            raise ValueError(
                f"key positions must be non-empty and match, got {tuple(k_bp.shape)} vs {tuple(k_cm.shape)}"
            )
        if positions_bp.shape[:-1] != k_bp.shape[:-1]:
            raise ValueError(
                f"Query batch shape {tuple(positions_bp.shape[:-1])} != key batch shape {tuple(k_bp.shape[:-1])}"
            )

        if not bool(torch.isfinite(positions_bp).all()) or not bool(torch.isfinite(k_bp).all()):
            raise ValueError("positions_bp must contain only finite values")
        if not bool(torch.isfinite(positions_cm).all()) or not bool(torch.isfinite(k_cm).all()):
            raise ValueError("positions_cm must contain only finite values")

        same_chrom: Tensor | None = None
        if chrom_ids is None and key_chrom_ids is not None:
            raise ValueError("key_chrom_ids cannot be provided when chrom_ids is None")
        if chrom_ids is not None:
            if chrom_ids.shape != positions_bp.shape:
                raise ValueError(
                    f"chrom_ids shape {tuple(chrom_ids.shape)} != positions_bp shape {tuple(positions_bp.shape)}"
                )
            k_chrom = chrom_ids if key_chrom_ids is None else key_chrom_ids
            if k_chrom.shape != k_bp.shape:
                raise ValueError(
                    f"key_chrom_ids shape {tuple(k_chrom.shape)} != key_positions_bp shape {tuple(k_bp.shape)}"
                )
            same_chrom = chrom_ids.unsqueeze(-1) == k_chrom.unsqueeze(-2)

        # Subtract bp in float64 to preserve 1-bp resolution across full ~250M bp chromosomes.
        delta_bp = (
            positions_bp.to(dtype=torch.float64).unsqueeze(-1)
            - k_bp.to(dtype=torch.float64).unsqueeze(-2)
        ).to(dtype=torch.float32)
        q_cm_f = positions_cm.to(dtype=torch.float32).unsqueeze(-1)
        k_cm_f = k_cm.to(dtype=torch.float32).unsqueeze(-2)

        return self.bias_from_deltas(delta_bp, q_cm_f - k_cm_f, same_chrom=same_chrom)
