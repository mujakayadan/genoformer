"""Bi-encoder projecting 1-2 cM genomic windows into compact L2-normalized IBD vectors."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from genoformer.ibd.index import DEFAULT_GENOME_CM, WindowRecord
from genoformer.logger import StructuredLogger

DEFAULT_MAX_GENOME_BYTES = 1_048_576  # 1 MiB compact genome budget
_COMPOSITE_CHROM_STRIDE = 1_000_000

StorageDType = Literal["float16", "float32"]


@runtime_checkable
class BackboneOutputLike(Protocol):
    """Structural contract for GenoformerBackbone outputs."""

    @property
    def token_states(self) -> torch.Tensor:
        """Per-locus contextual hidden states of shape (B, L, d_model)."""
        ...


@runtime_checkable
class ModelConfigLike(Protocol):
    """Structural contract for GenoformerModelConfig."""

    @property
    def d_model(self) -> int:
        """Backbone hidden dimension."""
        ...

    @property
    def ibd_dim(self) -> int:
        """IBD window embedding dimension."""
        ...


@dataclass(frozen=True, slots=True)
class IBDWindowOutput:
    """Encoded 1-2 cM window embeddings, coordinates, and byte-budget telemetry."""

    embeddings: torch.Tensor
    window_chrom_ids: torch.Tensor
    window_indices: torch.Tensor
    window_start_cm: torch.Tensor
    window_end_cm: torch.Tensor
    window_start_bp: torch.Tensor
    window_end_bp: torch.Tensor
    window_mask: torch.Tensor
    byte_footprint_per_genome: int
    projected_full_genome_bytes: int
    within_byte_budget: bool

    def to_window_records(
        self,
        sample_ids: Sequence[str],
        *,
        haplotype_id: int = 0,
    ) -> list[WindowRecord]:
        """Convert encoded window tensors into validated WindowRecord objects for indexing."""
        batch_size = int(self.embeddings.shape[0])
        if len(sample_ids) != batch_size:
            raise ValueError(
                f"Expected {batch_size} sample_ids matching batch dimension, got {len(sample_ids)}"
            )

        emb_np = self.embeddings.detach().to(device="cpu", dtype=torch.float32).numpy()
        chrom_np = self.window_chrom_ids.detach().to(device="cpu").numpy()
        idx_np = self.window_indices.detach().to(device="cpu").numpy()
        start_cm_np = self.window_start_cm.detach().to(device="cpu").numpy()
        end_cm_np = self.window_end_cm.detach().to(device="cpu").numpy()
        start_bp_np = self.window_start_bp.detach().to(device="cpu").numpy()
        end_bp_np = self.window_end_bp.detach().to(device="cpu").numpy()
        mask_np = self.window_mask.detach().to(device="cpu", dtype=torch.bool).numpy()

        records: list[WindowRecord] = []
        num_windows = int(chrom_np.shape[0])
        for b_idx, sample_id in enumerate(sample_ids):
            for w_idx in range(num_windows):
                if not bool(mask_np[b_idx, w_idx]):
                    continue
                vec = emb_np[b_idx, w_idx]
                if float(np.linalg.norm(vec)) <= 1e-12:
                    continue
                records.append(
                    WindowRecord(
                        sample_id=sample_id,
                        haplotype_id=haplotype_id,
                        chrom_id=int(chrom_np[w_idx]),
                        window_index=int(idx_np[w_idx]),
                        start_cm=float(start_cm_np[w_idx]),
                        end_cm=float(end_cm_np[w_idx]),
                        start_bp=int(start_bp_np[w_idx]),
                        end_bp=int(end_bp_np[w_idx]),
                        vector=vec,
                    )
                )
        return records


class IBDWindowBiEncoder(nn.Module):
    """Project fixed 1-2 cM haplotype windows into compact L2-normalized embeddings."""

    def __init__(
        self,
        d_model: int = 256,
        *,
        window_cm: float = 1.5,
        embed_dim: int = 64,
        hidden_dim: int | None = None,
        storage_dtype: StorageDType = "float16",
        n_haplotypes: int = 2,
        max_genome_bytes: int = DEFAULT_MAX_GENOME_BYTES,
        dropout: float = 0.0,
        layer_norm_eps: float = 1e-5,
        logger: StructuredLogger | None = None,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be >= 1")
        if window_cm <= 0.0 or window_cm > 10.0:
            raise ValueError("window_cm must be in (0.0, 10.0]")
        if embed_dim < 4:
            raise ValueError("embed_dim must be >= 4")
        if storage_dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported storage_dtype {storage_dtype!r}")
        if n_haplotypes not in (1, 2):
            raise ValueError("n_haplotypes must be 1 or 2")
        if max_genome_bytes < 1:
            raise ValueError("max_genome_bytes must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0)")

        self.d_model = d_model
        self.window_cm = float(window_cm)
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim if hidden_dim is not None else max(embed_dim * 2, d_model // 2)
        self.storage_dtype: StorageDType = storage_dtype
        self.n_haplotypes = n_haplotypes
        self.max_genome_bytes = max_genome_bytes
        self._logger = logger or StructuredLogger("genoformer.ibd.encoder")

        if not 1.0 <= self.window_cm <= 2.0:
            self._logger.warning(
                "IBD window_cm outside recommended 1.0-2.0 cM range",
                window_cm=self.window_cm,
            )

        projected = self.estimate_genome_bytes(
            total_genome_cm=DEFAULT_GENOME_CM,
            n_haplotypes=self.n_haplotypes,
        )
        if projected > self.max_genome_bytes:
            self._logger.warning(
                "Projected IBD full-genome footprint exceeds budget",
                projected_bytes=projected,
                budget_bytes=self.max_genome_bytes,
                window_cm=self.window_cm,
                embed_dim=self.embed_dim,
                storage_dtype=self.storage_dtype,
            )

        self.input_norm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.pool_attn = nn.Linear(d_model, 1)
        self.projector = nn.Sequential(
            nn.Linear(d_model, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, embed_dim),
        )

    @classmethod
    def from_config(
        cls,
        config: ModelConfigLike,
        *,
        window_cm: float = 2.0,
        embed_dim: int | None = None,
        hidden_dim: int | None = None,
        storage_dtype: StorageDType = "float16",
        n_haplotypes: int = 2,
        max_genome_bytes: int = DEFAULT_MAX_GENOME_BYTES,
        logger: StructuredLogger | None = None,
    ) -> IBDWindowBiEncoder:
        """Instantiate an IBDWindowBiEncoder aligned to a GenoformerModelConfig."""
        dropout = float(getattr(config, "dropout", 0.0))
        layer_norm_eps = float(getattr(config, "layer_norm_eps", 1e-5))
        resolved_window_cm = float(getattr(config, "ibd_window_cm", window_cm))
        resolved_embed_dim = (
            int(embed_dim)
            if embed_dim is not None
            else int(getattr(config, "ibd_dim", getattr(config, "ibd_embed_dim", 64)))
        )
        return cls(
            d_model=int(config.d_model),
            window_cm=resolved_window_cm,
            embed_dim=resolved_embed_dim,
            hidden_dim=hidden_dim,
            storage_dtype=storage_dtype,
            n_haplotypes=n_haplotypes,
            max_genome_bytes=max_genome_bytes,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps,
            logger=logger,
        )

    def estimate_genome_bytes(
        self,
        *,
        total_genome_cm: float = DEFAULT_GENOME_CM,
        n_haplotypes: int | None = None,
    ) -> int:
        """Estimate serialized embedding byte footprint for a full genome."""
        if total_genome_cm <= 0.0:
            raise ValueError("total_genome_cm must be > 0")
        haps = self.n_haplotypes if n_haplotypes is None else n_haplotypes
        n_windows = math.ceil(total_genome_cm / self.window_cm)
        bytes_per_elem = 2 if self.storage_dtype == "float16" else 4
        return n_windows * haps * self.embed_dim * bytes_per_elem

    def _resolve_coordinates(
        self,
        batch_size: int,
        seq_len: int,
        chrom_ids: torch.Tensor,
        positions_cm: torch.Tensor,
        positions_bp: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if chrom_ids.ndim == 2:
            if chrom_ids.shape != (batch_size, seq_len):
                raise ValueError(
                    f"Expected chrom_ids shape {(batch_size, seq_len)}, got {tuple(chrom_ids.shape)}"
                )
            if batch_size > 1 and not bool((chrom_ids == chrom_ids[0:1]).all()):
                raise ValueError("Batched IBD encoding requires shared chrom_ids across batch")
            chrom_1d = chrom_ids[0]
        elif chrom_ids.ndim == 1 and chrom_ids.shape[0] == seq_len:
            chrom_1d = chrom_ids
        else:
            raise ValueError(
                f"Expected 1D ({seq_len},) or 2D ({batch_size}, {seq_len}) chrom_ids, "
                f"got {tuple(chrom_ids.shape)}"
            )

        if positions_cm.ndim == 2:
            if positions_cm.shape != (batch_size, seq_len):
                raise ValueError(
                    f"Expected positions_cm shape {(batch_size, seq_len)}, "
                    f"got {tuple(positions_cm.shape)}"
                )
            if batch_size > 1 and not bool((positions_cm == positions_cm[0:1]).all()):
                raise ValueError("Batched IBD encoding requires shared positions_cm across batch")
            cm_1d = positions_cm[0]
        elif positions_cm.ndim == 1 and positions_cm.shape[0] == seq_len:
            cm_1d = positions_cm
        else:
            raise ValueError(
                f"Expected 1D ({seq_len},) or 2D ({batch_size}, {seq_len}) positions_cm, "
                f"got {tuple(positions_cm.shape)}"
            )

        bp_1d: torch.Tensor | None
        if positions_bp is None:
            bp_1d = None
        elif positions_bp.ndim == 2:
            if positions_bp.shape != (batch_size, seq_len):
                raise ValueError(
                    f"Expected positions_bp shape {(batch_size, seq_len)}, "
                    f"got {tuple(positions_bp.shape)}"
                )
            bp_1d = positions_bp[0]
        elif positions_bp.ndim == 1 and positions_bp.shape[0] == seq_len:
            bp_1d = positions_bp
        else:
            raise ValueError(
                f"Expected 1D ({seq_len},) or 2D ({batch_size}, {seq_len}) positions_bp, "
                f"got {tuple(positions_bp.shape)}"
            )

        return chrom_1d, cm_1d, bp_1d

    def encode_backbone_output(
        self,
        backbone_output: BackboneOutputLike,
        chrom_ids: torch.Tensor,
        positions_cm: torch.Tensor,
        positions_bp: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        *,
        cast_storage: bool = False,
    ) -> IBDWindowOutput:
        """Encode a `BackboneOutput` directly via its `token_states` tensor."""
        return self.forward(
            backbone_output.token_states,
            chrom_ids,
            positions_cm,
            positions_bp=positions_bp,
            valid_mask=valid_mask,
            cast_storage=cast_storage,
        )

    def forward(
        self,
        token_states: torch.Tensor,
        chrom_ids: torch.Tensor,
        positions_cm: torch.Tensor,
        positions_bp: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        *,
        cast_storage: bool = False,
    ) -> IBDWindowOutput:
        """Pool contextual SNP states into L2-normalized 1-2 cM window embeddings."""
        if token_states.ndim != 3:
            raise ValueError(
                f"Expected token_states of shape (B, L, d_model), got {tuple(token_states.shape)}"
            )
        batch_size, seq_len, feat_dim = token_states.shape
        if feat_dim != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {feat_dim}")
        if seq_len < 1:
            raise ValueError("Sequence length L must be >= 1")

        chrom_1d, cm_1d, bp_1d = self._resolve_coordinates(
            batch_size,
            seq_len,
            chrom_ids,
            positions_cm,
            positions_bp,
        )

        if valid_mask is None:
            mask_2d = torch.ones(
                (batch_size, seq_len), device=token_states.device, dtype=torch.bool
            )
        elif valid_mask.ndim == 1 and valid_mask.shape[0] == seq_len:
            mask_2d = (
                valid_mask.to(device=token_states.device, dtype=torch.bool)
                .unsqueeze(0)
                .expand(batch_size, seq_len)
            )
        elif valid_mask.shape == (batch_size, seq_len):
            mask_2d = valid_mask.to(device=token_states.device, dtype=torch.bool)
        else:
            raise ValueError(
                f"Expected valid_mask of shape ({batch_size}, {seq_len}), "
                f"got {tuple(valid_mask.shape)}"
            )

        active_loci = chrom_1d > 0
        if not bool(torch.any(active_loci)):
            raise ValueError("chrom_ids must contain at least one valid chromosome ID >= 1")

        if not bool(torch.all(active_loci)):
            token_states = token_states[:, active_loci, :]
            mask_2d = mask_2d[:, active_loci]
            chrom_1d = chrom_1d[active_loci]
            cm_1d = cm_1d[active_loci]
            if bp_1d is not None:
                bp_1d = bp_1d[active_loci]
            seq_len = int(chrom_1d.shape[0])

        if bool(torch.any(cm_1d < 0.0)):
            raise ValueError("positions_cm must be non-negative")

        win_bin = torch.floor(cm_1d.to(torch.float64) / self.window_cm).to(torch.int64)
        composite = chrom_1d.to(torch.int64) * _COMPOSITE_CHROM_STRIDE + win_bin
        unique_keys, inverse_indices = torch.unique(composite, sorted=True, return_inverse=True)

        num_windows = int(unique_keys.shape[0])
        window_chrom_ids = unique_keys // _COMPOSITE_CHROM_STRIDE
        window_indices = unique_keys % _COMPOSITE_CHROM_STRIDE
        window_start_cm = window_indices.to(torch.float32) * self.window_cm
        window_end_cm = window_start_cm + self.window_cm

        if bp_1d is not None:
            bp_i64 = bp_1d.to(device=token_states.device, dtype=torch.int64)
            window_start_bp = torch.empty(
                num_windows, device=token_states.device, dtype=torch.int64
            )
            window_end_bp = torch.empty(num_windows, device=token_states.device, dtype=torch.int64)
            window_start_bp.scatter_reduce_(
                0, inverse_indices, bp_i64, reduce="amin", include_self=False
            )
            window_end_bp.scatter_reduce_(
                0, inverse_indices, bp_i64, reduce="amax", include_self=False
            )
        else:
            window_start_bp = torch.zeros(
                num_windows, device=token_states.device, dtype=torch.int64
            )
            window_end_bp = torch.zeros(num_windows, device=token_states.device, dtype=torch.int64)

        idx_exp = inverse_indices.unsqueeze(0).expand(batch_size, seq_len)
        window_counts = torch.zeros(
            (batch_size, num_windows),
            device=token_states.device,
            dtype=torch.int64,
        )
        window_counts.scatter_add_(1, idx_exp, mask_2d.to(torch.int64))
        window_mask = window_counts > 0

        # Compute intra-window softmax attention pooling in float32 for numerical stability.
        normed = self.input_norm(token_states)
        logits = self.pool_attn(normed).squeeze(-1).to(torch.float32)
        logits = logits.masked_fill(~mask_2d, -1e9)

        max_per_win = torch.full(
            (batch_size, num_windows),
            -1e9,
            device=token_states.device,
            dtype=torch.float32,
        )
        max_per_win.scatter_reduce_(1, idx_exp, logits, reduce="amax", include_self=True)
        stable_logits = logits - max_per_win.gather(1, idx_exp)
        weights = torch.exp(stable_logits) * mask_2d.to(torch.float32)

        denom = torch.zeros(
            (batch_size, num_windows), device=token_states.device, dtype=torch.float32
        )
        denom.scatter_add_(1, idx_exp, weights)
        norm_weights = weights / denom.gather(1, idx_exp).clamp_min(1e-12)

        weighted_states = normed.to(torch.float32) * norm_weights.unsqueeze(-1)
        pooled = torch.zeros(
            (batch_size, num_windows, self.d_model),
            device=token_states.device,
            dtype=torch.float32,
        )
        pooled.scatter_add_(
            1, idx_exp.unsqueeze(-1).expand(batch_size, seq_len, self.d_model), weighted_states
        )

        projected = self.projector(pooled.to(normed.dtype))
        embeddings = F.normalize(projected.to(torch.float32), p=2, dim=-1, eps=1e-12)
        embeddings = embeddings * window_mask.unsqueeze(-1).to(embeddings.dtype)

        if cast_storage and self.storage_dtype == "float16":
            embeddings = embeddings.to(torch.float16)

        storage_elem_bytes = (
            2
            if (cast_storage and self.storage_dtype == "float16")
            else (2 if self.storage_dtype == "float16" else 4)
        )
        byte_footprint_per_genome = num_windows * self.embed_dim * storage_elem_bytes
        projected_full = self.estimate_genome_bytes(
            total_genome_cm=DEFAULT_GENOME_CM,
            n_haplotypes=self.n_haplotypes,
        )

        return IBDWindowOutput(
            embeddings=embeddings,
            window_chrom_ids=window_chrom_ids,
            window_indices=window_indices,
            window_start_cm=window_start_cm,
            window_end_cm=window_end_cm,
            window_start_bp=window_start_bp,
            window_end_bp=window_end_bp,
            window_mask=window_mask,
            byte_footprint_per_genome=byte_footprint_per_genome,
            projected_full_genome_bytes=projected_full,
            within_byte_budget=projected_full <= self.max_genome_bytes,
        )


def ibd_contrastive_loss(
    anchor_embeddings: torch.Tensor,
    positive_embeddings: torch.Tensor,
    *,
    temperature: float = 0.07,
    window_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric InfoNCE loss aligning shared-haplotype or cross-chip window embeddings."""
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    if anchor_embeddings.shape != positive_embeddings.shape:
        raise ValueError(
            f"Shape mismatch: anchor {tuple(anchor_embeddings.shape)} vs "
            f"positive {tuple(positive_embeddings.shape)}"
        )

    anchor_flat = anchor_embeddings.reshape(-1, anchor_embeddings.shape[-1]).to(torch.float32)
    positive_flat = positive_embeddings.reshape(-1, positive_embeddings.shape[-1]).to(torch.float32)

    if window_mask is not None:
        mask_flat = window_mask.reshape(-1).to(dtype=torch.bool, device=anchor_flat.device)
        anchor_flat = anchor_flat[mask_flat]
        positive_flat = positive_flat[mask_flat]

    n_items = int(anchor_flat.shape[0])
    if n_items < 2:
        return anchor_flat.sum() * 0.0

    anchor_norm = F.normalize(anchor_flat, p=2, dim=-1, eps=1e-12)
    pos_norm = F.normalize(positive_flat, p=2, dim=-1, eps=1e-12)
    logits = (anchor_norm @ pos_norm.T) / temperature
    targets = torch.arange(n_items, device=logits.device, dtype=torch.long)
    loss_ab = F.cross_entropy(logits, targets)
    loss_ba = F.cross_entropy(logits.T, targets)
    return 0.5 * (loss_ab + loss_ba)
