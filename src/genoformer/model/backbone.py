"""Hierarchical Stage 1 + Stage 2 Genoformer Transformer backbone."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as nnf

from genoformer.logger import StructuredLogger
from genoformer.model.attention import AttentionBackend, LocalLDWindowAttention
from genoformer.model.config import GenoformerModelConfig
from genoformer.model.embeddings import (
    ContinuousGenomicRelativeBias,
    FactorizedSNPEmbedding,
    normalize_bp_tensor,
)


@dataclass(frozen=True, slots=True)
class BackboneOutput:
    """Hierarchical representations emitted by `GenoformerBackbone`."""

    token_states: torch.Tensor
    block_states: torch.Tensor
    genome_embedding: torch.Tensor
    block_mask: torch.Tensor | None = None


class _TransformerMLP(nn.Module):
    """Two-layer GELU feed-forward network used in Stage 1 and Stage 2 blocks."""

    def __init__(self, d_model: int, hidden_dim: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply feed-forward projection `(B, ..., D) -> (B, ..., D)`."""
        x = self.fc1(hidden_states)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        return self.drop2(x)


class LocalLDTransformerBlock(nn.Module):
    """Pre-LN Stage 1 transformer block with local LD-window attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int,
        mlp_hidden_dim: int,
        *,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        layer_norm_eps: float = 1e-5,
        use_natten: bool = True,
        rel_bias: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.attn = LocalLDWindowAttention(
            d_model=d_model,
            n_heads=n_heads,
            window_size=window_size,
            dropout=attention_dropout,
            use_natten=use_natten,
            rel_bias=rel_bias,
        )
        self.resid_drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.mlp = _TransformerMLP(d_model, mlp_hidden_dim, dropout=dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        positions_bp: torch.Tensor | None = None,
        positions_cm: torch.Tensor | None = None,
        chromosomes: torch.Tensor | None = None,
        backend: AttentionBackend = "auto",
    ) -> torch.Tensor:
        """Apply one local LD-window attention + MLP residual block."""
        attn_out = self.attn(
            self.norm1(hidden_states),
            attention_mask=attention_mask,
            positions_bp=positions_bp,
            positions_cm=positions_cm,
            chromosomes=chromosomes,
            backend=backend,
        )
        x = hidden_states + self.resid_drop1(attn_out)
        x = x + self.mlp(self.norm2(x))
        if attention_mask is not None:
            x = x * attention_mask.to(x.dtype).unsqueeze(-1)
        return x


class GlobalTransformerBlock(nn.Module):
    """Pre-LN Stage 2 global self-attention block across LD-block summaries."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_hidden_dim: int,
        *,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attention_dropout = attention_dropout

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.mlp = _TransformerMLP(d_model, mlp_hidden_dim, dropout=dropout)

    def forward(
        self,
        block_states: torch.Tensor,
        *,
        block_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply global multi-head self-attention across `(B, N_blocks, D)`."""
        batch_size, n_blocks, d_model = block_states.shape
        normed = self.norm1(block_states)
        qkv = self.qkv_proj(normed)
        q, k, v = qkv.view(batch_size, n_blocks, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask: torch.Tensor | None = None
        if block_mask is not None:
            valid = block_mask.to(torch.bool)
            allowed = valid.unsqueeze(1).expand(batch_size, n_blocks, n_blocks)
            diag = torch.eye(n_blocks, dtype=torch.bool, device=block_states.device).unsqueeze(0)
            allowed = torch.where(valid.unsqueeze(-1), allowed, diag)
            attn_mask = allowed.unsqueeze(1)

        dropout_p = self.attention_dropout if self.training else 0.0
        attn_out = nnf.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
        )
        merged = attn_out.transpose(1, 2).reshape(batch_size, n_blocks, d_model)
        x = block_states + self.resid_drop1(self.out_proj(merged))
        x = x + self.mlp(self.norm2(x))
        if block_mask is not None:
            x = x * block_mask.to(x.dtype).unsqueeze(-1)
        return x


class _CrossAttentionPooler(nn.Module):
    """Single-query multi-head cross-attention pooler with safe self-slot fallback."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        attention_dropout: float = 0.0,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attention_dropout = attention_dropout

        self.q_norm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.kv_norm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        queries: torch.Tensor,
        keys_values: torch.Tensor,
        *,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool `keys_values` `(*batch, K, D)` into `queries` `(*batch, 1, D)`."""
        *batch_dims, q_len, d_model = queries.shape
        flat_b = math.prod(batch_dims)
        q_flat = queries.reshape(flat_b, q_len, d_model)
        kv_in = keys_values.reshape(flat_b, keys_values.shape[-2], d_model)

        # Prepend query tokens as fallback K/V slot so all-masked groups stay finite.
        kv_augmented = torch.cat((q_flat, kv_in), dim=1)
        kv_len = kv_augmented.shape[1]

        q_proj = (
            self.q_proj(self.q_norm(q_flat))
            .view(flat_b, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k_proj, v_proj = (
            self.kv_proj(self.kv_norm(kv_augmented))
            .view(flat_b, kv_len, 2, self.n_heads, self.head_dim)
            .unbind(dim=2)
        )
        k_proj = k_proj.transpose(1, 2)
        v_proj = v_proj.transpose(1, 2)

        attn_mask: torch.Tensor | None = None
        if key_mask is not None:
            mask_flat = key_mask.reshape(flat_b, keys_values.shape[-2]).to(torch.bool)
            q_self_valid = torch.ones((flat_b, q_len), dtype=torch.bool, device=queries.device)
            full_mask = torch.cat((q_self_valid, mask_flat), dim=1)
            attn_mask = full_mask[:, None, None, :]

        dropout_p = self.attention_dropout if self.training else 0.0
        pooled = nnf.scaled_dot_product_attention(
            q_proj,
            k_proj,
            v_proj,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
        )
        merged = pooled.transpose(1, 2).reshape(flat_b, q_len, d_model)
        out = q_flat + self.out_proj(merged)
        return out.view(*batch_dims, q_len, d_model)


class ChromosomeArmAggregator(nn.Module):
    """Stage 2 LD-block `[CLS_block]` pooling and global self-attention aggregator."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_global_layers: int = 2,
        block_size: int = 512,
        n_chromosomes: int = 25,
        mlp_hidden_dim: int | None = None,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if block_size < 1:
            raise ValueError("block_size must be >= 1")
        if n_global_layers < 0:
            raise ValueError("n_global_layers must be >= 0")

        self.d_model = d_model
        self.n_heads = n_heads
        self.block_size = block_size
        self.n_chromosomes = n_chromosomes
        hidden_dim = 4 * d_model if mlp_hidden_dim is None else mlp_hidden_dim

        self.cls_block_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cls_genome_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.chrom_embedding = nn.Embedding(n_chromosomes + 1, d_model, padding_idx=0)
        self.cm_proj = nn.Linear(1, d_model)

        self.block_pooler = _CrossAttentionPooler(
            d_model=d_model,
            n_heads=n_heads,
            attention_dropout=attention_dropout,
            layer_norm_eps=layer_norm_eps,
        )
        self.global_layers = nn.ModuleList(
            [
                GlobalTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_hidden_dim=hidden_dim,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    layer_norm_eps=layer_norm_eps,
                )
                for _ in range(n_global_layers)
            ]
        )
        self.block_norm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.genome_pooler = _CrossAttentionPooler(
            d_model=d_model,
            n_heads=n_heads,
            attention_dropout=attention_dropout,
            layer_norm_eps=layer_norm_eps,
        )
        self.genome_norm = nn.LayerNorm(d_model, eps=layer_norm_eps)

    def forward(
        self,
        token_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        chrom_ids: torch.Tensor | None = None,
        positions_cm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Aggregate `(B, L, D)` token states into `(block_states, genome_embedding, block_mask)`."""
        batch_size, seq_len, d_model = token_states.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d_model}")

        num_blocks = math.ceil(seq_len / self.block_size)
        pad_len = num_blocks * self.block_size - seq_len

        padded_tokens = nnf.pad(token_states, (0, 0, 0, pad_len)) if pad_len > 0 else token_states
        block_tokens = padded_tokens.view(batch_size, num_blocks, self.block_size, d_model)

        if attention_mask is None:
            base_valid = torch.ones(
                (batch_size, seq_len), dtype=torch.bool, device=token_states.device
            )
        else:
            base_valid = attention_mask.to(torch.bool)
        padded_valid = nnf.pad(base_valid, (0, pad_len), value=False) if pad_len > 0 else base_valid
        block_valid = padded_valid.view(batch_size, num_blocks, self.block_size)
        block_mask = block_valid.any(dim=-1)

        cls_queries = self.cls_block_token.expand(batch_size, num_blocks, 1, d_model)
        if chrom_ids is not None:
            padded_chrom = nnf.pad(chrom_ids, (0, pad_len), value=0) if pad_len > 0 else chrom_ids
            block_chroms = padded_chrom.view(batch_size, num_blocks, self.block_size)
            valid_chroms = torch.where(block_valid, block_chroms, torch.zeros_like(block_chroms))
            rep_chrom = valid_chroms.max(dim=-1).values.clamp(min=0, max=self.n_chromosomes)
            cls_queries = cls_queries + self.chrom_embedding(rep_chrom).unsqueeze(-2)

        if positions_cm is not None:
            padded_cm = (
                nnf.pad(positions_cm.to(token_states.dtype), (0, pad_len), value=0.0)
                if pad_len > 0
                else positions_cm.to(token_states.dtype)
            )
            block_cm = padded_cm.view(batch_size, num_blocks, self.block_size)
            valid_f = block_valid.to(token_states.dtype)
            denom = valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            mean_cm = (block_cm * valid_f).sum(dim=-1, keepdim=True) / denom
            cls_queries = cls_queries + self.cm_proj(mean_cm).unsqueeze(-2)

        block_states = self.block_pooler(
            cls_queries,
            block_tokens,
            key_mask=block_valid,
        ).squeeze(-2)
        block_states = block_states * block_mask.to(block_states.dtype).unsqueeze(-1)

        for layer in self.global_layers:
            block_states = layer(block_states, block_mask=block_mask)

        block_states = self.block_norm(block_states)
        block_states = block_states * block_mask.to(block_states.dtype).unsqueeze(-1)

        genome_query = self.cls_genome_token.expand(batch_size, 1, d_model)
        genome_embedding = self.genome_pooler(
            genome_query,
            block_states,
            key_mask=block_mask,
        ).squeeze(1)
        genome_embedding = self.genome_norm(genome_embedding)
        return block_states, genome_embedding, block_mask


class GenoformerBackbone(nn.Module):
    """Two-stage hierarchical SNP Transformer backbone (Stage 1 local + Stage 2 global)."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        block_size: int | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self._logger = StructuredLogger("genoformer.backbone") if logger is None else logger
        resolved_block_size = config.block_size if block_size is None else block_size
        effective_block_size = (
            config.window_size if resolved_block_size is None else resolved_block_size
        )

        self.embedding = FactorizedSNPEmbedding(config, logger=self._logger)
        self.local_layers = nn.ModuleList(
            [
                LocalLDTransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    window_size=config.window_size,
                    mlp_hidden_dim=config.mlp_hidden_dim,
                    dropout=config.dropout,
                    attention_dropout=config.attention_dropout,
                    layer_norm_eps=config.layer_norm_eps,
                    use_natten=config.use_natten,
                    rel_bias=ContinuousGenomicRelativeBias(config, logger=self._logger),
                )
                for _ in range(config.n_local_layers)
            ]
        )
        self.local_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.arm_aggregator = ChromosomeArmAggregator(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_global_layers=config.n_global_layers,
            block_size=effective_block_size,
            n_chromosomes=config.n_chromosomes,
            mlp_hidden_dim=config.mlp_hidden_dim,
            dropout=config.dropout,
            attention_dropout=config.attention_dropout,
            layer_norm_eps=config.layer_norm_eps,
        )

    def forward(
        self,
        states: torch.Tensor,
        chrom_ids: torch.Tensor,
        positions_bp: torch.Tensor,
        positions_cm: torch.Tensor,
        ref_alleles: torch.Tensor,
        alt_alleles: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        norm_bp: torch.Tensor | None = None,
        attention_backend: AttentionBackend = "auto",
    ) -> BackboneOutput:
        """Encode factorized SNP inputs into token, LD-block, and whole-genome states."""
        bp_normalized = normalize_bp_tensor(chrom_ids, positions_bp) if norm_bp is None else norm_bp
        hidden = self.embedding(
            states,
            chrom_ids,
            bp_normalized,
            positions_cm,
            ref_alleles,
            alt_alleles,
        )
        if attention_mask is not None:
            hidden = hidden * attention_mask.to(hidden.dtype).unsqueeze(-1)

        for layer in self.local_layers:
            hidden = layer(
                hidden,
                attention_mask=attention_mask,
                positions_bp=positions_bp,
                positions_cm=positions_cm,
                chromosomes=chrom_ids,
                backend=attention_backend,
            )

        token_states = self.local_norm(hidden)
        if attention_mask is not None:
            token_states = token_states * attention_mask.to(token_states.dtype).unsqueeze(-1)

        block_states, genome_embedding, block_mask = self.arm_aggregator(
            token_states,
            attention_mask=attention_mask,
            chrom_ids=chrom_ids,
            positions_cm=positions_cm,
        )
        return BackboneOutput(
            token_states=token_states,
            block_states=block_states,
            genome_embedding=genome_embedding,
            block_mask=block_mask,
        )
