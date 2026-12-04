"""Local LD-window Neighborhood Attention with PyTorch SDPA block-local fallback."""

from __future__ import annotations

import math
from typing import Final, Literal, Protocol, runtime_checkable

import torch
from torch import nn
from torch.nn import functional as nnf

try:
    # Optional CUDA-only kernel package; pure PyTorch SDPA fallback is always available.
    import natten as _natten  # ty: ignore[import-not-found]
except ImportError:
    _natten = None

AttentionBackend = Literal["auto", "natten", "chunked", "reference"]
_DEFAULT_CHUNK_SIZE: Final[int] = 256
_DEFAULT_MACRO_CHUNKS: Final[int] = 16


@runtime_checkable
class GenomicRelativeBias(Protocol):
    """Protocol for continuous genomic relative bias modules operating on local slices."""

    def forward(
        self,
        positions_bp: torch.Tensor,
        positions_cm: torch.Tensor,
        key_positions_bp: torch.Tensor | None = None,
        key_positions_cm: torch.Tensor | None = None,
        chrom_ids: torch.Tensor | None = None,
        key_chrom_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute additive attention bias of shape (*batch, n_heads, Q, K)."""
        ...


class PairwiseGenomicBiasMLP(nn.Module):
    """Lightweight continuous relative bias parameterized by (delta_log_bp, delta_cm)."""

    def __init__(self, n_heads: int, hidden_dim: int = 32) -> None:
        super().__init__()
        if n_heads < 1:
            raise ValueError("n_heads must be >= 1")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_heads),
        )

    def forward(
        self,
        positions_bp: torch.Tensor,
        positions_cm: torch.Tensor,
        key_positions_bp: torch.Tensor | None = None,
        key_positions_cm: torch.Tensor | None = None,
        chrom_ids: torch.Tensor | None = None,
        key_chrom_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return additive bias tensor with shape (*batch, n_heads, Q, K)."""
        k_bp = positions_bp if key_positions_bp is None else key_positions_bp
        k_cm = positions_cm if key_positions_cm is None else key_positions_cm
        # Subtract in float64 so GRCh38 bp coordinates > 16.7M retain 1 bp precision.
        delta_bp = (
            positions_bp.to(torch.float64).unsqueeze(-1) - k_bp.to(torch.float64).unsqueeze(-2)
        ).to(torch.float32)
        signed_log_bp = torch.sign(delta_bp) * torch.log1p(delta_bp.abs())
        delta_cm = (positions_cm.unsqueeze(-1) - k_cm.unsqueeze(-2)).to(torch.float32)
        features = torch.stack((signed_log_bp, delta_cm), dim=-1)
        bias = self.net(features).movedim(-1, -3)
        if chrom_ids is not None:
            k_chrom = chrom_ids if key_chrom_ids is None else key_chrom_ids
            same_chrom = chrom_ids.unsqueeze(-1) == k_chrom.unsqueeze(-2)
            bias = bias * same_chrom.unsqueeze(-3).to(bias.dtype)
        return bias


def natten_available() -> bool:
    """Return True when the optional `natten` package is importable."""
    return _natten is not None


class LocalLDWindowAttention(nn.Module):
    """O(L * w) sliding-window local LD self-attention with cM/bp relative bias.

    Uses `natten` CUDA kernels when installed on GPU without custom bias/masks,
    and otherwise executes an exact O(L * w) chunked `F.scaled_dot_product_attention`
    path numerically consistent with full-sequence masked attention.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int = 512,
        *,
        dropout: float = 0.0,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        macro_chunk_batch: int = _DEFAULT_MACRO_CHUNKS,
        use_natten: bool = True,
        rel_bias: nn.Module | None = None,
        use_internal_rel_bias: bool = False,
        rel_bias_hidden_dim: int = 32,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1:
            raise ValueError("d_model and n_heads must be >= 1")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if chunk_size < 1 or macro_chunk_batch < 1:
            raise ValueError("chunk_size and macro_chunk_batch must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0)")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.left_window = window_size // 2
        self.right_window = window_size - 1 - self.left_window
        self.dropout = dropout
        self.chunk_size = chunk_size
        self.macro_chunk_batch = macro_chunk_batch
        self.use_natten = use_natten

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        if rel_bias is not None:
            self.rel_bias: nn.Module | None = rel_bias
        elif use_internal_rel_bias:
            self.rel_bias = PairwiseGenomicBiasMLP(
                n_heads=n_heads,
                hidden_dim=rel_bias_hidden_dim,
            )
        else:
            self.rel_bias = None

    def _can_use_natten(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        positions_bp: torch.Tensor | None,
        positions_cm: torch.Tensor | None,
        chromosomes: torch.Tensor | None,
    ) -> bool:
        if not self.use_natten or _natten is None or not hidden_states.is_cuda:
            return False
        if self.window_size % 2 == 0 or hidden_states.shape[1] < self.window_size:
            return False
        if self.rel_bias is not None and positions_bp is not None and positions_cm is not None:
            return False
        if chromosomes is not None:
            return False
        return not (attention_mask is not None and not bool(attention_mask.all()))

    def _compute_bias(
        self,
        q_bp: torch.Tensor,
        k_bp: torch.Tensor,
        q_cm: torch.Tensor,
        k_cm: torch.Tensor,
        *,
        q_chrom: torch.Tensor | None = None,
        k_chrom: torch.Tensor | None = None,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.rel_bias is None:
            raise RuntimeError("Relative bias requested when rel_bias module is None")
        bias = self.rel_bias(
            q_bp,
            q_cm,
            key_positions_bp=k_bp,
            key_positions_cm=k_cm,
            chrom_ids=q_chrom,
            key_chrom_ids=k_chrom,
        )
        if bias.dtype != target_dtype:
            bias = bias.to(target_dtype)
        return bias

    def _attention_natten(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        if _natten is None:
            raise RuntimeError("natten backend requested but `natten` is not installed")
        functional = getattr(_natten, "functional", None)
        na1d = None if functional is None else getattr(functional, "na1d", None)
        if na1d is None:
            raise RuntimeError("Installed `natten` package does not expose `functional.na1d`")
        # natten na1d expects (B, L, H, D) layout.
        q_blhd = q.transpose(1, 2).contiguous()
        k_blhd = k.transpose(1, 2).contiguous()
        v_blhd = v.transpose(1, 2).contiguous()
        out_blhd = na1d(
            q_blhd,
            k_blhd,
            v_blhd,
            kernel_size=self.window_size,
            scale=1.0 / math.sqrt(self.head_dim),
        )
        return out_blhd.transpose(1, 2)

    def _attention_reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        positions_bp: torch.Tensor | None,
        positions_cm: torch.Tensor | None,
        chromosomes: torch.Tensor | None,
        dropout_p: float,
    ) -> torch.Tensor:
        batch_size, _, seq_len, _ = q.shape
        idx = torch.arange(seq_len, device=q.device)
        diff = idx.unsqueeze(0) - idx.unsqueeze(1)
        allowed = (diff >= -self.left_window) & (diff <= self.right_window)
        allowed = allowed.unsqueeze(0).expand(batch_size, -1, -1)

        if chromosomes is not None:
            same_chrom = chromosomes.unsqueeze(-1) == chromosomes.unsqueeze(-2)
            allowed = allowed & same_chrom

        if attention_mask is not None:
            q_valid = attention_mask.to(torch.bool)
            allowed = allowed & q_valid.unsqueeze(1)
            diag = torch.eye(seq_len, dtype=torch.bool, device=q.device).unsqueeze(0)
            allowed = torch.where(q_valid.unsqueeze(-1), allowed, diag)

        if self.rel_bias is not None and positions_bp is not None and positions_cm is not None:
            rel_bias = self._compute_bias(
                positions_bp,
                positions_bp,
                positions_cm,
                positions_cm,
                q_chrom=chromosomes,
                k_chrom=chromosomes,
                target_dtype=q.dtype,
            )
            neg_inf = torch.full_like(rel_bias, float("-inf"))
            attn_mask: torch.Tensor = torch.where(allowed.unsqueeze(1), rel_bias, neg_inf)
        else:
            attn_mask = allowed.unsqueeze(1)

        out = nnf.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
        )
        if attention_mask is not None:
            out = out * attention_mask.to(out.dtype)[:, None, :, None]
        return out

    def _attention_chunked(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        positions_bp: torch.Tensor | None,
        positions_cm: torch.Tensor | None,
        chromosomes: torch.Tensor | None,
        dropout_p: float,
    ) -> torch.Tensor:
        batch_size, n_heads, seq_len, head_dim = q.shape
        chunk_len = min(self.chunk_size, seq_len)
        pad_tail = (chunk_len - (seq_len % chunk_len)) % chunk_len
        total_len = seq_len + pad_tail
        num_chunks = total_len // chunk_len
        kv_win = chunk_len + self.left_window + self.right_window

        q_work = nnf.pad(q, (0, 0, 0, pad_tail)) if pad_tail > 0 else q
        q_chunks = q_work.view(batch_size, n_heads, num_chunks, chunk_len, head_dim).transpose(1, 2)

        k_padded = nnf.pad(k, (0, 0, self.left_window, pad_tail + self.right_window))
        v_padded = nnf.pad(v, (0, 0, self.left_window, pad_tail + self.right_window))
        k_chunks = k_padded.unfold(2, kv_win, chunk_len).permute(0, 2, 1, 3, 4).transpose(-1, -2)
        v_chunks = v_padded.unfold(2, kv_win, chunk_len).permute(0, 2, 1, 3, 4).transpose(-1, -2)

        if attention_mask is None:
            base_valid = torch.ones((batch_size, seq_len), dtype=torch.bool, device=q.device)
        else:
            base_valid = attention_mask.to(torch.bool)

        valid_padded = nnf.pad(
            base_valid,
            (self.left_window, pad_tail + self.right_window),
            value=False,
        )
        k_valid_chunks = valid_padded.unfold(1, kv_win, chunk_len)
        q_valid_work = nnf.pad(base_valid, (0, pad_tail), value=False)
        q_valid_chunks = q_valid_work.view(batch_size, num_chunks, chunk_len)

        q_local = torch.arange(chunk_len, device=q.device).unsqueeze(1)
        k_local = torch.arange(kv_win, device=q.device).unsqueeze(0)
        window_mask = (k_local >= q_local) & (k_local <= q_local + self.window_size - 1)
        self_diag = k_local == (q_local + self.left_window)

        chrom_q_chunks: torch.Tensor | None = None
        chrom_k_chunks: torch.Tensor | None = None
        if chromosomes is not None:
            chrom_q_work = nnf.pad(chromosomes, (0, pad_tail), value=0)
            chrom_q_chunks = chrom_q_work.view(batch_size, num_chunks, chunk_len)
            chrom_padded = nnf.pad(
                chromosomes,
                (self.left_window, pad_tail + self.right_window),
                value=0,
            )
            chrom_k_chunks = chrom_padded.unfold(1, kv_win, chunk_len)

        bp_q_chunks: torch.Tensor | None = None
        bp_k_chunks: torch.Tensor | None = None
        cm_q_chunks: torch.Tensor | None = None
        cm_k_chunks: torch.Tensor | None = None
        if self.rel_bias is not None and positions_bp is not None and positions_cm is not None:
            bp_q_work = nnf.pad(positions_bp, (0, pad_tail), value=0)
            cm_q_work = nnf.pad(positions_cm, (0, pad_tail), value=0.0)
            bp_q_chunks = bp_q_work.view(batch_size, num_chunks, chunk_len)
            cm_q_chunks = cm_q_work.view(batch_size, num_chunks, chunk_len)
            bp_padded = nnf.pad(
                positions_bp,
                (self.left_window, pad_tail + self.right_window),
                value=0,
            )
            cm_padded = nnf.pad(
                positions_cm,
                (self.left_window, pad_tail + self.right_window),
                value=0.0,
            )
            bp_k_chunks = bp_padded.unfold(1, kv_win, chunk_len)
            cm_k_chunks = cm_padded.unfold(1, kv_win, chunk_len)

        out_macro_chunks: list[torch.Tensor] = []
        for start_c in range(0, num_chunks, self.macro_chunk_batch):
            end_c = min(num_chunks, start_c + self.macro_chunk_batch)
            m_chunks = end_c - start_c
            flat_b = batch_size * m_chunks

            q_m = q_chunks[:, start_c:end_c].reshape(flat_b, n_heads, chunk_len, head_dim)
            k_m = k_chunks[:, start_c:end_c].reshape(flat_b, n_heads, kv_win, head_dim)
            v_m = v_chunks[:, start_c:end_c].reshape(flat_b, n_heads, kv_win, head_dim)

            qv_m = q_valid_chunks[:, start_c:end_c].reshape(flat_b, chunk_len)
            kv_m = k_valid_chunks[:, start_c:end_c].reshape(flat_b, kv_win)

            allowed = window_mask.unsqueeze(0) & kv_m.unsqueeze(1)
            if chrom_q_chunks is not None and chrom_k_chunks is not None:
                cq_m = chrom_q_chunks[:, start_c:end_c].reshape(flat_b, chunk_len, 1)
                ck_m = chrom_k_chunks[:, start_c:end_c].reshape(flat_b, 1, kv_win)
                allowed = allowed & (cq_m == ck_m)

            allowed = torch.where(qv_m.unsqueeze(-1), allowed, self_diag.unsqueeze(0))

            if (
                bp_q_chunks is not None
                and bp_k_chunks is not None
                and cm_q_chunks is not None
                and cm_k_chunks is not None
            ):
                bq_m = bp_q_chunks[:, start_c:end_c].reshape(flat_b, chunk_len)
                bk_m = bp_k_chunks[:, start_c:end_c].reshape(flat_b, kv_win)
                cq_m_cm = cm_q_chunks[:, start_c:end_c].reshape(flat_b, chunk_len)
                ck_m_cm = cm_k_chunks[:, start_c:end_c].reshape(flat_b, kv_win)
                cq_chrom = (
                    None
                    if chrom_q_chunks is None
                    else chrom_q_chunks[:, start_c:end_c].reshape(flat_b, chunk_len)
                )
                ck_chrom = (
                    None
                    if chrom_k_chunks is None
                    else chrom_k_chunks[:, start_c:end_c].reshape(flat_b, kv_win)
                )
                rel_bias = self._compute_bias(
                    bq_m,
                    bk_m,
                    cq_m_cm,
                    ck_m_cm,
                    q_chrom=cq_chrom,
                    k_chrom=ck_chrom,
                    target_dtype=q.dtype,
                )
                neg_inf = torch.full_like(rel_bias, float("-inf"))
                attn_mask_m: torch.Tensor = torch.where(allowed.unsqueeze(1), rel_bias, neg_inf)
            else:
                attn_mask_m = allowed.unsqueeze(1)

            out_m = nnf.scaled_dot_product_attention(
                q_m,
                k_m,
                v_m,
                attn_mask=attn_mask_m,
                dropout_p=dropout_p,
            )
            out_m = out_m * qv_m.to(out_m.dtype)[:, None, :, None]
            out_macro_chunks.append(out_m.view(batch_size, m_chunks, n_heads, chunk_len, head_dim))

        out_all = torch.cat(out_macro_chunks, dim=1)
        out_seq = out_all.transpose(1, 2).reshape(batch_size, n_heads, total_len, head_dim)
        return out_seq[:, :, :seq_len, :]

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
        """Apply O(L * w) local LD-window self-attention over `(B, L, d_model)`."""
        if hidden_states.ndim != 3:
            raise ValueError(
                f"Expected 3D hidden_states (B, L, D), got shape {tuple(hidden_states.shape)}"
            )
        batch_size, seq_len, d_model = hidden_states.shape
        if seq_len < 1:
            raise ValueError("Sequence length L must be >= 1")
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}")

        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.view(batch_size, seq_len, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dropout_p = self.dropout if self.training else 0.0

        if backend == "natten":
            if not self._can_use_natten(
                hidden_states,
                attention_mask=attention_mask,
                positions_bp=positions_bp,
                positions_cm=positions_cm,
                chromosomes=chromosomes,
            ):
                raise RuntimeError(
                    "natten backend requested but unavailable or incompatible with active masks/bias"
                )
            attn_out = self._attention_natten(q, k, v)
        elif backend == "reference":
            attn_out = self._attention_reference(
                q,
                k,
                v,
                attention_mask=attention_mask,
                positions_bp=positions_bp,
                positions_cm=positions_cm,
                chromosomes=chromosomes,
                dropout_p=dropout_p,
            )
        elif backend == "chunked":
            attn_out = self._attention_chunked(
                q,
                k,
                v,
                attention_mask=attention_mask,
                positions_bp=positions_bp,
                positions_cm=positions_cm,
                chromosomes=chromosomes,
                dropout_p=dropout_p,
            )
        elif backend == "auto":
            if self._can_use_natten(
                hidden_states,
                attention_mask=attention_mask,
                positions_bp=positions_bp,
                positions_cm=positions_cm,
                chromosomes=chromosomes,
            ):
                attn_out = self._attention_natten(q, k, v)
            else:
                attn_out = self._attention_chunked(
                    q,
                    k,
                    v,
                    attention_mask=attention_mask,
                    positions_bp=positions_bp,
                    positions_cm=positions_cm,
                    chromosomes=chromosomes,
                    dropout_p=dropout_p,
                )
        else:
            raise ValueError(f"Unknown attention backend: {backend!r}")

        merged = attn_out.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        output = self.out_proj(merged)
        if attention_mask is not None:
            output = output * attention_mask.to(output.dtype).unsqueeze(-1)
        return output
