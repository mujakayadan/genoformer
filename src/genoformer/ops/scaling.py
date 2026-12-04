"""O(L) memory and latency scaling harness for LocalLDWindowAttention and GenoformerBackbone."""

from __future__ import annotations

import math
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import torch

from genoformer.logger import StructuredLogger
from genoformer.model.backbone import GenoformerBackbone
from genoformer.model.config import GenoformerModelConfig
from genoformer.tokenizer.vocab import CHROM_TO_ID, AlleleCode, GRCh38_CHROM_LENGTHS, StateToken

DEFAULT_BIOBANK_SEQ_LENGTHS: Final[tuple[int, ...]] = (100_000, 650_000, 2_000_000)


@dataclass(frozen=True, slots=True)
class ScalingPoint:
    """Memory and latency measurement or analytical bound for one sequence length L."""

    seq_len: int
    window_size: int
    mode: Literal["empirical", "analytical"]
    attention_ops: int
    peak_memory_bytes: int
    bytes_per_locus: float
    latency_ms: float
    ms_per_1k_loci: float


@dataclass(frozen=True, slots=True)
class ScalingReport:
    """Aggregated O(L) scaling verification report across sequence lengths."""

    points: tuple[ScalingPoint, ...]
    memory_linear_r2: float
    memory_per_locus_ratio: float
    is_linear_memory: bool


def _compute_linear_r2(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute coefficient of determination R^2 for a linear fit y ~ a * x + b."""
    if len(xs) < 2 or len(xs) != len(ys):
        return 1.0
    n = float(len(xs))
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    ss_xx = sum((x - mean_x) ** 2 for x in xs)
    ss_yy = sum((y - mean_y) ** 2 for y in ys)
    if ss_xx <= 0.0 or ss_yy <= 0.0:
        return 1.0
    ss_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    slope = ss_xy / ss_xx
    intercept = mean_y - slope * mean_x
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys, strict=True))
    return max(0.0, min(1.0, 1.0 - (ss_res / ss_yy)))


def _summarize_scaling(
    points: Sequence[ScalingPoint],
    *,
    min_r2: float = 0.98,
    max_per_locus_ratio: float = 2.0,
) -> ScalingReport:
    """Evaluate linearity of peak memory across sequence lengths."""
    if not points:
        raise ValueError("At least one scaling point is required")
    xs = [float(p.seq_len) for p in points]
    ys = [float(p.peak_memory_bytes) for p in points]
    r2 = _compute_linear_r2(xs, ys)
    per_locus = [p.bytes_per_locus for p in points]
    min_bpl = max(min(per_locus), 1e-9)
    ratio = max(per_locus) / min_bpl
    is_linear = r2 >= min_r2 and ratio <= max_per_locus_ratio
    return ScalingReport(
        points=tuple(points),
        memory_linear_r2=r2,
        memory_per_locus_ratio=ratio,
        is_linear_memory=is_linear,
    )


def estimate_analytical_scaling(
    seq_lengths: Sequence[int] = DEFAULT_BIOBANK_SEQ_LENGTHS,
    *,
    batch_size: int = 1,
    d_model: int = 256,
    n_heads: int = 8,
    window_size: int = 512,
    chunk_size: int = 256,
    macro_chunk_batch: int = 16,
    n_local_layers: int = 6,
    dtype_bytes: int = 2,
    ops_per_sec: float = 5e12,
    logger: StructuredLogger | None = None,
) -> ScalingReport:
    """Compute exact O(L * w) analytical memory and latency bounds for biobank L values."""
    if not seq_lengths:
        raise ValueError("seq_lengths must not be empty")
    if any(seq_len < 1 for seq_len in seq_lengths):
        raise ValueError("All seq_lengths must be >= 1")

    log = logger if logger is not None else StructuredLogger("genoformer.ops.scaling")
    head_dim = d_model // n_heads
    kv_win = chunk_size + window_size - 1

    points: list[ScalingPoint] = []
    for seq_len in seq_lengths:
        # Stage 1 token activations + QKV projections scale strictly O(B * L * D).
        token_state_bytes = batch_size * seq_len * d_model * dtype_bytes
        qkv_bytes = 3 * token_state_bytes
        # Macro-chunked LocalLDWindowAttention bounds intermediate bias/attention score memory
        # to O(macro_chunk_batch * n_heads * chunk_size * (chunk_size + window_size)).
        active_macro = min(macro_chunk_batch, max(1, math.ceil(seq_len / chunk_size)))
        macro_attn_buffer = (
            batch_size * active_macro * n_heads * chunk_size * kv_win * dtype_bytes * 2
        )
        # Stage 2 block summaries scale O(B * ceil(L / window_size) * D).
        num_blocks = math.ceil(seq_len / window_size)
        stage2_bytes = batch_size * num_blocks * d_model * dtype_bytes

        peak_memory_bytes = token_state_bytes + qkv_bytes + macro_attn_buffer + stage2_bytes
        # Attention + FFN FLOPs per layer scale linearly with L * window_size.
        attn_ops = batch_size * n_local_layers * n_heads * seq_len * window_size
        flops = (
            2 * attn_ops * head_dim + batch_size * n_local_layers * 8 * seq_len * d_model * d_model
        )
        latency_ms = (float(flops) / ops_per_sec) * 1000.0
        bytes_per_locus = float(peak_memory_bytes) / float(seq_len)
        ms_per_1k = (latency_ms / float(seq_len)) * 1000.0

        points.append(
            ScalingPoint(
                seq_len=seq_len,
                window_size=window_size,
                mode="analytical",
                attention_ops=attn_ops,
                peak_memory_bytes=peak_memory_bytes,
                bytes_per_locus=bytes_per_locus,
                latency_ms=latency_ms,
                ms_per_1k_loci=ms_per_1k,
            )
        )

    report = _summarize_scaling(points)
    log.info(
        "Completed analytical O(L) scaling check",
        seq_lengths=list(seq_lengths),
        memory_linear_r2=round(report.memory_linear_r2, 6),
        memory_per_locus_ratio=round(report.memory_per_locus_ratio, 4),
        is_linear_memory=report.is_linear_memory,
    )
    return report


def _make_synthetic_backbone_inputs(
    seq_len: int,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic factorized SNP tensors on target device for scaling benchmarks."""
    gen = torch.Generator().manual_seed(seed)
    chr22_id = CHROM_TO_ID["22"]
    chr22_len = GRCh38_CHROM_LENGTHS["22"]

    states = torch.randint(0, int(StateToken.UNPROBED) + 1, (batch_size, seq_len), generator=gen)
    chrom_ids = torch.full((batch_size, seq_len), chr22_id, dtype=torch.long)
    positions_bp = (
        torch.linspace(
            16_000_000,
            chr22_len - 1_000_000,
            steps=seq_len,
            dtype=torch.long,
        )
        .unsqueeze(0)
        .expand(batch_size, -1)
        .clone()
    )
    positions_cm = (
        torch.linspace(0.5, 65.0, steps=seq_len, dtype=torch.float32)
        .unsqueeze(0)
        .expand(batch_size, -1)
        .clone()
    )
    ref_alleles = torch.full((batch_size, seq_len), int(AlleleCode.A), dtype=torch.long)
    alt_alleles = torch.full((batch_size, seq_len), int(AlleleCode.G), dtype=torch.long)

    return (
        states.to(device),
        chrom_ids.to(device),
        positions_bp.to(device),
        positions_cm.to(device),
        ref_alleles.to(device),
        alt_alleles.to(device),
    )


def benchmark_empirical_scaling(
    seq_lengths: Sequence[int] = (512, 1024, 2048, 4096),
    *,
    batch_size: int = 1,
    d_model: int = 32,
    n_heads: int = 4,
    window_size: int = 64,
    n_local_layers: int = 1,
    n_global_layers: int = 1,
    device: str = "cpu",
    seed: int = 42,
    logger: StructuredLogger | None = None,
) -> ScalingReport:
    """Measure empirical O(L) memory and latency scaling of GenoformerBackbone."""
    if not seq_lengths:
        raise ValueError("seq_lengths must not be empty")
    if any(seq_len < 1 for seq_len in seq_lengths):
        raise ValueError("All seq_lengths must be >= 1")

    log = logger if logger is not None else StructuredLogger("genoformer.ops.scaling")
    target_device = torch.device(device)
    cfg = GenoformerModelConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_local_layers=n_local_layers,
        n_global_layers=n_global_layers,
        window_size=window_size,
        dropout=0.0,
        attention_dropout=0.0,
        use_natten=False,
    )
    torch.manual_seed(seed)
    backbone = GenoformerBackbone(cfg, logger=log).to(target_device)
    backbone.eval()

    points: list[ScalingPoint] = []
    with torch.inference_mode():
        for seq_len in seq_lengths:
            inputs = _make_synthetic_backbone_inputs(
                seq_len,
                batch_size=batch_size,
                device=target_device,
                seed=seed,
            )
            states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles = inputs

            # Warmup for stable allocation & timing.
            _ = backbone(
                states,
                chrom_ids,
                positions_bp,
                positions_cm,
                ref_alleles,
                alt_alleles,
                attention_backend="chunked",
            )

            use_cuda = target_device.type == "cuda" and torch.cuda.is_available()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(target_device)
                torch.cuda.synchronize(target_device)
            else:
                tracemalloc.start()

            t0 = time.perf_counter()
            out = backbone(
                states,
                chrom_ids,
                positions_bp,
                positions_cm,
                ref_alleles,
                alt_alleles,
                attention_backend="chunked",
            )
            if use_cuda:
                torch.cuda.synchronize(target_device)
                peak_bytes = int(torch.cuda.max_memory_allocated(target_device))
            else:
                _, py_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                tensor_bytes = (
                    out.token_states.numel() * out.token_states.element_size()
                    + out.block_states.numel() * out.block_states.element_size()
                    + out.genome_embedding.numel() * out.genome_embedding.element_size()
                )
                peak_bytes = max(tensor_bytes + int(py_peak), tensor_bytes)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            attn_ops = batch_size * n_local_layers * n_heads * seq_len * window_size
            points.append(
                ScalingPoint(
                    seq_len=seq_len,
                    window_size=window_size,
                    mode="empirical",
                    attention_ops=attn_ops,
                    peak_memory_bytes=peak_bytes,
                    bytes_per_locus=float(peak_bytes) / float(seq_len),
                    latency_ms=elapsed_ms,
                    ms_per_1k_loci=(elapsed_ms / float(seq_len)) * 1000.0,
                )
            )

    report = _summarize_scaling(points)
    log.info(
        "Completed empirical O(L) scaling benchmark",
        seq_lengths=list(seq_lengths),
        device=str(target_device),
        memory_linear_r2=round(report.memory_linear_r2, 6),
        memory_per_locus_ratio=round(report.memory_per_locus_ratio, 4),
        is_linear_memory=report.is_linear_memory,
    )
    return report
