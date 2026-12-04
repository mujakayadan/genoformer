# 0004. Use hierarchical local-LD neighborhood attention with cM-aware relative bias

## Status

Proposed

## Context

Whole-genome SNP arrays contain 400k–700k loci, and imputed/WGS panels span 6M+ common polymorphic sites. Standard `O(L^2)` transformer self-attention exceeds GPU memory past ~8k–32k tokens. Meanwhile, linkage disequilibrium (LD) decays sharply over ~0.5–2.0 cM and resets at recombination hotspots, while global ancestry and epistasis require chromosome- and genome-wide aggregation.

## Decision

Adopt a two-stage hierarchical encoder backbone:
1. **Stage 1 (Local LD-Block Encoder):** Sliding-window / Neighborhood Attention (`natten` 0.21.7 or Flash-backed block-local attention, `O(L)` complexity) over chromosome chunks of 512–2,048 loci with **continuous relative positional bias parameterized by `(Δlog_bp, ΔcM)`** rather than integer token index alone.
2. **Stage 2 (Chromosome & Genome Aggregator):** Cross-attention / Perceiver-style pooling of LD-block summary tokens (`[CLS_block]`) per chromosome arm into a compact whole-genome representation (`L_blocks ≈ 1,000–2,048` tokens, tractable with full self-attention).

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Pure flat `O(L^2)` BERT over 650k tokens | Exact global attention | Memory `O(L^2)` impossible on 1–8 GPUs | Hardware intractable at genome scale |
| Fixed 128-token non-overlapping chunks (without cM bias) | Simple implementation | Splits tightly linked LD blocks at arbitrary index boundaries; ignores recombination hotspots | Degrades local ancestry and phasing across hotspots |
| Pure State Space Model (Mamba/Hyena) only | Linear `O(L)` complexity | Less mature bidirectional masked reconstruction for unordered/masked array probes | Local bidirectional attention excels at genotype MLM |

## Consequences

- Phase 1 trains cleanly on 1–8 GPUs (DDP) over chromosome windows and genome summaries; Phase 2 scales to multi-node FSDP.
- Note that `natten` (`0.21.7`, MIT on GitHub, no SPDX metadata on PyPI) requires verifying license file inclusion and providing a pure PyTorch SDPA block-sparse fallback (`T-011`) for CPU/macOS/Windows dev environments where CUDA `natten` kernels are unavailable.
