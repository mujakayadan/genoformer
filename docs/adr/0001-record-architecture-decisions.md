# 0001. Record architecture decisions

## Status

Accepted

## Context

Genoformer spans cross-chip SNP tokenization, multi-task genomic transformer architecture, synthetic population-genetic data pipelines, distributed training, and scientific benchmarking against classical and neural baselines. Significant design choices carry long-term consequences for licensing, reproducibility, memory scaling, and downstream accuracy.

## Decision

Record every significant architectural decision in `docs/adr/NNNN-<decision>.md` using the standard ADR template (Status, Context, Decision, Alternatives considered, Consequences) and index them in `ARCHITECTURE.md` §17. New ADRs start as `Proposed` and move to `Accepted` upon review. When a decision changes, update the ADR in place to reflect the current state rather than appending historical logs.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Inline decisions in `ARCHITECTURE.md` only | Single file to read | Alternatives and trade-offs bloat the main design doc | Harder to review individual technical choices |
| Wiki or external docs | Easy ad-hoc edits | Drifts from code, PR reviews, and `architecture_check` | Breaks repository self-containment and GitOps |

## Consequences

Every non-trivial architecture change arrives in a pull request paired with an updated or new ADR and `ARCHITECTURE.md` entry, enforced by `architecture_check`.
