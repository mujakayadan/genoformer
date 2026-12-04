# Genoformer Manuscript Revision Log

Tracks revisions of the LaTeX paper (`paper/main.tex`) alongside repository milestones and architecture updates.

| Revision | Date | Scope | Key Changes |
| --- | --- | --- | --- |
| `v0.1.0-draft` | 2026-12-04 | Initial specification & study | Problem formulation, cross-chip SNP tokenization design, factorized coordinate/genetic-map embeddings, multi-task heads (imputation, phasing, global/local ancestry, IBD relatedness, polygenic risk), and 6 structured challenge arms against SOTA baselines. |
| `v0.1.1-draft` | 2026-12-04 | Prose & typography polish | Elevated academic register across all sections, removed em-dashes, standardized baseline terminology, and aligned milestone evaluation status. |
| `v0.2.0-draft` | 2026-12-04 | M4 FSDP & harness tables | Added PyTorch FSDP + activation checkpointing (`configs/phase2_fsdp.toml`), reproducible Challenge Arm A–F LaTeX table generation (`paper/generated/arm_*.tex`), and updated Section 4.1. |
