# Genoformer Manuscript Revision Log

Tracks revisions of the LaTeX paper (`paper/main.tex`) alongside repository milestones and architecture updates.

| Revision | Date | Scope | Key Changes |
| --- | --- | --- | --- |
| `v0.1.0-draft` | 2026-12-04 | Initial specification & study | Problem formulation, cross-chip SNP tokenization design, factorized coordinate/genetic-map embeddings, multi-task heads (imputation, phasing, global/local ancestry, IBD relatedness, polygenic risk), and 6 structured challenge arms against SOTA baselines. |
| `v0.1.1-draft` | 2026-12-04 | Prose & typography polish | Elevated academic register across all sections, removed em-dashes, standardized baseline terminology, and aligned milestone evaluation status. |
| `v0.2.0-draft` | 2026-12-04 | M4 FSDP & harness tables | Added PyTorch FSDP + activation checkpointing (`configs/phase2_fsdp.toml`), reproducible Challenge Arm A–F LaTeX table generation (`paper/generated/arm_*.tex`), and updated Section 4.1. |
| `v0.3.0-draft` | 2026-12-06 | Phase 1 chr22 empirical baseline | Added `paper/generated/nygc_chr22_results.tex` and Section 4.2 reporting Phase 1 single-GPU (RTX 5070) NYGC 30x GRCh38 chr22 empirical results across Arms A, B, D, and E. |
| `v0.4.0-draft` | 2026-12-06 | HGDP+1kG transfer & scaled chr22 | Added `paper/generated/hgdp_1kg_results.tex` and Section 4.3 reporting zero-shot NYGC -> HGDP+1kG (7 regions including OOD CSA/MID/OCE) and scaled 8,192-SNP multi-region HGDP+1kG validation (Arms A--F, per-region breakdown, and PGS Catalog probes). |
| `v0.5.0-draft` | 2026-12-06 | Direct alignment, block PRS & chr20--22 | Added `paper/generated/multichr_v050_results.tex` and Section 4.4 reporting native 4,096-locus evaluation (`--n-loci 4096`), `embedding_cosine_weight=2.0` (Arm E pass at 0.9672), `block_states` dual-ridge PRS (Arm F AUROC 0.6014, +0.1211 non-EUR delta vs. LDpred2), and 24,576-SNP chr20--22 training (`step_00006000`). |
| `v0.6.0-draft` | 2026-12-07 | Overnight 15k-step chr20--22 results | Updated Section 4.4 and `paper/generated/multichr_v050_results.tex` with overnight `step_00015000` results (`Arm B SER=0.2078`, `Arm A R2=0.1632 / concordance=0.5259`, `Arm D macro_f1=0.2186`, `Arm E 0.9606`, `Arm F R2=0.0179 / AUROC=0.6007`, and `PGS000012` `R2=0.0616 / AUROC=0.6784`). |
