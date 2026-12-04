# 0005. Decouple single-genome task heads from bi-encoder IBD relatedness search

## Status

Accepted

## Context

Genoformer must steer five core downstream use cases: (1) genotype imputation, (2) haplotype phasing, (3) global & local ancestry inference (GA/LAI), (4) disease / polygenic risk prediction (PRS), and (5) pairwise relatedness / IBD segment matching (FamilyTreeDNA / cousin matching). While tasks 1–4 operate on a single individual's genome, relatedness requires comparing an input genome against `N = 10^4–10^7` database profiles.

## Decision

Implement modular task heads on the shared backbone:
1. **Token-level heads:** Masked Genotype Imputation (allele dosage logits), Haplotype Phase Head (switch/phase orientation logits over heterozygous sites), and Local Ancestry Head (per-window/per-SNP population posterior + lightweight CRF/HMM transition smoother).
2. **Genome-level heads:** Global Ancestry Dirichlet/simplex head and Disease/PRS non-linear phenotype head (supporting covariate conditioning).
3. **Bi-encoder IBD & Relatedness Head:** Project fixed genetic-map windows (~1–2 cM) from each phased/pseudo-phased haplotype into L2-normalized metric embeddings stored in `Qdrant` (or FAISS/Annoy locally), enabling `O(log N)` approximate nearest-neighbor candidate retrieval followed by exact pairwise segment verification.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Cross-encoder taking two concatenated 650k genomes | Can attend directly between pairs | `O(N)` per query; impossible to search 1M-user genealogy databases | Does not scale to real-world relative matching |
| Separate single-task models per task | Easier per-task tuning | Loses shared haplotype/LD inductive transfer; duplicates inference cost | Contradicts foundation-model goal |

## Consequences

- Single forward pass extracts imputation, phasing, GA, LAI, PRS, and compact haplotype embeddings (~0.5–1.0 MB per genome).
- Multi-task gradient balancing (uncertainty weighting or dynamic task sampling) is required in Stage 2 fine-tuning (`E-05`).
