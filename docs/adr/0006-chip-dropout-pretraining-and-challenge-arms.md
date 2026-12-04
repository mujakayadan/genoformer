# 0006. Enforce chip-dropout pretraining and six quantitative challenge arms

## Status

Proposed

## Context

To claim validity as a foundation model, Genoformer must not merely work in isolation—it must beat or match specialized SOTA systems across every core task and prove chip-invariance across 23andMe, AncestryDNA, and FamilyTreeDNA probe masks.

## Decision

1. **Multi-chip self-supervised pretraining:** During pretraining, randomly apply both unstructured high-ratio masking (50–95%) and **structured real-world chip masks** (23andMe v3/v4/v5, AncestryDNA v1/v2, FTDNA, and Omni2.5) so the same individual's representations remain invariant across arrays.
2. **Six mandatory challenge arms** tracked in CI/benchmark harnesses (`E-06`):
   - **Arm A (Imputation):** vs. `Beagle 5.4` & `STICI` & `GenoBERT` (R² / concordance stratified by MAF & ancestry).
   - **Arm B (Phasing):** vs. `SHAPEIT5` & `Beagle 5.4` (switch error rate & flip error rate on 1000G trios / male chrX synthetic diploids).
   - **Arm C (Global Ancestry):** vs. `Neural ADMIXTURE` & classical `ADMIXTURE` (cross-entropy / L1 error & runtime).
   - **Arm D (Local Ancestry Inference):** vs. `Gnomix` & `RFMix` (per-SNP accuracy on simulated multi-way admixed haplotypes and intracontinental admixture).
   - **Arm E (Cross-Chip Consistency & IBD Relatedness):** 23andMe v5 vs. AncestryDNA v2 same-sample embedding cosine similarity, LAI concordance, and kinship degree F1 vs. `KING` / `hap-ibd`.
   - **Arm F (Polygenic Risk / Epistasis):** vs. `LDpred2` / linear PRS & `PRSformer` / `G2PT` (AUROC / R² across ancestry groups on simulated + public biobank-style traits).

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Benchmark only masked-token loss (perplexity) | Fast to compute | Perplexity does not measure switch error, LAI boundary precision, or cross-ancestry PRS fairness | Insufficient scientific rigor |
| Compare only against naive MLP/CNN baselines | Easy to beat | Unconvincing to genomics community | Must beat domain SOTA (`Beagle 5.4`, `SHAPEIT5`, `Gnomix`, `Neural ADMIXTURE`) |

## Consequences

Every model milestone requires passing automated evaluation harnesses across all six challenge arms with reproducible fixed seeds and published JSON/LaTeX benchmark tables.
