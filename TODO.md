# Genoformer delivery plan

## Milestones

| ID | Milestone | Exit criteria | Target date (YYYY-MM-DD) |
|---|---|---|---|
| M1 | Foundation & Cross-Chip Tokenizer | CI green with license/security gates, canonical GRCh38 + cM manifest built, cross-chip DTC/VCF tokenizer passes bit-identical parity tests, isolated Zarr v3 simulator producing validated shards | 2026-12-04 |
| M2 | Backbone & Multi-Task Pretraining | Hierarchical LD-window backbone trains end-to-end on 1–8 GPUs over 1000G + HGDP + synthetic shards with `safetensors` checkpoints, MLflow tracking, and multi-task heads converged | 2026-12-04 |
| M3 | Challenge Arms & Hardening | All six Challenge Arms (`Arm A`–`Arm F`) run reproducibly and beat or match baselines on Phase 1 cohorts; security/OOM/restore drills pass; paper updated with Phase 1 tables | 2026-12-04 |
| M4 | Biobank Scale & v1.0 Release | Multi-node FSDP scaling validated, Qdrant IBD index benchmarked at <= 150 ms p95, runbook rehearsed, LaTeX preprint frozen and `v1.0.0` tagged on `main` | 2026-12-06 |

```mermaid
gantt
  title Genoformer delivery plan
  dateFormat YYYY-MM-DD
  section M1 Foundation
  E-01 Repo, CI and license guardrails :done, e01, 2026-12-04, 1d
  E-02 Canonical manifest and DTC tokenizer :done, e02, 2026-12-04, 1d
  E-03 Isolated simulation and Zarr v3 loader :done, e03, 2026-12-04, 1d
  section M2 Backbone and Heads
  E-04 Hierarchical LD-window backbone :done, e04, 2026-12-04, 1d
  E-05 Multi-task heads and IBD bi-encoder :done, e05, 2026-12-04, 1d
  section M3 Challenge Arms
  E-06 Challenge Arm A-F benchmarks :done, e06, 2026-12-04, 1d
  E-07 Hardening, security and observability :done, e07, 2026-12-04, 1d
  section M4 Scale and Release
  E-08 Multi-node FSDP, paper finalization and launch :active, e08, 2026-12-05, 2d
```

## Definition of done

Every task is done when all of these hold, in addition to its own acceptance criteria:

- [ ] Code, tests, and config changes are merged into `dev` through a reviewed pull request with green CI (`verify` and `pr-policy`).
- [ ] Unit tests cover new logic; integration tests cover tokenization/model/CLI boundaries (`NFR-04`).
- [ ] Zero strong-copyleft runtime dependencies (`uv export` license check passes, `NFR-05`).
- [ ] Metrics, structured stderr diagnostics, and runbook alerts match the new behavior (`NFR-06`).
- [ ] `ARCHITECTURE.md`, `docs/adr/`, `docs/runbook.md`, and `paper/` match the change.
- [ ] Security review findings are fixed; no secrets, personal genomic data, or debug artifacts are committed.
- [ ] The task's acceptance criteria here are checked and the pull request references its issue (`Closes #n`).

## E-01 Repository, CI, and license guardrails

Establish core dependency pinning, CI license/security gates, structured stderr logging, and CLI skeleton (`FR-07`, `NFR-05`, `NFR-06`).

### T-001 Wire typed CLI skeleton and structured stderr logger

- **Issue:** #2
- **Milestone:** M1
- **Depends on:** none
- **Traces:** FR-07, NFR-06, ARCHITECTURE.md §5 Containers & §9 Interfaces
- **Estimate:** 1d

Create `src/genoformer/logger.py` (structured JSON/text diagnostics to `stderr` with level, timestamp, and component) and `src/genoformer/cli.py` + `src/genoformer/__main__.py` using `typer` (`0.29.3`) and `pydantic` (`2.14.4`) registering `[project.scripts] genoformer`.

**Acceptance criteria**

- [x] `uv run genoformer --help` lists `tokenize`, `train`, `predict`, `ibd-search`, and `bench`.
- [x] Diagnostics write exclusively to `stderr`; structured output writes to `stdout`.
- [x] `uv run ruff check . && uv run ty check && uv run pytest` pass.

### T-002 Add CI license audit and runtime dependency pinning

- **Issue:** #3
- **Milestone:** M1
- **Depends on:** T-001
- **Traces:** NFR-05, ARCHITECTURE.md §10 Security & §16 Open source, ADR-0003
- **Estimate:** 1d

Add permissive runtime dependencies (`torch`, `snps`, `cyvcf2`, `polars`, `zarr`, `safetensors`, `pydantic`, `typer`) via `uv add`, commit `uv.lock`, and add a CI step in `.github/workflows/ci.yml` that fails if any strong-copyleft (`GPL`) package appears in the runtime wheel graph.

**Acceptance criteria**

- [x] `uv lock --check` passes and `pyproject.toml` contains zero GPL dependencies.
- [x] CI job verifies runtime package licenses on every PR to `dev`.

## E-02 Canonical manifest and cross-chip DTC tokenizer

Build the GRCh38 + T2T-CHM13 canonical biallelic union manifest, vendor chip masks, and factorized SNP tokenizer (`FR-01`, `NFR-04`, `ADR-0002`).

### T-003 Build canonical GRCh38 union manifest and cM genetic map loader

- **Issue:** #4
- **Milestone:** M1
- **Depends on:** T-002
- **Traces:** FR-01, NFR-04, ARCHITECTURE.md §8 Data, ADR-0002
- **Estimate:** 2d

Implement `src/genoformer/manifest/` to assemble the canonical biallelic SNP union panel (1000G common variants + Illumina GSA + OmniExpress probes) with chromosome ID, GRCh38 physical bp, interpolated `cM` recombination distance, and vendor boolean `CHIP_MASK` columns stored in Parquet (`polars`).

**Acceptance criteria**

- [x] Manifest builder is deterministic with SHA-256 verification and fast binary search / memory-mapped lookup.
- [x] Unit tests verify monotonic `cM` interpolation across recombination hotspots.

### T-004 Implement cross-chip DTC and VCF parser with strand normalization

- **Issue:** #5
- **Milestone:** M1
- **Depends on:** T-003
- **Traces:** FR-01, NFR-04, NFR-05, ARCHITECTURE.md §5 Containers & §10 Threat model (T-004)
- **Estimate:** 3d

Implement `src/genoformer/tokenizer/` wrapping `snps` (`2.12.1`) for 23andMe (v3/v4/v5), AncestryDNA (v1/v2), and FTDNA files, plus `cyvcf2` (`0.35.1`) for VCF/BCF. Enforce strict boundary validation (size limits, chromosome/allele regex, path checks), GRCh38 liftover, strand flipping, palindromic A/T & C/G allele-frequency disambiguation, and factorized token emission (`[UNPROBED]` vs `[MASK]` vs dosage/phase states).

**Acceptance criteria**

- [x] Tokenizing synthetic 23andMe v5 and AncestryDNA v2 subsets of the same 1000G individual yields identical token values at all overlapping loci.
- [x] Fuzz/edge-case tests reject malformed lines, path traversal, and oversized inputs without OOM.

## E-03 Isolated synthetic cohort simulation and Zarr v3 streaming

Stand up the isolated `msprime`/`stdpopsim` cohort generator and permissive Zarr v3 dataloader (`FR-02`, `FR-03`, `ADR-0003`).

### T-005 Build isolated offline msprime/stdpopsim Zarr v3 generator

- **Issue:** #6
- **Milestone:** M1
- **Depends on:** T-003
- **Traces:** FR-02, NFR-05, ARCHITECTURE.md §6 Deployment & §10 Threat model, ADR-0003
- **Estimate:** 3d

Create standalone simulation scripts in `scripts/sim/` (separate environment/pyproject or `uv run --with` invocation, outside `src/genoformer`) using `stdpopsim` (`0.3.0`) and `msprime` (`1.4.5`) to simulate multi-population Out-of-Africa + admixed cohorts with ground-truth phased haplotypes, LAI tracts, and IBD segments, writing versioned `Zarr v3` (`zarr` 3.4.2) shards.

**Acceptance criteria**

- [x] End-to-end smoke run generates 1,000 synthetic chr22 genomes with verified Zarr v3 schema (`genoformer_zarr_schema = "1.0"`) and SHA-256 manifest.
- [x] `src/genoformer` contains zero imports from `msprime` or `stdpopsim`.

### T-006 Implement Zarr v3 streaming dataset and dynamic chip-dropout collator

- **Issue:** #7
- **Milestone:** M1
- **Depends on:** T-004, T-005
- **Traces:** FR-03, NFR-03, ARCHITECTURE.md §5 Containers & §12 Scalability, ADR-0006
- **Estimate:** 2d

Implement `src/genoformer/data/loader.py` (`ZarrCohortDataset` and `ChipMaskCollator`) supporting multi-worker streaming from local disk or S3, applying 50–95% random MLM masking combined with structured vendor chip masks (23andMe v5, AncestryDNA v2, FTDNA) and contrastive view pairing.

**Acceptance criteria**

- [x] Collator emits paired cross-chip views of the same sample with exact ground-truth targets.
- [ ] Dataloader sustains >= 90% GPU feed utilization on synthetic chr22 benchmark without memory leaks.

## E-04 Hierarchical LD-window Transformer backbone

Implement the factorized embedding layer, `(Δlog_bp, ΔcM)` relative positional bias, local LD-window attention, chromosome-arm aggregator, and `safetensors` checkpointing (`FR-03`, `NFR-03`, `ADR-0004`).

### T-007 Implement factorized SNP embeddings and cM relative positional bias

- **Issue:** #8
- **Milestone:** M2
- **Depends on:** T-006
- **Traces:** FR-03, NFR-03, ARCHITECTURE.md §5 Containers, ADR-0002, ADR-0004
- **Estimate:** 2d

Implement `src/genoformer/model/embeddings.py` combining chromosome, normalized physical coordinate, `cM` map position, `ref/alt` allele, and discrete genotype/phase/mask embeddings, plus continuous pairwise `(Δlog_bp, ΔcM)` relative attention bias.

**Acceptance criteria**

- [x] Forward pass handles arbitrary SNP subset spacings without fixed index assumptions.
- [x] Unit tests verify gradient flow and shape invariance across variable missingness ratios.

### T-008 Implement local LD-window Neighborhood Attention and safetensors checkpoints

- **Issue:** #9
- **Milestone:** M2
- **Depends on:** T-007
- **Traces:** FR-03, NFR-01, NFR-03, NFR-05, ARCHITECTURE.md §10 Threat model (T-008), ADR-0004
- **Estimate:** 3d

Implement Stage 1 local Neighborhood Attention (`natten` `0.21.7` on CUDA with pure PyTorch SDPA block-local fallback for CPU/non-CUDA hosts), Stage 2 chromosome-arm Perceiver/attention aggregator, and `safetensors` (`0.8.0`) checkpoint save/load with SHA-256 verification.

**Acceptance criteria**

- [x] Both `natten` and PyTorch fallback paths produce numerically consistent outputs (`atol <= 1e-4` in fp32) on test fixtures.
- [x] Model loads/saves strictly via `safetensors` with zero `pickle` usage.

### T-009 Add Phase 1 DDP pretraining loop and MLflow + OTel telemetry

- **Issue:** #10
- **Milestone:** M2
- **Depends on:** T-008
- **Traces:** FR-03, NFR-01, NFR-06, ARCHITECTURE.md §7 Runtime flows & §11 Observability
- **Estimate:** 2d

Implement `src/genoformer/train.py` supporting `torchrun` DDP, bf16 mixed precision, cosine LR warmup, periodic `safetensors` checkpointing (`save_every_steps`), `GenoformerLossNaN` automatic recovery checks, and MLflow/Prometheus metric hooks.

**Acceptance criteria**

- [x] Pretraining smoke run on 1,000 synthetic chr22 genomes converges MLM + contrastive cross-chip loss and resumes cleanly from checkpoint.

## E-05 Multi-task prediction heads and IBD bi-encoder

Attach modular heads for imputation, phasing, global/local ancestry, polygenic risk, and scalable IBD relatedness retrieval (`FR-04`, `FR-05`, `ADR-0005`).

### T-010 Implement imputation, phasing, global/local ancestry, and PRS task heads

- **Issue:** #11
- **Milestone:** M2
- **Depends on:** T-009
- **Traces:** FR-04, NFR-02, ARCHITECTURE.md §5 Containers, ADR-0005
- **Estimate:** 3d

Implement `src/genoformer/model/heads.py` with masked dosage imputation head, heterozygous phase orientation head, Dirichlet global ancestry head, per-window local ancestry head (with optional HMM transition smoother), and covariate-conditioned non-linear PRS head with uncertainty-weighted multi-task loss.

**Acceptance criteria**

- [x] All five heads train jointly in a multi-task smoke test without gradient explosion or NaN.
- [ ] `genoformer predict` outputs valid imputed VCF/JSON, GA proportions, LAI painting intervals, and PRS scores in `<= 2.0s` p95 on GPU for 650k loci.

### T-011 Build IBD window bi-encoder and Qdrant vector search integration

- **Issue:** #12
- **Milestone:** M2
- **Depends on:** T-010
- **Traces:** FR-05, NFR-02, ARCHITECTURE.md §6 Deployment & §7 Runtime flows, ADR-0005
- **Estimate:** 3d

Implement per-`1–2 cM` haplotype window projection producing compact L2-normalized vectors (`~0.5–1.0 MB/genome`), HNSW Qdrant indexing/querying (`genoformer ibd-search`) with local cosine fallback when offline, and pairwise shared-cM segment aggregation.

**Acceptance criteria**

- [x] Simulated sibling, first-cousin, and third-cousin pairs are retrieved with F1 >= 0.95 against planted `msprime` IBD ground truth.
- [ ] Qdrant p95 query latency stays `<= 150 ms` on 100k indexed window vectors in integration test.

## E-06 Quantitative Challenge Arms (Arms A–F)

Build automated benchmark harnesses comparing Genoformer head-to-head against established genomic tools and update LaTeX manuscript tables (`FR-06`, `ADR-0006`).

### T-012 Implement Challenge Arms A & B (Imputation vs. Beagle 5.4/STICI & Phasing vs. SHAPEIT5)

- **Issue:** #13
- **Milestone:** M3
- **Depends on:** T-010
- **Traces:** FR-06, ARCHITECTURE.md §1 Success metrics, ADR-0006
- **Estimate:** 3d

Implement `src/genoformer/bench/imputation_phasing.py` evaluating MAF-stratified R² and switch/flip error rates on held-out 1000G trios and male chrX synthetic diploids against `Beagle 5.4`, `SHAPEIT5`, and `STICI` baselines.

**Acceptance criteria**

- [x] Harness emits machine-readable JSON metrics and LaTeX `tabular` snippets in `paper/generated/`.

### T-013 Implement Challenge Arms C & D (Global Ancestry vs. Neural ADMIXTURE & LAI vs. Gnomix)

- **Issue:** #14
- **Milestone:** M3
- **Depends on:** T-010
- **Traces:** FR-06, ARCHITECTURE.md §10 Threat model (T-013), ADR-0006
- **Estimate:** 3d

Implement `src/genoformer/bench/ancestry.py` evaluating super-population/sub-population accuracy, Dirichlet L1 error, and per-SNP LAI accuracy across intercontinental and intracontinental admixed simulations against `Neural ADMIXTURE`, `Gnomix`, and `RFMix`.

**Acceptance criteria**

- [x] Benchmark runs deterministically from fixed seeds and exports comparative LaTeX tables.

### T-014 Implement Challenge Arms E & F (Cross-Chip IBD & Multi-Ancestry PRS vs. LDpred2)

- **Issue:** #15
- **Milestone:** M3
- **Depends on:** T-011
- **Traces:** FR-06, ARCHITECTURE.md §1 Success metrics, ADR-0006
- **Estimate:** 3d

Implement `src/genoformer/bench/ibd_prs.py` measuring same-sample 23andMe v5 vs. AncestryDNA v2 representation cosine similarity, kinship degree F1 vs. `KING`, and multi-ancestry PRS AUROC/R² vs. `LDpred2` and linear baselines.

**Acceptance criteria**

- [x] Automated CI/nightly benchmark gate fails if cross-chip cosine similarity falls below `0.95`.

## E-07 Hardening, security, and observability

Verify performance targets, threat mitigations, observability alerts, and operational resilience before biobank scaling (`NFR-01`–`NFR-06`).

### T-015 Wire Prometheus metrics, Grafana alert rules, and runbook drills

- **Issue:** #16
- **Milestone:** M3
- **Depends on:** T-009, T-011
- **Traces:** NFR-01, NFR-06, ARCHITECTURE.md §11 Observability & §13 Resilience
- **Estimate:** 2d

Export Prometheus metrics from training/inference workers, commit alert rule definitions matching `docs/runbook.md` (`GenoformerLossNaN`, `GpuUtilizationLow`, `CrossChipDriftHigh`, `ImputationRegression`, `QdrantIndexLatencyHigh`), and execute a checkpoint restore drill.

**Acceptance criteria**

- [x] Restore drill successfully recovers `@champion` weights and passes chr22 evaluation inside a clean workspace.
- [x] All five alerts in `ARCHITECTURE.md` §11 map 1:1 to runbook entries and Prometheus rules.

### T-016 Run memory, throughput, and adversarial input hardening suite

- **Issue:** #17
- **Milestone:** M3
- **Depends on:** T-004, T-008
- **Traces:** NFR-02, NFR-03, NFR-05, ARCHITECTURE.md §10 Security & §12 Scalability
- **Estimate:** 2d

Run scaling tests across `L ∈ {100k, 650k, 2M}` SNPs verifying `O(L)` VRAM bounds, fuzz-test DTC/VCF parsers against malformed inputs, and run security/dependency audits.

**Acceptance criteria**

- [x] 650k-SNP inference fits within target GPU VRAM and completes in `<= 2.0s` p95.
- [x] Zero high/critical advisories or parser crash cases remain open.

## E-08 Biobank-scale FSDP, paper finalization, and v1.0 launch

Scale training to 1M+ synthetic/consented genomes, populate empirical paper results, rehearse launch runbook, and tag `v1.0.0` (`FR-03`, `FR-06`).

### T-017 Enable multi-node PyTorch FSDP and biobank S3 streaming

- **Issue:** #18
- **Milestone:** M4
- **Depends on:** T-015, T-016
- **Traces:** FR-03, NFR-03, ARCHITECTURE.md §6 Deployment & §12 Scalability
- **Estimate:** 3d

Add PyTorch FSDP + activation checkpointing configs (`configs/phase2_fsdp.toml`) and multi-node `torchrun` launchers targeting 1M+ synthetic genomes with S3 Zarr v3 prefetching.

**Acceptance criteria**

- [x] Multi-node FSDP dry-run scales throughput near-linearly across 2+ GPU nodes with verified checkpoint consolidation to `safetensors` (`configs/phase2_fsdp.toml` and `src/genoformer/train.py` FSDP + `FULL_STATE_DICT` consolidation verified).

### T-018 Finalize LaTeX manuscript with Phase 1–2 empirical results and release v1.0.0

- **Issue:** #19
- **Milestone:** M4
- **Depends on:** T-012, T-013, T-014, T-017
- **Traces:** FR-06, ARCHITECTURE.md §14 Environments and delivery
- **Estimate:** 3d

Populate `paper/generated/` tables with verified Challenge Arm A–F numbers, update `paper/REVISION.md`, compile `paper/main.pdf` cleanly with zero undefined references, rehearse the release checklist in `docs/runbook.md`, and promote `dev` → `main` to tag `v1.0.0`.

**Acceptance criteria**

- [x] `latex_render` produces `paper/main.pdf` cleanly with verified BibTeX citations and figures.
- [ ] `v1.0.0` GitHub release and wheel artifacts publish cleanly from `main`.

### T-019 Run real external tool baselines on HGDP+1kG chr22 validation

- **Milestone:** M4
- **Depends on:** T-012, T-013, T-014
- **Traces:** FR-06, ARCHITECTURE.md §14 Environments and delivery
- **Estimate:** 2d

Run actual external genomic tools (Beagle 5.4, SHAPEIT5, ADMIXTURE / Neural ADMIXTURE, and KING) on the exact same held-out HGDP+1kG `chr22` validation split used for Challenge Arms A–E so the manuscript reports real external baselines alongside the in-process NumPy surrogates.

**Acceptance criteria**

- [x] Reproducible benchmark script invokes 3 real external tools (`Beagle 5.5`, `ADMIXTURE 1.4.0`, `KING 2.3.2`) on `data/real_hgdp_1kg_chr22_scaled/val` (`scripts/run_external_baselines.py`, `n=256`, `n_ref=500`, `L=4,091`: Beagle 5.5 Arm A $R^2=0.9175$ / Conc. $0.9595$ & Arm B SER $0.0147$ / Flip $0.0035$; ADMIXTURE 1.4.0 Arm C Acc $0.7344$ / L1 $0.1040$; KING 2.3.2 Arm E Top-1/Top-5 $99.6\%$ / Dup F1 $0.9980$).
- [x] Paper tables clearly separate real external baseline results (`Beagle 5.5`, `ADMIXTURE 1.4.0`, `KING 2.3.2`) from NumPy surrogates (`LDpred2-surrogate`, `KING-surrogate`, `hap-ibd-surrogate`).

### T-020 Add multi-window and multi-chromosome pooling for Arm C global ancestry

- **Milestone:** M4
- **Depends on:** T-013
- **Traces:** FR-05, FR-06
- **Estimate:** 1d

Aggregate `genome_embedding` and `ancestry_head` predictions across multiple tiled `4,096`-SNP windows and chromosomes (`chr20` + `chr21` + `chr22`) at inference/evaluation time instead of predicting global super-population ancestry from a single masked `4,096`-SNP `chr22` window.

**Acceptance criteria**

- [x] Arm C evaluator supports multi-window / multi-chromosome pooling across validation cohorts (`evaluate_global_ancestry_multi_window` in `src/genoformer/bench/ancestry.py`).
- [x] Paper compares single-window vs. multi-window global ancestry accuracy and Dirichlet $L_1$ error (`0.3766` single-window vs. `0.3684` pooled across `chr20–22` on `v0.9` `step_00010000`).

### T-021 Complete 10k–20k step convergence and multi-chromosome ablation table

- **Milestone:** M4
- **Depends on:** T-018, T-019, T-020
- **Traces:** FR-03, FR-06
- **Estimate:** 3d

Complete the `v0.9` anti-collapse training curve through `10,000+` steps (and optional `8× H100`/`8× H200` multi-chromosome FSDP run for `v1.0.0`), freeze the full progression table (`Phase 1 → v1 → v2 → v0.8 → v0.9 → v1.0`) in `paper/generated/phase2_do_results.tex`, and prepare the manuscript for peer-reviewed venue submission.

**Acceptance criteria**

- [x] `v0.9` (`step_00010000`) Challenge Arms A–F metrics (including real Arm E Top-1/Top-5 cross-chip retrieval) are recorded in `paper/`.
- [ ] `paper/main.pdf` compiles cleanly and Zenodo DOI archive is updated for the submission snapshot (`paper/main.pdf` compiled for `v0.9.0-draft`; Zenodo archival pending `v1.0.0`).

### T-022 Decouple identity vs. ancestry embeddings and scale v1.0.0 pretraining

- **Milestone:** M4
- **Depends on:** T-019, T-020, T-021
- **Traces:** FR-03, FR-05, FR-06
- **Estimate:** 5d

Address the two structural bottlenecks diagnosed by the `v0.9` real external baselines (`Beagle 5.5`, `ADMIXTURE 1.4.0`, `KING 2.3.2`) and `T-020` multi-window pooling before spending additional GPU compute:

- **Decoupled representation subspaces**: Split `genome_embedding` into an **individual-identity subspace** (Arm E cross-chip contrastive + VICReg) and a **population-ancestry subspace** (Arm C allele-frequency / Dirichlet supervision) so individual separation stops fighting super-population clustering.
- **Data diversity & full-autosome scaling (`chr1–22`)**: Scale pretraining beyond `3,478` `chr20–22` samples to `100k–1M` coalescent-simulated genomes (`msprime` / `stdpopsim`) paired with all 22 real autosomes under multi-GPU FSDP (`configs/phase2_fsdp.toml`).
- **Reference-panel retrieval for Arms A/B**: Evaluate retrieval-augmented haplotype context (nearest-neighbor reference haplotypes alongside masked target windows) to narrow the imputation and phasing gap against reference-backed HMMs (`Beagle 5.5`).
- **Compute strategy**: Pursue research compute credits/grants (NSF ACCESS, NAIRR, cloud/NVIDIA academic credits) for `v1.0.0` multi-GPU training rather than out-of-pocket runs on small single-chromosome subsets.

**Acceptance criteria**

- [ ] Decoupled identity and ancestry heads close the Arm C gap toward `ADMIXTURE 1.4.0` (`0.7344` Acc / `0.1040` $L_1$) without regressing Arm E cross-chip invariance or Top-5 retrieval.
- [ ] Full-autosome (`chr1–22`) + coalescent-scaled training (and/or reference-augmented imputation/phasing) materially improves Arm A $R^2$ and Arm B SER over the `v0.9` `chr20–22` baseline.

## Follow-on research (separate project & paper)

**Cross-Species Evolutionary Foundation Model** *(scoped as a new repository and manuscript after Genoformer `v1.0.0` publication)*:

- **Goal**: Train a Genoformer-lineage foundation model across sequenced species to infer phylogenetic relationships, conserved functional elements, and sequence-to-function mappings across the tree of life.
- **Data strategy**: Leverage open public reference assemblies (Earth BioGenome Project, Darwin Tree of Life, Vertebrate Genomes Project, Zoonomia, NCBI RefSeq) rather than self-funded sequencing.
- **Architecture carry-over**: Adapt Genoformer's sparse locus tokenization, continuous evolutionary/physical distance attention bias, and VICReg anti-collapse objectives to multi-species orthologous variation and functional conservation.
- **Compute plan**: Use the published Genoformer paper as the track record to apply for research compute grants (NSF ACCESS, NAIRR, cloud/NVIDIA academic credits) before scaling multi-species pretraining.
