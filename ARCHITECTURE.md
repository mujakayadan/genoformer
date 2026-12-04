# Genoformer architecture

Genoformer is an Apache-2.0 multi-task human SNP foundation model and cross-chip tokenizer engineered to unify direct-to-consumer (DTC) microarray exports (23andMe, AncestryDNA, FamilyTreeDNA) and whole-genome sequencing (WGS/VCF) into a single representation. It solves genotype imputation, haplotype phasing, global and local ancestry inference, pairwise identity-by-descent (IBD) relatedness search, and non-linear polygenic risk prediction (PRS) from one shared hierarchical transformer backbone, designed for Phase 1 training on 1–8 GPUs over 1000 Genomes + HGDP + `stdpopsim`/`msprime` synthetic cohorts and scaling to biobank-scale (1M+ genomes) multi-node FSDP runs.

| | |
|---|---|
| Owner | Genoformer maintainers (`mujakayadan/genoformer`) |
| Repository | `mujakayadan/genoformer` |
| Platform | Local / 1–8x GPU DDP (Phase 1) and AWS EC2 Multi-Node FSDP + S3 (Phase 2) |
| Status | Accepted |

## 1. Context and scope

Direct-to-consumer genetic testing kits emit ~400k–700k unphased SNP calls per person with low cross-vendor intersection (23andMe v5 Illumina GSA vs. AncestryDNA shares only ~100k–160k SNPs). Existing pipelines chain separate statistical or single-task models (`Beagle 5.4`, `SHAPEIT5`, `RFMix`/`Gnomix`, `ADMIXTURE`, `LDpred2`). Nucleotide DNA foundation models (`DNABERT-2`, `Nucleotide Transformer`) tokenize contiguous `A/C/G/T` bases and fail on sparse microarray loci separated by kilobases of unobserved sequence. Genoformer unifies multi-vendor SNP arrays and WGS via a factorized coordinate + genetic-map + state tokenizer, chip-dropout self-supervised pretraining, and modular downstream task heads benchmarked across six quantitative challenge arms.

### In scope

- Cross-vendor ingestion, GRCh38 liftover, strand normalization, and factorized tokenization for 23andMe (v3/v4/v5), AncestryDNA (v1/v2), FamilyTreeDNA, and VCF/BCF cohorts.
- Isolated offline coalescent simulation pipeline (`msprime`/`stdpopsim` -> Zarr v3 shards) for privacy-safe, ground-truth pretraining cohorts.
- Hierarchical SNP Transformer backbone (local LD-window Neighborhood Attention + chromosome-arm global summary attention) with `(Δlog_bp, ΔcM)` relative bias.
- Five multi-task heads: masked genotype imputation, haplotype phasing, global ancestry (GA), local ancestry inference (LAI), polygenic risk / phenotype prediction (PRS), plus bi-encoder haplotype embeddings for scalable IBD relatedness search.
- Six automated challenge-arm benchmark harnesses against domain SOTA baselines and a versioned LaTeX manuscript (`paper/main.tex`).

### Out of scope

- De novo variant calling from raw FASTQ/BAM/CRAM sequencing reads.
- Non-human agricultural or metagenomic species genomes (Phase 1 targets human GRCh38 + T2T-CHM13 maps).
- Clinical diagnostic reporting or FDA/CLIA-regulated medical advice.
- Redistributing raw controlled-access biobank genotypes (UK Biobank, *All of Us*) inside public model weights without privacy vetting.

### Constraints

- Core `genoformer` Python package (`pyproject.toml`) must stay strictly Apache-2.0 with zero strong-copyleft (`GPL-3.0`) runtime dependencies; `msprime` and `stdpopsim` run strictly in an isolated offline simulation pipeline (`ADR-0003`).
- `openSNP` shut down permanently in April 2025; public training and benchmarking rely on consented open WGS panels (1000 Genomes 3,202 samples, HGDP+1kG) plus synthetic genomes.
- Phase 1 pretraining and evaluation must fit within 1–8x GPU (24–80 GB VRAM each) via local LD-window attention (`O(L)`) and Zarr v3 streaming shards.

### Success metrics

| Metric | Target | Measured by |
|---|---|---|
| Arm A: Genotype imputation accuracy | Match or exceed Beagle 5.4 R² (>= 0.96 common MAF > 5%, >= 0.85 low-freq) | `genoformer-bench --arm imputation` on 1000G holdout |
| Arm B: Haplotype phasing switch error | <= 1.0% switch error rate on 1000G trios / synthetic chrX diploids | `genoformer-bench --arm phasing` vs. SHAPEIT5 & Beagle 5.4 |
| Arm C: Global ancestry clustering | >= 98% super-population accuracy; <= 0.02 mean L1 vs. ground truth | `genoformer-bench --arm global-ancestry` vs. Neural ADMIXTURE |
| Arm D: Local ancestry inference (LAI) | Exceed Gnomix F1 on multi-way & intracontinental admixed cohorts | `genoformer-bench --arm lai` on simulated admixed panels |
| Arm E: Cross-chip consistency & IBD | >= 0.97 cosine similarity (23andMe v5 vs. AncestryDNA v2 same sample); kinship F1 > KING on distant degrees | `genoformer-bench --arm cross-chip-ibd` |
| Arm F: Polygenic risk prediction | Outperform LDpred2 linear PRS across diverse ancestries under simulated/public epistasis | `genoformer-bench --arm prs` (AUROC / R²) |

## 2. Requirements

### Functional

| ID | Requirement | Actor | Priority |
|---|---|---|---|
| FR-01 | Parse, GRCh38-liftover, strand-normalize, and tokenize 23andMe, AncestryDNA, FamilyTreeDNA, and VCF inputs into canonical factorized SNP tensors | Researcher / DTC user | Must |
| FR-02 | Generate reproducible synthetic human cohorts (`msprime`/`stdpopsim`) with ground-truth haplotypes, LAI tracts, and IBD segments into Zarr v3 shards in an isolated GPL-free boundary | Data engineer | Must |
| FR-03 | Pretrain the hierarchical LD-window Transformer with multi-chip probe masking (23andMe v3–v5, AncestryDNA v1–v2, FTDNA) and 50–95% MLM masking | ML engineer | Must |
| FR-04 | Expose modular task heads for genotype imputation, haplotype phasing, global ancestry, local ancestry, and polygenic risk prediction | Researcher / ML engineer | Must |
| FR-05 | Compute compact L2-normalized haplotype window embeddings (~0.5–1.0 MB/genome) and query pairwise IBD relatives via vector search | Genealogy researcher | Must |
| FR-06 | Execute all six automated Challenge Arm benchmarks (`Arm A`–`Arm F`) outputting JSON metrics and LaTeX tables | ML engineer | Must |
| FR-07 | Provide a typed CLI (`genoformer`) and Python API for tokenization, training, inference, and benchmarking | Researcher / Developer | Should |

### Non-functional

| ID | Quality | Requirement | Target | Measured by |
|---|---|---|---|---|
| NFR-01 | Availability | Training job checkpointing and experiment tracking availability during Phase 1/2 runs | 99.5% job recoverability (`<= 1h` checkpoint RPO) | Periodic `safetensors` checkpoint tests & restore drill |
| NFR-02 | Latency | Single-genome multi-task inference latency (650k DTC SNPs -> phased/imputed + GA/LAI + IBD vector) | `<= 2.0s` p95 on 1x A100/RTX4090; `<= 150ms` p95 IBD ANN query | `tests/bench_inference.py` & Qdrant query profiler |
| NFR-03 | Scalability | Linear `O(L)` memory scaling with genome SNP count via Neighborhood Attention + block aggregation | Train 650k-locus contexts within 40–80 GB VRAM per GPU | CUDA peak memory profiler in CI/smoke runs |
| NFR-04 | Reproducibility | Deterministic tokenization, strand-flipping, and fixed-seed benchmark outputs across runs | 100% bit-identical token IDs across OS/platforms | `pytest` cross-chip parity suite |
| NFR-05 | Security & Licensing | Zero GPL contagion in core package; zero PII/secrets committed; SHA-256 verified downloads | 0 GPL runtime deps (`uv export`); 0 secret/CVSS high findings | CI license audit, Ruff `S` rules, `osv`/Scorecard check |
| NFR-06 | Supportability | Structured stderr JSON/text logging (`src/genoformer/logger.ts`-equivalent Python logging) and automated runbook/alerts | 100% of training/CLI failures emit structured error codes | Log schema tests and `architecture_check` |

## 3. Use cases

```mermaid
flowchart LR
  researcher["👤 Genomics Researcher"]
  mleng["👤 ML Engineer"]
  dtc["👤 Genealogy / DTC User"]
  subgraph system["Genoformer Platform"]
    uc1(["UC-01 Tokenize Cross-Chip DNA"])
    uc2(["UC-02 Generate Synthetic Zarr Shards"])
    uc3(["UC-03 Pretrain Foundation Backbone"])
    uc4(["UC-04 Infer Ancestry, Phasing, Imputation & PRS"])
    uc5(["UC-05 Query Pairwise IBD Relatives"])
    uc6(["UC-06 Run 6 Challenge Arm Benchmarks"])
  end
  dtc --- uc1
  dtc --- uc4
  dtc --- uc5
  researcher --- uc1
  researcher --- uc4
  researcher --- uc5
  mleng --- uc2
  mleng --- uc3
  mleng --- uc6
  uc3 -. includes .-> uc1
  uc4 -. includes .-> uc1
  uc5 -. extends .-> uc4
```

| ID | Use case | Actor | Trigger | Main flow | Alternate flows | Realizes |
|---|---|---|---|---|---|---|
| UC-01 | Tokenize Cross-Chip DNA | DTC User / Researcher | CLI `genoformer tokenize` or Python API call | Parse raw DTC/VCF via `snps`/`cyvcf2`, liftover to GRCh38, normalize strand, emit factorized `(locus, cM, state)` Zarr/tensor | Unknown rsID mapped via genomic coordinate + ref/alt fallback; malformed rows rejected with line errors | FR-01, FR-07, NFR-04 |
| UC-02 | Generate Synthetic Zarr Shards | ML Engineer | Offline `scripts/sim/generate.py` run | `stdpopsim`/`msprime` simulates demographic models, writes phased haplotypes, LAI tracts, and IBD ground truth to Zarr v3 | Resumable shard-by-shard generation if interrupted | FR-02, NFR-05 |
| UC-03 | Pretrain Foundation Backbone | ML Engineer | `torchrun` training job | Stream Zarr v3 shards, apply dynamic 50–95% masking + vendor chip masks, optimize MLM + contrastive chip-invariance loss | Resume from last `safetensors` checkpoint on preemption/NaN | FR-03, NFR-01, NFR-03 |
| UC-04 | Infer Ancestry, Phasing, Imputation & PRS | Researcher / DTC User | `genoformer predict` | Tokenize input, run single forward pass through backbone + task heads, output imputed VCF/Zarr, phased haplotypes, GA/LAI, PRS | Missing covariates trigger genotype-only PRS fallback | FR-04, FR-07, NFR-02 |
| UC-05 | Query Pairwise IBD Relatives | Genealogy / DTC User | `genoformer ibd-search` | Encode phased/pseudo-phased windows into L2 vectors, query Qdrant top-K candidates, verify shared cM segments | Local in-memory cosine index fallback when Qdrant server absent | FR-05, NFR-02 |
| UC-06 | Run Challenge Arm Benchmarks | ML Engineer | `genoformer-bench --all` | Evaluate checkpoint on holdout 1000G/HGDP/admixed cohorts across Arms A–F against Beagle 5.4, SHAPEIT5, Gnomix, Neural ADMIXTURE, LDpred2 | Run single arm (`--arm lai`) during rapid ablation | FR-06, NFR-04 |

## 4. System context

```mermaid
flowchart LR
  user["👤 Researcher / DTC User<br/>[Person]"]
  sys["Genoformer<br/>[Software system]"]
  panels["1000G / HGDP / T2T Maps<br/>[External public datasets]"]
  sim["Isolated msprime / stdpopsim<br/>[External GPL-3.0 pipeline]"]
  s3["Object Storage (S3)<br/>[External storage]"]
  mlflow["MLflow & Prometheus<br/>[Observability & registry]"]
  qdrant["Qdrant Vector DB<br/>[External vector store]"]
  user -->|"Submits DTC/VCF & runs CLI/API (Local / HTTPS)"| sys
  sys -->|"Downloads pinned panels (HTTPS + SHA-256)"| panels
  sim -->|"Writes ground-truth Zarr v3 shards (Offline I/O)"| s3
  sys -->|"Streams shards & checkpoints (S3 API / TLS)"| s3
  sys -->|"Logs metrics, runs & alerts (HTTP / OTel)"| mlflow
  sys -->|"Upserts & queries haplotype embeddings (gRPC / TLS)"| qdrant
```

## 5. Containers

```mermaid
flowchart TB
  subgraph boundary["Genoformer System"]
    cli["CLI & Python SDK<br/>[Typer / Python 3.13]"]
    tok["Cross-Chip Tokenizer<br/>[snps / cyvcf2 / Polars]"]
    core["Hierarchical Backbone & Heads<br/>[PyTorch 2.15 / NATTEN]"]
    bench["Challenge Arm Harness<br/>[Python / External Baselines]"]
    loader["Zarr v3 Streaming Loader<br/>[Zarr 3.4 / Safetensors]"]
    vec[("Qdrant Vector Index<br/>[IBD Embeddings]")]
    store[("Object Storage / Local Disk<br/>[Zarr Shards & Checkpoints]")]
  end
  cli -->|"Invokes"| tok
  cli -->|"Runs inference"| core
  tok -->|"Emits canonical tensors"| loader
  loader -->|"Streams batches"| core
  core -->|"Reads/writes checkpoints"| store
  core -->|"Indexes/queries window vectors"| vec
  bench -->|"Evaluates checkpoints"| core
```

### CLI and Python SDK (`src/genoformer/cli/`)

- **Responsibility:** Entry point (`genoformer` / `python -m genoformer`) for tokenization, training orchestration, multi-task inference, and benchmarking.
- **Technology:** Python 3.13, `typer` 0.29.3, `pydantic` 2.14.4.
- **Interfaces:** CLI commands (`tokenize`, `train`, `predict`, `ibd-search`, `bench`) and typed Python SDK (`genoformer.api`).
- **Data owned:** Run configuration schemas and CLI output reports (JSON/TSV).
- **Scaling unit:** Single process invoking multi-GPU `torchrun` workers.

### Cross-Chip Tokenizer (`src/genoformer/tokenizer/`)

- **Responsibility:** Vendor file parsing, GRCh38 liftover, strand alignment, canonical union mapping, and factorized `(chrom, bp, cM, ref/alt, state)` encoding.
- **Technology:** `snps` 2.12.1, `cyvcf2` 0.35.1, `polars` 2.2.0.
- **Interfaces:** `Tokenizer.encode_dtc()`, `Tokenizer.encode_vcf()`, canonical manifest loader.
- **Data owned:** Canonical GRCh38 + T2T-CHM13 union manifest and probe masks (23andMe v3/v4/v5, AncestryDNA v1/v2, FTDNA).
- **Scaling unit:** CPU worker pool (`multiprocessing` / Polars streaming).

### Hierarchical Backbone and Task Heads (`src/genoformer/model/`)

- **Responsibility:** Factorized embeddings, local LD-window Neighborhood Attention with `(Δlog_bp, ΔcM)` relative bias, chromosome-arm aggregator, and multi-task heads (imputation, phasing, GA, LAI, PRS, IBD bi-encoder).
- **Technology:** `torch` 2.15.0, `natten` 0.21.7 (with PyTorch SDPA fallback), `safetensors` 0.8.0.
- **Interfaces:** `GenoformerModel.forward()`, task head registries, `torch.distributed` DDP/FSDP wrappers.
- **Data owned:** Model weights (`safetensors`) and optimizer state checkpoints.
- **Scaling unit:** 1–8 GPUs DDP (Phase 1) → multi-node FSDP (Phase 2).

### Zarr v3 Streaming Loader (`src/genoformer/data/`)

- **Responsibility:** High-throughput chunked streaming of phased/unphased haplotypes and dynamic chip-dropout masking during training.
- **Technology:** `zarr` 3.4.2, PyTorch `IterableDataset`.
- **Interfaces:** `ZarrCohortDataset`, `ChipMaskCollator`.
- **Data owned:** Shard index manifests and split definitions (no GPL code).
- **Scaling unit:** Per-GPU dataloader worker processes.

### Challenge Arm Harness (`src/genoformer/bench/`)

- **Responsibility:** Automated head-to-head evaluation on Arms A–F against `Beagle 5.4`, `SHAPEIT5`, `Gnomix`, `Neural ADMIXTURE`, `SNPBag`/`PRSformer`, and `LDpred2`, plus LaTeX table generation.
- **Technology:** Python 3.13 + subprocess wrappers for isolated baseline binaries/containers.
- **Interfaces:** `BenchmarkRunner.run_arm()`.
- **Data owned:** Benchmark result JSONs and LaTeX metrics fragments (`paper/generated/`).
- **Scaling unit:** Batch evaluation job per checkpoint.

## 6. Deployment

![Production deployment](docs/architecture/production.png)

| Service | Purpose | Configuration | Environments |
|---|---|---|---|
| Offline Sim Pipeline | Generate synthetic cohorts with ground-truth haplotypes, LAI, IBD (`msprime`/`stdpopsim`) | Isolated CPU cluster/node (`GPL-3.0` isolated from core wheel) | Offline data-gen |
| Object Storage (S3 / MinIO) | Store immutable Zarr v3 training shards, reference manifests, and `safetensors` checkpoints | Versioned buckets, SSE-KMS encryption, SHA-256 manifests | Phase 1 (local/S3), Phase 2 (S3) |
| Phase 1 Training Node | Pretraining, fine-tuning, and inference on 1000G + HGDP + synthetic subsets | 1–8x NVIDIA GPU (24–80 GB VRAM each), PyTorch DDP, bf16 | Phase 1 (dev/research) |
| Phase 2 GPU Cluster (EC2) | Biobank-scale pretraining (`1M+` synthetic/biobank genomes) | Multi-node GPU instances (`p4d`/`p5`), PyTorch FSDP, EFA interconnect | Phase 2 (scale) |
| MLflow + PostgreSQL | Experiment tracking, hyperparameter lineage, and model registry (`@champion`) | Single instance + daily PG backups (30d retention) | Phase 1, Phase 2 |
| Qdrant Vector Index | Store and query L2-normalized per-window haplotype embeddings for IBD relatedness | HNSW index (`cosine`, `m=16`, `ef_construct=128`) | Local / Phase 2 serving |
| Prometheus + Grafana | Scrape GPU SM utilization, dataloader throughput, loss spikes, and latency SLIs | 15s scrape interval, Alertmanager rules mapped to `docs/runbook.md` | Phase 1, Phase 2 |
| GitHub Actions | CI (`ruff`, `ty`, `pytest`, `uv lock --check`, license audit), `pr-policy`, SemVer releases | Pinned commit-SHA actions on `ubuntu-latest` | All branches |

## 7. Runtime flows

### Cross-chip tokenization and multi-task inference

```mermaid
sequenceDiagram
  autonumber
  actor U as Researcher / DTC User
  participant C as CLI / SDK
  participant T as Cross-Chip Tokenizer
  participant M as Genoformer Backbone + Heads
  participant Q as Qdrant Vector Index
  U->>C: genoformer predict --input kit.txt --ibd-search
  C->>T: Parse DTC file & detect vendor schema (23andMe/Ancestry/FTDNA)
  alt valid genomic export
    T->>T: Liftover to GRCh38, normalize strand, emit factorized tokens + [UNPROBED]
    T-->>C: Canonical SNP tensor (chrom, bp, cM, state)
    C->>M: Forward pass (bf16, local LD attention + arm aggregator)
    M-->>C: Imputed dosages, phased haplotypes, GA, LAI, PRS, IBD vectors
    opt ibd-search enabled
      C->>Q: HNSW k-NN query over 1-2 cM window embeddings
      alt Qdrant reachable
        Q-->>C: Top-K candidate relative segments
      else Qdrant timeout / unavailable
        C->>C: Log stderr warning and return single-genome outputs without IBD matches
      end
    end
    C-->>U: Write VCF/JSON/chromosome-painting outputs
  else unsupported or corrupt input
    T-->>C: ValidationError (line number + schema mismatch)
    C-->>U: Exit non-zero with diagnostic on stderr
  end
```

### Multi-chip pretraining and challenge-arm gating

```mermaid
sequenceDiagram
  autonumber
  actor E as ML Engineer
  participant L as Zarr v3 Loader
  participant T as Genoformer DDP/FSDP
  participant S as S3 / Checkpoint Store
  participant B as Challenge Arm Harness
  E->>T: Launch torchrun with phase1_base.toml
  loop Training epochs
    S-->>L: Stream Zarr v3 haplotype chunk
    L->>L: Apply 50-95% MLM mask + random vendor chip probe mask
    L-->>T: Masked batch + chip-invariance pairs
    T->>T: Compute MLM + phase + contrastive cross-chip loss
    alt loss finite
      T->>S: Save periodic safetensors checkpoint
    else NaN / Inf detected
      T-->>E: Emit GenoformerLossNaN alert, halt and resume previous checkpoint
    end
  end
  E->>B: Run Arms A-F against Beagle5.4, SHAPEIT5, Gnomix, Neural ADMIXTURE
  B-->>E: Benchmark pass/fail report & LaTeX table update
```

## 8. Data

```mermaid
erDiagram
  CANONICAL_MANIFEST ||--o{ CHIP_MASK : defines_probes
  SYNTHETIC_COHORT ||--|{ ZARR_SHARD : partitioned_into
  ZARR_SHARD }o--|| CANONICAL_MANIFEST : indexed_by
  MODEL_CHECKPOINT ||--o{ BENCHMARK_RUN : evaluated_in
  GENOME_EMBEDDING }o--|| MODEL_CHECKPOINT : generated_by
  GENOME_EMBEDDING ||--|{ WINDOW_VECTOR : decomposed_into
```

| Entity | Owner | Classification | Retention | Encryption | Key access patterns |
|---|---|---|---|---|---|
| `CANONICAL_MANIFEST` | Tokenizer | Public | Versioned indefinitely | TLS in transit | Lookup by `(chrom, bp_grch38)` or `rsID`; memory-mapped array at startup |
| `CHIP_MASK` | Tokenizer | Public | Versioned per vendor chip | TLS in transit | Binary boolean mask over canonical union loci during pretraining |
| `ZARR_SHARD` | Data Loader | Public (synthetic/1000G) or Controlled (biobank) | Immutable per simulation seed | SSE-KMS on S3; encrypted volume for controlled biobanks | Contiguous slice read by `(sample_chunk, chrom_window)` |
| `MODEL_CHECKPOINT` | Model Backbone | Internal / Apache-2.0 Release | `@champion` indefinite; intermediates 90d | SSE-KMS on S3 | Sequential streaming load (`safetensors`) |
| `GENOME_EMBEDDING` / `WINDOW_VECTOR` | Vector Index | Confidential / PII-sensitive (if real user) | User-controlled deletion (`<= 24h` purge) | TLS in transit, disk encryption at rest | HNSW cosine search per `1–2 cM` chromosome window |

## 9. Interfaces

- **Python SDK (`genoformer.api`):** Typed public API (`py.typed` PEP 561) exposing `SNPTokenizer`, `GenoformerModel`, `Predictor`, and `BenchmarkRunner` using Pydantic v2 schemas (`pydantic` 2.14.4) for all config and result payloads.
- **CLI (`genoformer`):** Subcommands `tokenize`, `train`, `predict`, `ibd-search`, `bench`. Results print to `stdout` (JSON/TSV/VCF); structured diagnostics (level, timestamp, component) log to `stderr`; usage/validation errors exit non-zero with clear messages on `stderr`.
- **Serialization Contracts:** Zarr v3 (`zarr` 3.4.2) with explicit schema version attribute (`genoformer_zarr_schema = "1.0"`) for training shards; `safetensors` (`0.8.0`) for model weights (zero `pickle` deserialization).

## 10. Security

- **Zero unsafe deserialization:** Model weights load exclusively via `safetensors` (`weights_only` semantics); no `torch.load` with arbitrary `pickle`.
- **Untrusted genomic input parsing:** Vendor raw text files and VCFs are validated at the boundary (line/column bounds, chromosome whitelist, allele alphabet `[ACGTID0-9]`, file size/row limits) before tensor allocation.
- **Privacy & data residency:** Controlled-access biobank data never leaves institutional enclaves; synthetic pretraining avoids memorizing real individuals (`ADR-0003`); real user embeddings support immediate deletion.
- **Supply chain:** `uv.lock` committed and verified (`uv lock --check`), GitHub Actions pinned to full commit SHAs (`ci.yml`), automated `osv`/license gate preventing GPL contagion into the Apache-2.0 distribution wheel.

### Threat model

| Boundary | Threat (STRIDE) | Scenario | Mitigation | Task |
|---|---|---|---|---|
| Untrusted DTC/VCF input -> Tokenizer | Tampering / DoS | Crafted 10 GB text file or malformed coordinates triggers OOM or path traversal | Enforce streaming bounded parser, strict path normalization, chromosome/allele regex validation | T-004 |
| Object Storage -> Model Loader | Tampering / RCE | Malicious `.pt` pickle checkpoint executes arbitrary code on load | Mandate `safetensors` format exclusively and verify SHA-256 manifest before load | T-008 |
| Biobank/User Genotypes -> Weights / Vectors | Information Disclosure | Membership inference or genotype reconstruction from shared IBD vectors or model weights | Pretrain base weights on `msprime`/public 1000G; keep user vectors private/access-controlled with consent | T-005, T-013 |
| Third-party PyPI / Actions -> CI & Wheel | Supply Chain / License Contamination | Transitive GPL dependency (`msprime`) or unpinned compromised action enters build | Pin GitHub Actions by SHA; isolate simulation deps outside `pyproject.toml` runtime deps; CI license check | T-002, T-005 |

## 11. Observability

| SLI | SLO | Window | Alert | Runbook |
|---|---|---|---|---|
| Training step loss stability | 0 unrecovered `NaN`/`Inf` divergence events per 10k steps | Rolling 1h | `GenoformerLossNaN` | `docs/runbook.md` §Monitoring and alerts |
| GPU compute efficiency | Mean GPU SM utilization >= 75% during steady-state pretraining | Rolling 15m | `GpuUtilizationLow` | `docs/runbook.md` §Monitoring and alerts |
| Cross-chip representation invariance | >= 0.95 cosine similarity between 23andMe v5 and AncestryDNA v2 views of same holdout sample | Per milestone eval | `CrossChipDriftHigh` | `docs/runbook.md` §Monitoring and alerts |
| Imputation holdout quality | Arm A R² regression <= 0.01 vs. pinned `@champion` | Per milestone eval | `ImputationRegression` | `docs/runbook.md` §Monitoring and alerts |
| IBD vector query latency | p95 HNSW search <= 150 ms across 1M indexed window vectors | Rolling 1h | `QdrantIndexLatencyHigh` | `docs/runbook.md` §Monitoring and alerts |

## 12. Scalability and performance

- **Data scale:** Canonical union panel covers ~1.5M–6M SNPs across autosomes + sex chromosomes; DTC inputs contain ~400k–700k active probes (~88% sparse `[UNPROBED]` on a 6M union, or ~50% masked on a 1.2M DTC-union panel).
- **Attention complexity:** Stage 1 Neighborhood Attention (`w = 512–1,024` SNPs per local LD window) scales strictly `O(L · w)` in memory and FLOPs; Stage 2 aggregates `~1,024` block summaries (`O(B^2)` where `B ≈ 1,024` is negligible).
- **Throughput & streaming:** Zarr v3 chunked arrays (`blosc`/`zstd` bit-packed uint8 genotypes) stream asynchronously with pinned memory and bf16 mixed precision; Phase 1 targets 1–8 GPUs (DDP), scaling via PyTorch FSDP + gradient checkpointing for 100M–1B parameter models.
- **Load & scaling tests:** Automated memory/throughput benchmark (`T-016`) verifies peak VRAM and samples/sec across `L ∈ {100k, 650k, 2M}` loci before Phase 2 scaling.

## 13. Resilience and disaster recovery

| Failure | Impact | Detection | Handling | RTO |
|---|---|---|---|---|
| Training worker OOM / preemption | Active step lost | `torchrun` non-zero exit / Grafana job alert | Auto-restart from latest `save_every_steps = 2000` `safetensors` checkpoint | `<= 15m` |
| Loss divergence (`NaN`/`Inf`) | Corrupted gradient update | `GenoformerLossNaN` alert / gradient hook | Halt run, rollback to prior verified checkpoint, halve learning rate | `<= 30m` |
| Zarr shard corruption | Dataloader read failure | Zarr chunk checksum / manifest mismatch | Re-fetch from versioned S3 or regenerate deterministically from pinned `stdpopsim` seed | `<= 2h` |
| Qdrant vector node failure | IBD relative search unavailable | Healthcheck failure / `QdrantIndexLatencyHigh` | Fail gracefully on single-genome predictions; restore Qdrant snapshot | `<= 4h` |

## 14. Environments and delivery

- **Environments:**
  - `local / dev`: Developer workstation + 1–8x GPU node running `uv sync --locked` and local Zarr/1000G subsets.
  - `ci`: GitHub Actions (`ubuntu-latest`) running `ruff`, `ty`, `pytest`, `uv lock --check`, and license checks.
  - `biobank / scale`: Multi-node GPU cluster with S3 + MLflow + Qdrant.
- **GitOps branch model:** `main` (production/releases) and `dev` (integration). All changes land via `<github-user>/<type>/<kebab-name>` branches from `dev` → PR to `dev` (squash-merge after `verify` + `pr-policy`) → promote PR `dev` → `main` (triggers `.github/workflows/release.yml` SemVer tagging).
- **LaTeX paper lifecycle:** `paper/main.tex` uses modular `\input{sections/...}` and `\input{generated/...}` tables paired with `paper/REVISION.md` so each benchmark milestone updates empirical tables reproducibly without rewriting prose from scratch.

## 15. Cost

| Service | Environment | Assumption | Monthly estimate |
|---|---|---|---|
| GitHub Actions CI | CI | Public repo (`ubuntu-latest` standard runners) | \$0 |
| Local / Phase 1 Workstation (1–8x GPU) | Dev / Phase 1 | Owned or on-demand single-node GPU (e.g., 8x A100 spot ~\$8–\$12/hr × 80 hrs/mo prototyping) | \$0–\$960 |
| Object Storage (S3) | Phase 1 / Phase 2 | 2 TB Zarr v3 shards + checkpoints + transfer | ~\$50–\$100 |
| Multi-Node GPU Scale (EC2) | Phase 2 (burst) | Burst pretraining runs (4 nodes × 8x H100/A100 for 48–96h per major scaling run) | \$3,000–\$8,000 per run |
| MLflow + Qdrant + Monitoring | Phase 1 / Phase 2 | Single `m6i.large` / `r6i.large` host or self-hosted container | ~\$70–\$150 |

## 16. Open source and dependencies

| Component | Purpose | Version | License | Scorecard | Verdict | Rationale |
|---|---|---|---|---|---|---|
| `torch` | Tensor compute, DDP/FSDP, Transformer ops | `2.15.0` | Permissive (`BSD-3-Clause` / `MIT` mix) | `4.9/10` | Adopt | Industry-standard GPU training/FSDP stack; 0 advisories |
| `snps` | Parse, liftover, and merge 23andMe/AncestryDNA/FTDNA raw files | `2.12.1` | Permissive (`BSD-3-Clause`) | `3.2/10` | Adopt | Purpose-built DTC format parser; wrap with strict boundary validation |
| `cyvcf2` | Fast `htslib`-backed VCF/BCF parsing | `0.35.1` | Permissive (`MIT`) | `3.7/10` | Adopt | Fast Cython VCF reader for 1000G/HGDP panels; active maintenance |
| `polars` | Fast tabular processing for SNP manifests and annotations | `2.2.0` | Permissive (`MIT`) | `6.1/10` | Adopt | High Scorecard, attested provenance, Rust speed for 6M-row manifests |
| `zarr` | Chunked N-dimensional storage for streaming SNP matrices | `3.4.2` | Permissive (`MIT`) | `6.8/10` | Adopt | Cloud-native chunked streaming (`S3` + parallel reads), attested provenance |
| `safetensors` | Safe zero-copy model checkpoint serialization | `0.8.0` | `Apache-2.0` (GitHub; PyPI metadata non-standard) | N/A | Adopt | Eliminates `pickle` RCE risk; fast mmap loading |
| `pydantic` | Typed config and API boundary validation | `2.14.4` | Permissive (`MIT`) | `6.8/10` | Adopt | `ossFuzz` enabled, attested provenance, strict schema enforcement |
| `typer` | Typed CLI interface (`genoformer`) | `0.29.3` | Permissive (`MIT`) | N/A | Adopt | Clean Python 3.13 CLI ergonomics |
| `natten` | `O(L)` Neighborhood Attention CUDA kernels | `0.21.7` | `MIT` (GitHub; PyPI lacks SPDX field) | N/A | Trial | Fast local LD attention; verify license notice & keep pure PyTorch SDPA fallback |
| `msprime` / `stdpopsim` | Coalescent demographic genome simulation | `1.4.5` / `0.3.0` | Strong copyleft (`GPL-3.0-or-later`) | `6.0` / `4.8` | Adopt | Isolated strictly in offline CLI outside core Apache-2.0 wheel (`ADR-0003`) |
| `scikit-allel` | Classical population-genetics array utilities | `1.3.13` | Permissive (`MIT`) | `3.3/10` | Reject | Stale (no release in 808 days, Maintained `0/10`); replaced by `cyvcf2` + `polars` + `zarr` |

| Exemplar | What this design takes from it | License |
|---|---|---|
| `augix/SNPBag` | Variant-centered dosage/mask tokenization, high-ratio MLM pretraining, 1M synthetic genome pretraining, compact individual embeddings | Unspecified on host (inspected concept only) |
| `23andMe/PRSformer` | `O(L)` Neighborhood Attention over local LD windows and explicit NaN/missing-dosage embeddings (`ExplicitNaNDose2`) | Unspecified on host (inspected concept only) |
| `zongleon/popformer` | Inter-SNP relative distance encodings and haplotype/site attention patterns | Unspecified on host (inspected concept only) |
| `AI-sandbox/gnomix` | Challenge Arm D benchmark protocol and window-to-smoother LAI boundary design | Non-standard |
| `AI-sandbox/neural-admixture` | Challenge Arm C benchmark protocol and multi-head global ancestry formulation | Unspecified on host |
| `shilab/STICI` | Challenge Arm A imputation benchmark baseline over LD blocks | Unspecified on host |

**License obligations:** Core `genoformer` distribution ships under `Apache-2.0` (`LICENSE`) with permissive dependencies only (`BSD-3-Clause`, `MIT`, `Apache-2.0`); attribution notices are preserved in `NOTICE` at release time, and `msprime`/`stdpopsim` remain optional external offline simulation tools never imported by `genoformer` runtime modules.

## 17. Decisions

| ADR | Decision | Status |
|---|---|---|
| [0001](docs/adr/0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](docs/adr/0002-factorized-cross-chip-snp-tokenizer.md) | Adopt factorized cross-chip SNP tokenization over nucleotide BPE | Accepted |
| [0003](docs/adr/0003-isolate-gpl-simulation-pipeline.md) | Isolate GPL-3.0 population-genetic simulation tools from Apache-2.0 core | Accepted |
| [0004](docs/adr/0004-hierarchical-neighborhood-attention-backbone.md) | Use hierarchical local-LD neighborhood attention with cM-aware relative bias | Accepted |
| [0005](docs/adr/0005-multi-task-heads-and-ibd-biencoder.md) | Decouple single-genome task heads from bi-encoder IBD relatedness search | Accepted |
| [0006](docs/adr/0006-chip-dropout-pretraining-and-challenge-arms.md) | Enforce chip-dropout pretraining and six quantitative challenge arms | Accepted |

## 18. Risks

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Synthetic-to-real distribution shift (`msprime` vs. real biobank LD/selection) | Medium | High | Blend 1000G + HGDP real WGS into Stage 1b continual pretraining; validate on real held-out 1000G trios before scaling | ML Lead |
| Cross-chip strand ambiguity (A/T and C/G palindromic SNPs) | High | High | Use allele-frequency concordance checks against 1000G reference + explicit strand-unknown handling in `Tokenizer` (`T-004`) | Data Lead |
| Multi-task negative transfer (e.g., global ancestry hurting rare-variant imputation) | Medium | Medium | Gradient balancing / uncertainty weighting + task-specific adapter projections (`E-05`) | ML Lead |
| `natten` CUDA kernel incompatibility on heterogeneous GPU/CPU hosts | Medium | Medium | Maintain pure PyTorch SDPA block-local attention fallback tested in CI (`T-011`) | Infra Lead |
| GPL-3.0 license leakage into core wheel | Low | High | Automated `uv export` license check in CI rejecting copyleft packages in runtime dependency graph (`T-002`) | Maintainer |

## 19. Glossary

| Term | Meaning |
|---|---|
| SNP | Single Nucleotide Polymorphism; a single base-pair position exhibiting population variation |
| DTC | Direct-to-Consumer genetic testing array (e.g., 23andMe, AncestryDNA, FamilyTreeDNA) |
| LD | Linkage Disequilibrium; non-random correlation between alleles at nearby loci on a chromosome |
| cM | Centimorgan; genetic map unit measuring recombination frequency (`1 cM ≈ 1%` recombination per meiosis) |
| LAI | Local Ancestry Inference; assigning ancestral population origin to chromosomal segments |
| IBD | Identity by Descent; identical chromosomal segments inherited from a shared recent ancestor |
| PRS | Polygenic Risk Score; genome-wide predictor of complex trait or disease susceptibility |
| Switch error | Phasing error where maternal and paternal haplotype assignments flip between adjacent heterozygous sites |
