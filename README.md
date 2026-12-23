<h1 align="center">genoformer</h1>

<p align="center">
  <em>Cross-chip human SNP tokenization · Hierarchical LD-window Transformer · Six multi-task heads</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python >= 3.13" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-FE428E?style=for-the-badge" alt="Apache-2.0 License" />
  <img src="https://img.shields.io/github/actions/workflow/status/mujakayadan/genoformer/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white" alt="CI Status" />
  <img src="https://img.shields.io/badge/Attention-O(L%C2%B7w%20%2B%20(L%2Fb)%5E2)-30A2FF?style=for-the-badge" alt="Hierarchical O(L*w + (L/b)^2) Attention" />
  <img src="https://img.shields.io/badge/Checkpoints-safetensors-1A1B27?style=for-the-badge" alt="safetensors Checkpoints" />
</p>

---

Consumer DNA files from 23andMe, AncestryDNA, and FamilyTreeDNA only share about 100k to 160k overlapping probes, so most genomic workflows stitch together half a dozen separate tools for phasing, imputation, ancestry, IBD search, and polygenic risk. **Genoformer** replaces that glue with a single open-source SNP foundation model that tokenizes heterogeneous array files directly onto a canonical GRCh38 + cM panel and predicts all six tasks from one shared backbone.

## Why one model instead of six tools

| Task | Traditional stack | Genoformer |
| --- | --- | --- |
| Cross-chip prep | Custom liftover + strand scripts per vendor | Unified `SNPTokenizer` with explicit `[UNPROBED]` tokens |
| Imputation & phasing | Beagle 5.4 + SHAPEIT5 | Shared LD-window Transformer with `bf16` inference |
| Global & local ancestry | ADMIXTURE / Neural ADMIXTURE + Gnomix | Dirichlet GA head + per-window CRF/transition LAI head |
| Relative matching | KING + hap-ibd pairwise scans | Compact `1-2 cM` L2-normalized bi-encoder vectors |
| Polygenic risk | Linear LDpred2 scoring | Covariate-conditioned non-linear PRS head |

## Core capabilities

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Cross-chip SNP tokenizer</h3>
      <p>Parses 23andMe, AncestryDNA, FamilyTreeDNA, and WGS VCF exports onto a canonical GRCh38 + cM panel with forward-strand normalization and palindromic allele disambiguation.</p>
      <p><code>src/genoformer/tokenizer/</code></p>
    </td>
    <td width="50%" valign="top">
      <h3>Canonical manifest store</h3>
      <p>Loads and queries biallelic union panels from Parquet or memory-mapped binary <code>.gmf</code> files with fast locus lookup.</p>
      <p><code>src/genoformer/manifest/</code></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Hierarchical LD-window backbone</h3>
      <p>Combines Stage 1 local <code>O(L·w)</code> Neighborhood Attention biased by <code>(delta log bp, delta cM)</code> with Stage 2 global <code>O((L/b)^2)</code> self-attention over <code>L/b</code> pooled LD blocks, yielding overall <code>O(L·w + (L/b)^2)</code> complexity.</p>
      <p><code>src/genoformer/model/</code></p>
    </td>
    <td width="50%" valign="top">
      <h3>Bi-encoder IBD search</h3>
      <p>Projects <code>1-2 cM</code> haplotype windows into L2-normalized vectors for fast cosine or Qdrant HNSW relative retrieval and segment aggregation.</p>
      <p><code>src/genoformer/ibd/</code></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Six Challenge Arms</h3>
      <p>Benchmarks imputation, phasing, global ancestry, local ancestry, cross-chip IBD, and PRS against Beagle 5.4, SHAPEIT5, Gnomix, KING, and LDpred2.</p>
      <p><code>src/genoformer/bench/</code></p>
    </td>
    <td width="50%" valign="top">
      <h3>Zarr v3 cohort loader</h3>
      <p>Streams synthetic and reference cohorts from <code>Zarr v3</code> shards while keeping GPL-3.0 coalescent simulators isolated outside the Apache-2.0 package.</p>
      <p><code>src/genoformer/data/</code></p>
    </td>
  </tr>
</table>

## Architecture at a glance

```mermaid
flowchart LR
  A["DTC / WGS VCF"] --> B["SNPTokenizer + CanonicalManifest"]
  B --> C["Stage 1: Local LD-Window Encoder"]
  C --> D["Stage 2: Chromosome-Arm Aggregator"]
  D --> E["5 Single-Genome Heads"]
  D --> F["IBD Bi-Encoder + HNSW Index"]
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13+.

### 1. Self-contained local verification

Run the test suite and a synthetic benchmark smoke test directly from a fresh checkout (no external data, pre-trained checkpoint, or `.gmf` manifest required):

```shell
# Install core + PyTorch training/inference dependencies and run tests
uv sync --locked --extra train && uv run pytest -q

# Validate the benchmark CLI without external artifacts
uv run genoformer bench --checkpoint synthetic --arm all --dry-run

# Run a fast synthetic imputation smoke test
uv run genoformer bench --checkpoint synthetic --arm imputation --n-samples 32 --n-loci 64
```

### 2. Bring-your-own-files inference

> **Note:** No pre-trained checkpoint or `.gmf` canonical manifest is committed in git. Supply your own trained checkpoint directory, canonical manifest (`.gmf` or Parquet), and DTC/VCF input files for the commands below.

```shell
# Tokenize a DTC file or VCF onto a canonical manifest
uv run genoformer tokenize --input ~/data/sample_23andme.txt --output ~/data/sample.zarr --manifest ~/data/panel.gmf

# Run multi-task inference from a safetensors checkpoint
uv run genoformer predict --input ~/data/sample_23andme.txt --checkpoint ~/checkpoints/v1 --manifest ~/data/panel.gmf --output-dir ~/out

# Search candidate IBD relatives
uv run genoformer ibd-search --query ~/data/sample_23andme.txt --checkpoint ~/checkpoints/v1 --manifest ~/data/panel.gmf --index ~/data/ibd_index.json
```

<details>
<summary>All CLI commands and key options</summary>

| Command | Purpose | Key flags |
| --- | --- | --- |
| `genoformer tokenize` | Harmonize DTC/VCF input to Zarr v3 or JSON | `--input`, `--output`, `--manifest`, `--vendor`, `--sample-id`, `--dry-run` |
| `genoformer train` | Launch Phase 1 DDP or Phase 2 FSDP training | `--config`, `--gpus`, `--dry-run` |
| `genoformer predict` | Run imputation, phasing, GA, LAI, PRS, IBD vectors | `--input`, `--checkpoint`, `--manifest`, `--output-dir`, `--sample-id`, `--vendor`, `--ibd-search`, `--qdrant-url`, `--ibd-index`, `--top-k`, `--dry-run` |
| `genoformer ibd-search` | Query candidate IBD relatives from window vectors | `--query`, `--checkpoint`, `--manifest`, `--index`, `--qdrant-url`, `--sample-id`, `--top-k`, `--min-similarity`, `--dry-run` |
| `genoformer bench` | Run Challenge Arms A through F | `--checkpoint`, `--arm`, `--output-dir`, `--seed`, `--dry-run` |

Shared global flags: `--log-level` (`DEBUG`, `INFO`, `WARNING`, `ERROR`) and `--log-format` (`json`, `text`) on stderr. Structured JSON responses are written to stdout.

</details>

## Development

```shell
uv sync --locked --extra train
uv run prek install
uv run pytest
uv run python scripts/check_licenses.py --all-extras
uv build
```

See [AGENTS.md](AGENTS.md) for the full toolchain, GitOps branch flow, and engineering conventions.

## Documentation

- [System Architecture](ARCHITECTURE.md): requirements, C4 diagrams, data model, OSS vetting, and threat model.
- [Delivery Plan](TODO.md): milestones (`M1` through `M4`), epics (`E-01` through `E-08`), and tasks (`T-001` through `T-018`).
- [Architecture Decision Records](docs/adr/0001-record-architecture-decisions.md): tokenization, GPL-3.0 isolation, attention design, IBD retrieval, and Challenge Arms.
- [Operations Runbook](docs/runbook.md): training launch, checkpoint rollback, monitoring alerts, and disaster recovery.
- [Manuscript & Revision Log](paper/main.tex): modular LaTeX paper ([compiled PDF](paper/main.pdf), [revision log](paper/REVISION.md), [BibTeX](paper/refs.bib)).

## License

Apache-2.0. See [LICENSE](LICENSE).
