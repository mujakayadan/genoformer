# 0003. Isolate GPL-3.0 population-genetic simulation tools from Apache-2.0 core

## Status

Accepted

## Context

Pretraining a SNP foundation model requires millions of diverse genomes with ground-truth haplotypes, local ancestry tracts, and IBD segments. Public human WGS panels (1000 Genomes 3,202 samples, HGDP+1kG) are too small alone, and `openSNP` shut down permanently in April 2025. The standard coalescent simulators `msprime` (1.4.5) and `stdpopsim` (0.3.0) are licensed under `GPL-3.0-or-later` (strong copyleft), whereas Genoformer is distributed under `Apache-2.0`.

## Decision

Keep `msprime` and `stdpopsim` completely out of `[project.dependencies]` in `pyproject.toml`. Run synthetic cohort generation in an isolated offline pipeline (`scripts/sim/` or separate `sim` environment/container) that outputs neutral, language-agnostic **Zarr v3** (`zarr` 3.4.2, MIT) and VCF/Parquet shard files with explicit manifest checksums. The core `genoformer` Apache-2.0 package consumes only the resulting Zarr v3 shards using permissive libraries (`torch`, `zarr`, `polars`, `cyvcf2`, `snps`, `safetensors`).

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Import `msprime`/`stdpopsim` directly inside `src/genoformer` | Single-process convenience | Triggers GPL-3.0 copyleft obligations on `genoformer` distribution | Violates Apache-2.0 licensing goals (`FR-02`, `NFR-05`) |
| Re-license Genoformer to GPL-3.0 | Allows direct linking | Blocks permissive adoption by commercial and clinical teams | User selected Apache-2.0 |
| Rely exclusively on real public WGS without simulation | No simulator dependency | Only ~4k public diverse samples; lacks ground-truth IBD/admixture switch labels | Insufficient sample diversity and supervision signal |

## Consequences

- Clean Apache-2.0 core package with zero copyleft runtime dependencies (`pip`/`uv` install never pulls GPL packages).
- Simulation scripts must serialize deterministic demographic seeds, recombination maps, and ground-truth local-ancestry/IBD metadata into Zarr v3 metadata (`E-03`).
