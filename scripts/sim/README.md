# Isolated Offline Synthetic Cohort Simulator

This directory implements the offline synthetic human cohort generator for Genoformer (`FR-02`, `ADR-0003`).

## License Isolation

`msprime` (`1.4.5`) and `stdpopsim` (`0.3.0`) are licensed under `GPL-3.0-or-later`, whereas the core `genoformer` package ships under `Apache-2.0`. Per `ADR-0003`, simulation dependencies live strictly in this isolated `scripts/sim/pyproject.toml` and are never added to the root `pyproject.toml` or imported anywhere inside `src/genoformer/`.

The generator writes neutral, language-agnostic **Zarr v3** (`genoformer_zarr_schema = "1.0"`) directory shards plus a SHA-256 `manifest.json` consumed by `genoformer.data.ZarrCohortDataset`.

## Usage

### 1. Offline Coalescent Simulation (`stdpopsim` / `msprime`)

Run inside the isolated simulation environment:

```shell
uv run --project scripts/sim python -m scripts.sim.generate \
  --engine stdpopsim \
  --model OutOfAfricaArchaicAdmixture_5R19 \
  --chrom 22 \
  --samples 1000 \
  --shard-size 250 \
  --seed 42 \
  --out data/sim/chr22
```

### 2. Deterministic CI / Smoke Mode (Zero GPL Dependencies)

The `--engine mock` backend uses pure Python to emit schema-identical `Zarr v3` shards (phased haplotypes, LD blocks, admixed LAI tracts, planted IBD segments, vendor chip masks, and SHA-256 manifest) without requiring `msprime` or `stdpopsim`:

```shell
uv run python -m scripts.sim.generate \
  --engine mock \
  --chrom 22 \
  --samples 1000 \
  --loci 256 \
  --shard-size 250 \
  --seed 42 \
  --out data/sim/smoke_chr22
```

## Zarr v3 Shard Schema (`genoformer_zarr_schema = "1.0"`)

Each `shard_XXXX.zarr/` group contains:

- Root attributes: `genoformer_zarr_schema = "1.0"`, `shard_id`, `seed`, `demographic_model`, `assembly = "GRCh38"`, `chromosome`, `n_samples`, `n_loci`, `populations`, `created_utc`
- `haplotypes`: `uint8[N, L, 2]` — phased biallelic alleles (`0` ref, `1` alt)
- `positions_bp`: `int64[L]` — strictly increasing GRCh38 physical coordinates
- `positions_cm`: `float32[L]` — monotonically non-decreasing genetic map positions
- `chromosomes`: `uint8[L]` — numeric chromosome IDs (`1..22`, `23=X`, `24=Y`, `25=MT`)
- `ref_alleles`: `uint8[L]` — ASCII base codes (`A/C/G/T`)
- `alt_alleles`: `uint8[L]` — ASCII base codes (`A/C/G/T`)
- `lai_tracts`: `uint8[N, L, 2]` — per-haplotype ground-truth ancestral population indices
- `global_ancestry`: `float32[N, K]` — per-sample ancestry proportions matching `populations`
- `chip_masks/23andme_v5`, `chip_masks/ancestrydna_v2`, `chip_masks/ftdna`: `uint8[L]` — vendor boolean probe masks (`0`/`1`)
- `ibd/sample_a`, `ibd/sample_b`: `int32[M]`, `ibd/start_bp`, `ibd/end_bp`: `int64[M]`, `ibd/span_cm`: `float32[M]`, `ibd/hap_a`, `ibd/hap_b`: `uint8[M]` — ground-truth shared IBD segments
