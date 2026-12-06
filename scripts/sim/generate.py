"""Isolated synthetic human cohort generator producing Zarr v3 shards.

Supports both offline coalescent simulation via `stdpopsim` / `msprime` (GPL-3.0,
isolated outside `src/genoformer/`) and a deterministic pure-Python `--engine mock`
backend for CI smoke verification without GPL dependencies.
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from scripts.sim.zarr_io import (
    ZARR_SCHEMA_VERSION,
    write_sha256_manifest,
    write_zarr_v3_array,
    write_zarr_v3_group,
)

SimEngine = Literal["mock", "msprime", "stdpopsim"]

POPULATIONS: tuple[str, ...] = ("AFR", "EUR", "EAS")
_BASE_CODES: tuple[int, ...] = (ord("A"), ord("C"), ord("G"), ord("T"))
_VALID_CHROMS: dict[str, int] = {
    **{str(i): i for i in range(1, 23)},
    "X": 23,
    "Y": 24,
    "MT": 25,
}
_CHR22_START_BP = 16_000_000


def _log_stderr(level: str, message: str, **fields: object) -> None:
    """Emit a structured JSON diagnostic record to stderr."""
    payload: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level,
        "component": "genoformer.sim",
        "message": message,
    }
    if fields:
        payload["fields"] = fields
    sys.stderr.write(f"{json.dumps(payload, default=str)}\n")
    sys.stderr.flush()


def _validate_path(path: Path) -> Path:
    """Reject empty paths and null-byte path injections."""
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise ValueError("Output path must be non-empty and free of null bytes")
    return path


def _normalize_chrom(chrom: str) -> tuple[str, int]:
    """Validate and normalize chromosome name to canonical GRCh38 ID and numeric code."""
    cleaned = chrom.strip().upper()
    if cleaned.startswith("CHR"):
        cleaned = cleaned[3:]
    if cleaned == "M":
        cleaned = "MT"
    if cleaned not in _VALID_CHROMS:
        raise ValueError(f"Unsupported chromosome {chrom!r}; expected 1..22, X, Y, or MT")
    return cleaned, _VALID_CHROMS[cleaned]


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Validated parameters for synthetic cohort Zarr v3 generation."""

    output_dir: Path
    engine: SimEngine = "mock"
    chrom: str = "22"
    samples: int = 1000
    loci: int = 256
    shard_size: int = 250
    seed: int = 42
    demographic_model: str = "OutOfAfricaArchaicAdmixture_5R19"
    left: int | None = None
    right: int | None = None
    min_maf: float = 0.0

    def __post_init__(self) -> None:
        _validate_path(self.output_dir)
        _normalize_chrom(self.chrom)
        if self.samples < 2:
            raise ValueError("samples must be >= 2")
        if self.loci < 8:
            raise ValueError("loci must be >= 8")
        if self.shard_size < 1:
            raise ValueError("shard_size must be >= 1")
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        if self.left is not None and self.left < 0:
            raise ValueError("left must be >= 0")
        if self.right is not None and self.left is not None and self.right <= self.left:
            raise ValueError("right must be > left")
        if not 0.0 <= self.min_maf <= 0.5:
            raise ValueError("min_maf must be in [0.0, 0.5]")


@dataclass(frozen=True, slots=True)
class SimulationSummary:
    """Structured result emitted to stdout after cohort shard generation."""

    genoformer_zarr_schema: str
    engine: SimEngine
    output_dir: str
    chromosome: str
    samples: int
    loci: int
    shard_count: int
    shard_names: list[str]
    manifest_path: str
    seed: int


def _generate_loci_metadata(
    loci: int,
    chrom_num: int,
    seed: int,
) -> tuple[list[int], list[float], list[int], list[int], list[int], dict[str, list[int]]]:
    """Generate deterministic GRCh38 coordinates, cM map, alleles, and vendor chip masks."""
    rng = random.Random(seed + chrom_num * 1009)  # noqa: S311 - deterministic synthetic loci generator, not cryptography
    positions_bp: list[int] = []
    positions_cm: list[float] = []
    chromosomes = [chrom_num] * loci
    ref_alleles: list[int] = []
    alt_alleles: list[int] = []

    current_bp = _CHR22_START_BP
    current_cm = 0.0
    for idx in range(loci):
        step_bp = rng.randint(200, 3500)
        current_bp += step_bp
        # Recombination hotspot burst every ~32 loci
        rate_cm_per_mb = 4.5 if (idx % 32) in (14, 15) else 1.1
        current_cm += (step_bp / 1_000_000.0) * rate_cm_per_mb
        positions_bp.append(current_bp)
        positions_cm.append(round(current_cm, 6))

        ref_idx = rng.randrange(4)
        alt_offset = rng.randint(1, 3)
        ref_alleles.append(_BASE_CODES[ref_idx])
        alt_alleles.append(_BASE_CODES[(ref_idx + alt_offset) % 4])

    chip_masks: dict[str, list[int]] = {
        "23andme_v5": [],
        "ancestrydna_v2": [],
        "ftdna": [],
    }
    for idx in range(loci):
        # Deterministic probe patterns with partial cross-vendor overlap (~30-45%)
        chip_masks["23andme_v5"].append(1 if (idx % 10 in (0, 2, 4, 6, 8)) else 0)
        chip_masks["ancestrydna_v2"].append(1 if (idx % 10 in (1, 2, 5, 6, 9)) else 0)
        chip_masks["ftdna"].append(1 if (idx % 8 in (0, 2, 3, 5, 7)) else 0)

    return positions_bp, positions_cm, chromosomes, ref_alleles, alt_alleles, chip_masks


def _generate_mock_shard_arrays(
    n_samples: int,
    loci: int,
    positions_bp: list[int],
    positions_cm: list[float],
    seed: int,
) -> tuple[
    list[int],
    list[int],
    list[float],
    list[int],
    list[int],
    list[int],
    list[int],
    list[float],
    list[int],
    list[int],
]:
    """Synthesize phased haplotypes, LD structure, LAI tracts, and planted IBD segments."""
    rng = random.Random(seed)  # noqa: S311 - deterministic synthetic cohort generator, not cryptography
    n_pops = len(POPULATIONS)

    # Ancestral founder haplotypes per population (4 founders per pop) with LD block structure
    n_founders = 4
    founder_haps: list[list[list[int]]] = []
    for pop_idx in range(n_pops):
        pop_founders: list[list[int]] = []
        for f_idx in range(n_founders):
            hap: list[int] = []
            prev_bit = (pop_idx + f_idx) % 2
            for locus in range(loci):
                if locus % 8 == 0:
                    prob_alt = 0.25 + 0.25 * ((pop_idx + locus // 8) % 3)
                    prev_bit = 1 if rng.random() < prob_alt else 0
                elif rng.random() < 0.15:
                    prev_bit = 1 - prev_bit
                hap.append(prev_bit)
            pop_founders.append(hap)
        founder_haps.append(pop_founders)

    haplotypes_flat: list[int] = [0] * (n_samples * loci * 2)
    lai_flat: list[int] = [0] * (n_samples * loci * 2)
    global_ancestry_flat: list[float] = [0.0] * (n_samples * n_pops)

    # Keep a mutable matrix view via flat indexing for planted IBD copying
    for sample_idx in range(n_samples):
        # Sample-level admixture weights (Dirichlet-like via normalized positive draws)
        raw_weights = [rng.gammavariate(1.2, 1.0) for _ in range(n_pops)]
        weight_sum = sum(raw_weights)
        norm_weights = [w / weight_sum for w in raw_weights]
        cdf: list[float] = []
        acc = 0.0
        for w in norm_weights:
            acc += w
            cdf.append(acc)

        pop_counts = [0] * n_pops
        for hap_slot in (0, 1):
            current_pop = _sample_from_cdf(rng, cdf)
            current_founder = rng.randrange(n_founders)
            for locus in range(loci):
                # Recombination switch along the chromosome
                if locus > 0 and rng.random() < 0.03:
                    current_pop = _sample_from_cdf(rng, cdf)
                    current_founder = rng.randrange(n_founders)
                allele = founder_haps[current_pop][current_founder][locus]
                if rng.random() < 0.01:
                    allele = 1 - allele
                flat_pos = (sample_idx * loci + locus) * 2 + hap_slot
                haplotypes_flat[flat_pos] = allele
                lai_flat[flat_pos] = current_pop
                pop_counts[current_pop] += 1

        total_alleles = 2 * loci
        base_ga = sample_idx * n_pops
        for pop_idx in range(n_pops):
            global_ancestry_flat[base_ga + pop_idx] = round(pop_counts[pop_idx] / total_alleles, 6)

    # Plant verifiable ground-truth IBD segments between adjacent sample pairs
    ibd_sample_a: list[int] = []
    ibd_sample_b: list[int] = []
    ibd_start_bp: list[int] = []
    ibd_end_bp: list[int] = []
    ibd_span_cm: list[float] = []
    ibd_hap_a: list[int] = []
    ibd_hap_b: list[int] = []

    seg_len = max(4, loci // 4)
    n_pairs = min(n_samples // 2, 20)
    for pair_idx in range(n_pairs):
        sa = pair_idx * 2
        sb = sa + 1
        start_idx = (pair_idx * 3) % max(1, loci - seg_len)
        end_idx = min(loci - 1, start_idx + seg_len - 1)
        for locus in range(start_idx, end_idx + 1):
            src_pos = (sa * loci + locus) * 2
            dst_pos = (sb * loci + locus) * 2
            haplotypes_flat[dst_pos] = haplotypes_flat[src_pos]
            lai_flat[dst_pos] = lai_flat[src_pos]
        ibd_sample_a.append(sa)
        ibd_sample_b.append(sb)
        ibd_start_bp.append(positions_bp[start_idx])
        ibd_end_bp.append(positions_bp[end_idx])
        ibd_span_cm.append(round(max(0.01, positions_cm[end_idx] - positions_cm[start_idx]), 6))
        ibd_hap_a.append(0)
        ibd_hap_b.append(0)

    return (
        haplotypes_flat,
        lai_flat,
        global_ancestry_flat,
        ibd_sample_a,
        ibd_sample_b,
        ibd_start_bp,
        ibd_end_bp,
        ibd_span_cm,
        ibd_hap_a,
        ibd_hap_b,
    )


def _sample_from_cdf(rng: random.Random, cdf: Sequence[float]) -> int:
    """Draw a discrete index from a normalized cumulative distribution."""
    draw = rng.random()
    for idx, threshold in enumerate(cdf):
        if draw <= threshold:
            return idx
    return len(cdf) - 1


@dataclass(slots=True)
class _CoalescentCohort:
    """One coalescent simulation shared by every shard (identical loci across shards)."""

    ts: Any
    geno: np.ndarray
    selected_indices: list[int]
    versions: dict[str, str]
    sample_order: list[int]


def _simulate_coalescent_cohort(
    config: SimulationConfig,
    chrom_name: str,
) -> _CoalescentCohort:
    """Run a single msprime/stdpopsim simulation for all samples and select loci once."""
    msprime = importlib.import_module("msprime")
    n_samples = config.samples
    sim_seed = config.seed
    if config.engine == "stdpopsim":
        stdpopsim = importlib.import_module("stdpopsim")
        species = stdpopsim.get_species("HomSap")
        contig_kwargs: dict[str, int] = {}
        if config.left is not None:
            contig_kwargs["left"] = config.left
        if config.right is not None:
            contig_kwargs["right"] = config.right
        contig = species.get_contig(f"chr{chrom_name}", **contig_kwargs)
        model = species.get_demographic_model(config.demographic_model)
        sampling_pops = [pop for pop in model.populations if getattr(pop, "allow_samples", True)]
        if not sampling_pops:
            raise RuntimeError(f"Model {config.demographic_model!r} has no sampling populations")
        pop_samples = {pop.name: n_samples // len(sampling_pops) for pop in sampling_pops}
        first_pop = sampling_pops[0].name
        pop_samples[first_pop] += n_samples - sum(pop_samples.values())
        sim_engine = stdpopsim.get_engine("msprime")
        ts = sim_engine.simulate(model, contig, pop_samples, seed=sim_seed)
        versions = {
            "msprime_version": str(getattr(msprime, "__version__", "unknown")),
            "stdpopsim_version": str(getattr(stdpopsim, "__version__", "unknown")),
        }
    else:
        demography = msprime.Demography.isolated_model([10_000])
        ts = msprime.sim_ancestry(
            samples=n_samples,
            demography=demography,
            sequence_length=1_000_000,
            recombination_rate=1e-8,
            random_seed=sim_seed,
        )
        ts = msprime.sim_mutations(ts, rate=1.2e-8, random_seed=sim_seed + 1)
        versions = {
            "msprime_version": str(getattr(msprime, "__version__", "unknown")),
        }

    geno = np.asarray(ts.genotype_matrix())
    if geno.shape[0] == 0:
        raise RuntimeError("Coalescent simulation produced 0 segregating sites")

    if config.min_maf > 0.0:
        is_biallelic = (geno.min(axis=1) >= 0) & (geno.max(axis=1) <= 1)
        n_haps = int(geno.shape[1])
        minor_count = geno.sum(axis=1)
        over_half = minor_count * 2 > n_haps
        minor_count[over_half] = n_haps - minor_count[over_half]
        maf = minor_count / n_haps
        keep_mask = is_biallelic & (maf >= config.min_maf)
        kept_indices = [idx for idx, keep in enumerate(keep_mask.tolist()) if keep]
        if not kept_indices:
            raise RuntimeError(
                f"Coalescent simulation produced 0 biallelic sites with MAF >= {config.min_maf}"
            )
        selected_indices = kept_indices[: config.loci]
    else:
        selected_indices = list(range(min(int(geno.shape[0]), config.loci)))

    # Shuffle individuals across shards so shards are not population-homogeneous
    # (stdpopsim emits samples grouped by population).
    order = np.random.default_rng(config.seed).permutation(n_samples)
    return _CoalescentCohort(
        ts=ts,
        geno=geno,
        selected_indices=selected_indices,
        versions=versions,
        sample_order=[int(v) for v in order.tolist()],
    )


def _extract_coalescent_shard(
    cohort: _CoalescentCohort,
    chrom_num: int,
    start: int,
    stop: int,
) -> tuple[
    int,
    list[int],
    list[float],
    list[int],
    list[int],
    list[int],
    dict[str, list[int]],
    list[int],
    list[int],
    list[float],
    list[int],
    list[int],
    list[int],
    list[int],
    list[float],
    list[int],
    list[int],
    dict[str, str],
]:
    """Slice one shard (a subset of individuals, shared loci) from the cohort simulation."""
    ts = cohort.ts
    selected_indices = cohort.selected_indices
    shard_samples = cohort.sample_order[start:stop]
    n_samples = len(shard_samples)
    all_sites = list(ts.sites())

    loci = len(selected_indices)
    positions_bp = [int(all_sites[idx].position) for idx in selected_indices]
    positions_cm = [round((bp - positions_bp[0]) / 1_000_000.0, 6) for bp in positions_bp]
    chromosomes = [chrom_num] * loci
    ref_alleles = [ord("A")] * loci
    alt_alleles = [ord("G")] * loci

    hap_cols = np.empty(n_samples * 2, dtype=np.int64)
    hap_cols[0::2] = np.asarray(shard_samples, dtype=np.int64) * 2
    hap_cols[1::2] = np.asarray(shard_samples, dtype=np.int64) * 2 + 1
    sub = cohort.geno[np.asarray(selected_indices, dtype=np.int64)][:, hap_cols] & 1
    haplotypes = sub.reshape(loci, n_samples, 2).transpose(1, 0, 2)
    haplotypes_flat = np.ascontiguousarray(haplotypes).astype(np.uint8).ravel().tolist()

    sample_nodes = list(ts.samples())
    lai_flat: list[int] = [0] * (n_samples * loci * 2)
    global_ancestry_flat: list[float] = [0.0] * (n_samples * len(POPULATIONS))
    for local_idx, global_idx in enumerate(shard_samples):
        pop0 = min(int(ts.node(sample_nodes[global_idx * 2]).population), len(POPULATIONS) - 1)
        pop1 = min(int(ts.node(sample_nodes[global_idx * 2 + 1]).population), len(POPULATIONS) - 1)
        global_ancestry_flat[local_idx * len(POPULATIONS) + pop0] += 0.5
        global_ancestry_flat[local_idx * len(POPULATIONS) + pop1] += 0.5
        base = local_idx * loci * 2
        for locus in range(loci):
            lai_flat[base + locus * 2] = pop0
            lai_flat[base + locus * 2 + 1] = pop1
    chip_masks = {
        "23andme_v5": [1 if (i % 2 == 0) else 0 for i in range(loci)],
        "ancestrydna_v2": [1 if (i % 3 != 0) else 0 for i in range(loci)],
        "ftdna": [1 if (i % 5 != 0) else 0 for i in range(loci)],
    }

    # IBD restricted to pairs inside this shard keeps cost linear in shard count.
    node_to_local: dict[int, tuple[int, int]] = {}
    within_nodes: list[int] = []
    for local_idx, global_idx in enumerate(shard_samples):
        for hap in (0, 1):
            node_id = int(sample_nodes[global_idx * 2 + hap])
            node_to_local[node_id] = (local_idx, hap)
            within_nodes.append(node_id)
    ibd_segs = ts.ibd_segments(within=within_nodes, min_span=10_000, store_segments=True)
    ibd_sa: list[int] = []
    ibd_sb: list[int] = []
    ibd_sbp: list[int] = []
    ibd_ebp: list[int] = []
    ibd_scm: list[float] = []
    ibd_ha: list[int] = []
    ibd_hb: list[int] = []
    for (node_a, node_b), seg_list in ibd_segs.items():
        local_a, hap_a = node_to_local[int(node_a)]
        local_b, hap_b = node_to_local[int(node_b)]
        for seg in seg_list:
            ibd_sa.append(local_a)
            ibd_sb.append(local_b)
            ibd_sbp.append(int(seg.left))
            ibd_ebp.append(int(seg.right))
            ibd_scm.append(round((float(seg.right) - float(seg.left)) / 1_000_000.0, 6))
            ibd_ha.append(hap_a)
            ibd_hb.append(hap_b)

    return (
        loci,
        positions_bp,
        positions_cm,
        chromosomes,
        ref_alleles,
        alt_alleles,
        chip_masks,
        haplotypes_flat,
        lai_flat,
        global_ancestry_flat,
        ibd_sa,
        ibd_sb,
        ibd_sbp,
        ibd_ebp,
        ibd_scm,
        ibd_ha,
        ibd_hb,
        dict(cohort.versions),
    )


def run_simulation(config: SimulationConfig) -> SimulationSummary:
    """Generate versioned Zarr v3 synthetic cohort shards and a SHA-256 manifest."""
    chrom_name, chrom_num = _normalize_chrom(config.chrom)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    _log_stderr(
        "INFO",
        "Starting synthetic cohort simulation",
        engine=config.engine,
        chrom=chrom_name,
        samples=config.samples,
        loci=config.loci,
        shard_size=config.shard_size,
        seed=config.seed,
        output_dir=str(config.output_dir),
    )

    shard_names: list[str] = []
    remaining = config.samples
    shard_idx = 0
    shard_start = 0
    cohort = None if config.engine == "mock" else _simulate_coalescent_cohort(config, chrom_name)

    base_pos_bp, base_pos_cm, base_chroms, base_ref, base_alt, base_chips = _generate_loci_metadata(
        config.loci, chrom_num, config.seed
    )

    while remaining > 0:
        n_shard = min(remaining, config.shard_size)
        shard_name = f"shard_{shard_idx:04d}.zarr"
        shard_dir = config.output_dir / shard_name
        shard_seed = config.seed + shard_idx * 97

        if config.engine == "mock":
            loci = config.loci
            pos_bp, pos_cm, chroms, ref_a, alt_a, chip_masks = (
                base_pos_bp,
                base_pos_cm,
                base_chroms,
                base_ref,
                base_alt,
                base_chips,
            )
            (
                hap_flat,
                lai_flat,
                ga_flat,
                ibd_sa,
                ibd_sb,
                ibd_sbp,
                ibd_ebp,
                ibd_scm,
                ibd_ha,
                ibd_hb,
            ) = _generate_mock_shard_arrays(n_shard, loci, pos_bp, pos_cm, shard_seed)
            extra_attrs: dict[str, object] = {}
        else:
            if cohort is None:
                raise RuntimeError("Coalescent cohort was not simulated")
            (
                loci,
                pos_bp,
                pos_cm,
                chroms,
                ref_a,
                alt_a,
                chip_masks,
                hap_flat,
                lai_flat,
                ga_flat,
                ibd_sa,
                ibd_sb,
                ibd_sbp,
                ibd_ebp,
                ibd_scm,
                ibd_ha,
                ibd_hb,
                versions,
            ) = _extract_coalescent_shard(cohort, chrom_num, shard_start, shard_start + n_shard)
            extra_attrs = dict(versions)

        root_attrs: dict[str, object] = {
            "genoformer_zarr_schema": ZARR_SCHEMA_VERSION,
            "shard_id": shard_name.removesuffix(".zarr"),
            "seed": shard_seed,
            "engine": config.engine,
            "demographic_model": config.demographic_model,
            "assembly": "GRCh38",
            "chromosome": chrom_name,
            "n_samples": n_shard,
            "n_loci": loci,
            "populations": list(POPULATIONS),
            "created_utc": datetime.now(UTC).isoformat(),
            **extra_attrs,
        }
        write_zarr_v3_group(shard_dir, root_attrs)

        sample_chunk = min(n_shard, 64)
        locus_chunk = min(loci, 256)
        write_zarr_v3_array(
            shard_dir / "haplotypes",
            hap_flat,
            (n_shard, loci, 2),
            "uint8",
            (sample_chunk, locus_chunk, 2),
        )
        write_zarr_v3_array(
            shard_dir / "lai_tracts",
            lai_flat,
            (n_shard, loci, 2),
            "uint8",
            (sample_chunk, locus_chunk, 2),
        )
        write_zarr_v3_array(
            shard_dir / "global_ancestry",
            ga_flat,
            (n_shard, len(POPULATIONS)),
            "float32",
            (sample_chunk, len(POPULATIONS)),
        )
        write_zarr_v3_array(
            shard_dir / "positions_bp",
            pos_bp,
            (loci,),
            "int64",
            (locus_chunk,),
        )
        write_zarr_v3_array(
            shard_dir / "positions_cm",
            pos_cm,
            (loci,),
            "float32",
            (locus_chunk,),
        )
        write_zarr_v3_array(
            shard_dir / "chromosomes",
            chroms,
            (loci,),
            "uint8",
            (locus_chunk,),
        )
        write_zarr_v3_array(
            shard_dir / "ref_alleles",
            ref_a,
            (loci,),
            "uint8",
            (locus_chunk,),
        )
        write_zarr_v3_array(
            shard_dir / "alt_alleles",
            alt_a,
            (loci,),
            "uint8",
            (locus_chunk,),
        )

        write_zarr_v3_group(shard_dir / "chip_masks", {"vendors": list(chip_masks.keys())})
        for vendor_name, mask_values in chip_masks.items():
            write_zarr_v3_array(
                shard_dir / "chip_masks" / vendor_name,
                mask_values,
                (loci,),
                "uint8",
                (locus_chunk,),
            )

        n_ibd = len(ibd_sa)
        ibd_chunk = (max(1, min(n_ibd, 1024)),)
        write_zarr_v3_group(shard_dir / "ibd", {"n_segments": n_ibd})
        write_zarr_v3_array(shard_dir / "ibd" / "sample_a", ibd_sa, (n_ibd,), "int32", ibd_chunk)
        write_zarr_v3_array(shard_dir / "ibd" / "sample_b", ibd_sb, (n_ibd,), "int32", ibd_chunk)
        write_zarr_v3_array(shard_dir / "ibd" / "start_bp", ibd_sbp, (n_ibd,), "int64", ibd_chunk)
        write_zarr_v3_array(shard_dir / "ibd" / "end_bp", ibd_ebp, (n_ibd,), "int64", ibd_chunk)
        write_zarr_v3_array(shard_dir / "ibd" / "span_cm", ibd_scm, (n_ibd,), "float32", ibd_chunk)
        write_zarr_v3_array(shard_dir / "ibd" / "hap_a", ibd_ha, (n_ibd,), "uint8", ibd_chunk)
        write_zarr_v3_array(shard_dir / "ibd" / "hap_b", ibd_hb, (n_ibd,), "uint8", ibd_chunk)

        shard_names.append(shard_name)
        remaining -= n_shard
        shard_start += n_shard
        shard_idx += 1

    manifest_path = write_sha256_manifest(config.output_dir, shard_names)
    summary = SimulationSummary(
        genoformer_zarr_schema=ZARR_SCHEMA_VERSION,
        engine=config.engine,
        output_dir=str(config.output_dir),
        chromosome=chrom_name,
        samples=config.samples,
        loci=config.loci,
        shard_count=len(shard_names),
        shard_names=shard_names,
        manifest_path=str(manifest_path),
        seed=config.seed,
    )
    _log_stderr(
        "INFO",
        "Completed synthetic cohort simulation",
        shard_count=len(shard_names),
        manifest_path=str(manifest_path),
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for offline simulation."""
    parser = argparse.ArgumentParser(
        description="Generate versioned Zarr v3 synthetic human cohort shards."
    )
    parser.add_argument(
        "--engine",
        choices=("mock", "msprime", "stdpopsim"),
        default="mock",
        help="Simulation engine ('mock' runs without GPL dependencies).",
    )
    parser.add_argument(
        "--model",
        default="OutOfAfricaArchaicAdmixture_5R19",
        help="stdpopsim demographic model name.",
    )
    parser.add_argument("--chrom", default="22", help="Chromosome ID (1..22, X, Y, MT).")
    parser.add_argument("--samples", type=int, default=1000, help="Number of diploid samples.")
    parser.add_argument("--loci", type=int, default=256, help="Number of SNP loci per sample.")
    parser.add_argument("--shard-size", type=int, default=250, help="Samples per Zarr shard.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--left", type=int, default=None, help="Optional contig left bp bound.")
    parser.add_argument("--right", type=int, default=None, help="Optional contig right bp bound.")
    parser.add_argument(
        "--min-maf",
        type=float,
        default=0.0,
        help="Minimum minor allele frequency filter for simulated biallelic sites (in [0.0, 0.5]).",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output cohort directory.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the simulation CLI and emit structured JSON summary to stdout."""
    parser = _build_parser()
    args = parser.parse_args(None if argv is None else list(argv))
    try:
        config = SimulationConfig(
            output_dir=args.out,
            engine=args.engine,
            chrom=args.chrom,
            samples=args.samples,
            loci=args.loci,
            shard_size=args.shard_size,
            seed=args.seed,
            demographic_model=args.model,
            left=args.left,
            right=args.right,
            min_maf=args.min_maf,
        )
        summary = run_simulation(config)
    except Exception as exc:
        _log_stderr("ERROR", "Simulation failed", error=str(exc))
        return 2

    payload = {
        "genoformer_zarr_schema": summary.genoformer_zarr_schema,
        "engine": summary.engine,
        "output_dir": summary.output_dir,
        "chromosome": summary.chromosome,
        "samples": summary.samples,
        "loci": summary.loci,
        "shard_count": summary.shard_count,
        "shard_names": summary.shard_names,
        "manifest_path": summary.manifest_path,
        "seed": summary.seed,
    }
    sys.stdout.write(f"{json.dumps(payload)}\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
