"""Portable unit tests for `scripts/prepare_hgdp_1kg.py` (no network calls)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import struct
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from genoformer.data.loader import ChipMaskCollator, ZarrCohortDataset
from genoformer.data.zarr_v3 import verify_cohort_manifest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_hgdp_1kg.py"


def _load_prepare_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_hgdp_1kg", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encode_bcf_typed_str(text: str) -> bytes:
    raw = text.encode("ascii")
    n = len(raw)
    if n < 15:
        return bytes([(n << 4) | 7]) + raw
    return bytes([(15 << 4) | 7, (1 << 4) | 1]) + struct.pack("<b", n) + raw


def _encode_bcf_record(
    *,
    chrom_idx: int,
    pos_0based: int,
    alleles: list[str],
    flt_indices: list[int],
    gt_pairs: list[tuple[int, int, bool]],
    dp_values: list[int] | None = None,
) -> bytes:
    """Encode a minimal BCFv2.2 record for unit testing."""
    n_allele = len(alleles)
    n_sample = len(gt_pairs)
    n_fmt = 2 if dp_values is not None else 1

    shared = bytearray()
    shared.extend(
        struct.pack(
            "<iiifII",
            chrom_idx,
            pos_0based,
            len(alleles[0]),
            30.0,
            n_allele << 16,
            (n_fmt << 24) | n_sample,
        )
    )
    shared.extend(_encode_bcf_typed_str("."))
    for allele in alleles:
        shared.extend(_encode_bcf_typed_str(allele))
    if not flt_indices:
        shared.append(1)  # int8, count=0
    else:
        shared.append((len(flt_indices) << 4) | 1)
        shared.extend(struct.pack(f"<{len(flt_indices)}b", *flt_indices))

    indiv = bytearray()
    if dp_values is not None:
        # FORMAT key 0 (DP), int32, cnt=1 per sample
        indiv.extend(bytes([(1 << 4) | 1, 0, (1 << 4) | 3]))
        indiv.extend(struct.pack(f"<{n_sample}i", *dp_values))

    # FORMAT key 1 (GT), int8, cnt=2 per sample
    indiv.extend(bytes([(1 << 4) | 1, 1, (2 << 4) | 1]))
    for a0, a1, phased in gt_pairs:
        b0 = (a0 + 1) << 1
        b1 = ((a1 + 1) << 1) | (1 if phased else 0)
        indiv.extend(bytes([b0, b1]))

    return struct.pack("<II", len(shared), len(indiv)) + bytes(shared) + bytes(indiv)


def _write_synthetic_meta_tsv_bgz(path: Path) -> None:
    rows = [
        ("S_AFR", "AFR", "true"),
        ("S_AMR", "AMR", "true"),
        ("S_CSA", "CSA", "true"),
        ("S_EAS", "EAS", "true"),
        ("S_EUR", "EUR", "true"),
        ("S_MID", "MID", "true"),
        ("S_OCE", "OCE", "true"),
        ("S_LOWQ", "EUR", "false"),
        ("S_NONE", None, "true"),
    ]
    lines = ["s\thgdp_tgp_meta\thigh_quality"]
    for sid, region, hq in rows:
        meta = json.dumps({"genetic_region": region})
        lines.append(f"{sid}\t{meta}\t{hq}")
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _write_synthetic_bcf_gz(path: Path) -> None:
    samples = [
        "S_AFR",
        "S_AMR",
        "S_CSA",
        "S_EAS",
        "S_EUR",
        "S_MID",
        "S_OCE",
        "S_LOWQ",
        "S_UNLISTED",
    ]
    header_lines = [
        "##fileformat=VCFv4.2",
        '##FILTER=<ID=PASS,Description="All filters passed",IDX=0>',
        '##FILTER=<ID=LowQual,Description="Low quality",IDX=1>',
        "##contig=<ID=chr21,IDX=0>",
        "##contig=<ID=chr22,IDX=1>",
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth",IDX=0>',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype",IDX=1>',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples),
    ]
    header_bytes = ("\n".join(header_lines) + "\n").encode("utf-8")
    n = len(samples)

    records = [
        # Wrong chromosome (chr21, idx=0)
        _encode_bcf_record(
            chrom_idx=0,
            pos_0based=17_000_050,
            alleles=["A", "G"],
            flt_indices=[0],
            gt_pairs=[(0, 1, True)] * n,
        ),
        # Below min_bp (16_999_999)
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=16_999_998,
            alleles=["A", "G"],
            flt_indices=[0],
            gt_pairs=[(0, 1, True)] * n,
        ),
        # LowQual filter (idx=1)
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_000_010,
            alleles=["A", "G"],
            flt_indices=[1],
            gt_pairs=[(0, 1, True)] * n,
        ),
        # Multiallelic
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_000_020,
            alleles=["A", "G", "T"],
            flt_indices=[0],
            gt_pairs=[(0, 1, True)] * n,
        ),
        # Indel
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_000_030,
            alleles=["A", "AT"],
            flt_indices=[0],
            gt_pairs=[(0, 1, True)] * n,
        ),
        # Unphased genotype
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_000_040,
            alleles=["C", "T"],
            flt_indices=[0],
            gt_pairs=[(0, 1, False)] + [(0, 1, True)] * (n - 1),
        ),
        # Monomorphic (MAF = 0.0 < 0.05)
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_000_050,
            alleles=["G", "A"],
            flt_indices=[0],
            gt_pairs=[(0, 0, True)] * n,
        ),
        # Kept #1 (pos_bp=17000100, with DP before GT, 4/14 alt -> MAF=4/14)
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_000_099,
            alleles=["A", "G"],
            flt_indices=[0],
            gt_pairs=[(1, 0, True), (0, 1, True), (1, 1, True)] + [(0, 0, True)] * 6,
            dp_values=[30] * n,
        ),
        # Kept #2 (pos_bp=17000500, empty FILTER='.', 7/14 alt -> MAF=0.50)
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_000_499,
            alleles=["C", "T"],
            flt_indices=[],
            gt_pairs=[(0, 1, True)] * 7 + [(0, 0, True)] * 2,
        ),
        # Kept #3 (pos_bp=17001100, 2/14 alt -> MAF=1/7)
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_001_099,
            alleles=["G", "C"],
            flt_indices=[0],
            gt_pairs=[(1, 1, True)] + [(0, 0, True)] * 8,
        ),
        # Extra locus beyond target_loci=3 (must not be collected)
        _encode_bcf_record(
            chrom_idx=1,
            pos_0based=17_002_000,
            alleles=["T", "A"],
            flt_indices=[0],
            gt_pairs=[(0, 1, True)] * n,
        ),
    ]

    with gzip.open(path, "wb") as handle:
        handle.write(b"BCF\x02\x02")
        handle.write(struct.pack("<I", len(header_bytes)))
        handle.write(header_bytes)
        for rec in records:
            handle.write(rec)


def test_prepare_from_local_bcf_creates_verified_zarr_cohort(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    meta_path = tmp_path / "meta.tsv.bgz"
    bcf_path = tmp_path / "test_chr22.bcf"
    cohort_dir = tmp_path / "cohort_out"

    _write_synthetic_meta_tsv_bgz(meta_path)
    _write_synthetic_bcf_gz(bcf_path)

    summary = mod.prepare_from_local_files(
        bcf_path,
        meta_path,
        cohort_dir,
        target_loci=3,
        min_maf=0.05,
        min_bp=17_000_000,
    )

    assert summary["n_samples"] == 7
    assert summary["n_loci"] == 3
    assert summary["n_pops"] == 7
    assert summary["min_maf"] == pytest.approx(2.0 / 14.0)
    assert summary["max_maf"] == pytest.approx(0.50)
    assert summary["pos_bp_min"] == 17_000_100
    assert summary["pos_bp_max"] == 17_001_100
    assert summary["region_counts"] == {
        "AFR": 1,
        "AMR": 1,
        "CSA": 1,
        "EAS": 1,
        "EUR": 1,
        "MID": 1,
        "OCE": 1,
    }

    assert verify_cohort_manifest(cohort_dir) is True

    dataset = ZarrCohortDataset(cohort_dir, verify_manifest=True)
    assert len(dataset) == 7
    samples = list(dataset)
    assert len(samples) == 7

    first = samples[0]
    assert np.array_equal(first.chromosomes, np.array([22, 22, 22], dtype=np.uint8))
    assert np.array_equal(
        first.positions_bp, np.array([17_000_100, 17_000_500, 17_001_100], dtype=np.int64)
    )
    assert np.all(np.diff(first.positions_cm) > 0)
    assert np.array_equal(
        first.ref_alleles, np.array([ord("A"), ord("C"), ord("G")], dtype=np.uint8)
    )
    assert np.array_equal(
        first.alt_alleles, np.array([ord("G"), ord("T"), ord("C")], dtype=np.uint8)
    )
    assert np.array_equal(first.hap0, np.array([1, 0, 1], dtype=np.uint8))
    assert np.array_equal(first.hap1, np.array([0, 1, 1], dtype=np.uint8))
    # S_AFR -> index 0 in ("AFR", "AMR", "CSA", "EAS", "EUR", "MID", "OCE")
    assert np.array_equal(
        first.global_ancestry,
        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    collator = ChipMaskCollator(seed=42)
    batch = collator(samples)
    assert batch.target_dosage.shape == (7, 3)
    assert batch.global_ancestry.shape == (7, 7)


def test_parse_hgdp_sample_meta_errors() -> None:
    mod = _load_prepare_module()
    with pytest.raises(ValueError, match="missing required"):
        mod.parse_hgdp_sample_meta(["id\tpop\n", "a\tEUR\n"])
    with pytest.raises(ValueError, match="No valid HGDP"):
        mod.parse_hgdp_sample_meta(
            [
                "s\thgdp_tgp_meta\thigh_quality\n",
                'S1\t{"genetic_region": "EUR"}\tfalse\n',
                'S2\t{"genetic_region": null}\ttrue\n',
            ]
        )


def test_validate_https_url_rejects_non_https() -> None:
    mod = _load_prepare_module()
    assert mod._validate_https_url("https://example.com/a.bcf") == "https://example.com/a.bcf"
    with pytest.raises(ValueError, match="https://"):
        mod._validate_https_url("http://example.com/a.bcf")
    with pytest.raises(ValueError, match="https://"):
        mod._validate_https_url("file:///tmp/a.bcf")


def test_split_zarr_cohort_stratified_and_sharded(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    raw_dir = tmp_path / "raw"
    split_dir = tmp_path / "split"

    # 20 samples across 3 regions: AFR=10, EUR=6, EAS=4
    n_samples = 20
    n_loci = 6
    n_pops = len(mod.HGDP_REGIONS)
    pop_indices = np.array([0] * 10 + [4] * 6 + [3] * 4, dtype=np.uint8)
    haplotypes = np.zeros((n_samples, n_loci, 2), dtype=np.uint8)
    # Encode sample index in haplotypes[:, 0, 0] + [:, 1, 0] to verify disjoint split
    for idx in range(n_samples):
        haplotypes[idx, 0, 0] = idx % 2
        haplotypes[idx, 1, 0] = (idx // 2) % 2
    lai_tracts = np.broadcast_to(pop_indices[:, None, None], (n_samples, n_loci, 2)).copy()
    global_ancestry = np.zeros((n_samples, n_pops), dtype=np.float32)
    global_ancestry[np.arange(n_samples), pop_indices] = 1.0

    mod._write_zarr_shard(
        raw_dir,
        "shard_0000",
        haplotypes=haplotypes,
        lai_tracts=lai_tracts,
        global_ancestry=global_ancestry,
        chromosomes=np.full(n_loci, 22, dtype=np.uint8),
        positions_bp=np.arange(17_000_000, 17_000_000 + n_loci * 100, 100, dtype=np.int64),
        positions_cm=np.linspace(0.0, 0.01, n_loci, dtype=np.float32),
        ref_alleles=np.full(n_loci, ord("A"), dtype=np.uint8),
        alt_alleles=np.full(n_loci, ord("G"), dtype=np.uint8),
        chrom_label="22",
        populations=list(mod.HGDP_REGIONS),
        min_maf=0.05,
    )

    summary = mod.split_zarr_cohort(
        raw_dir,
        split_dir,
        seed=42,
        val_fraction=0.2,
        train_shard_size=7,
    )

    train_info = summary["train"]
    val_info = summary["val"]
    assert summary["n_total"] == 20
    # AFR: round(10*0.2)=2 val, 8 train; EUR: round(6*0.2)=1 val, 5 train; EAS: round(4*0.2)=1 val, 3 train
    assert val_info["region_counts"] == {"AFR": 2, "EAS": 1, "EUR": 1}
    assert train_info["region_counts"] == {"AFR": 8, "EAS": 3, "EUR": 5}
    assert train_info["n_samples"] == 16
    assert val_info["n_samples"] == 4
    assert train_info["n_shards"] == 3  # 7 + 7 + 2

    assert verify_cohort_manifest(split_dir / "train") is True
    assert verify_cohort_manifest(split_dir / "val") is True

    train_ds = ZarrCohortDataset(split_dir / "train", verify_manifest=True)
    val_ds = ZarrCohortDataset(split_dir / "val", verify_manifest=True)
    assert len(train_ds) == 16
    assert len(val_ds) == 4


def test_main_split_from_local_files(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    meta_path = tmp_path / "meta.tsv.bgz"
    bcf_path = tmp_path / "test_chr22.bcf"
    out_dir = tmp_path / "cohort_split"

    _write_synthetic_meta_tsv_bgz(meta_path)
    _write_synthetic_bcf_gz(bcf_path)

    # Synthetic dataset has 7 samples (1 per region), so test --split-from on a 14-sample cohort
    # or test CLI error on invalid val_fraction.
    with pytest.raises(ValueError, match="val_fraction"):
        mod.split_zarr_cohort(tmp_path, out_dir, val_fraction=1.5)

    # Duplicate the 7-sample shard into a 14-sample raw cohort and test --split-from CLI
    raw_dir = tmp_path / "raw_14"
    mod.prepare_from_local_files(
        bcf_path,
        meta_path,
        raw_dir,
        target_loci=3,
        min_maf=0.05,
        min_bp=17_000_000,
        shard_id="shard_0000",
    )
    mod.prepare_from_local_files(
        bcf_path,
        meta_path,
        raw_dir,
        target_loci=3,
        min_maf=0.05,
        min_bp=17_000_000,
        shard_id="shard_0001",
    )
    rc = mod.main(
        [
            "--split-from",
            str(raw_dir),
            "--out",
            str(out_dir),
            "--val-fraction",
            "0.5",
            "--train-shard-size",
            "4",
        ]
    )
    assert rc == 0
    assert verify_cohort_manifest(out_dir / "train") is True
    assert verify_cohort_manifest(out_dir / "val") is True
    assert len(ZarrCohortDataset(out_dir / "train", verify_manifest=True)) == 7
    assert len(ZarrCohortDataset(out_dir / "val", verify_manifest=True)) == 7


def test_hgdp_bcf_url_supports_autosomes_and_rejects_invalid() -> None:
    """hgdp_bcf_url resolves autosome 1..22 URLs and rejects out-of-range chromosomes."""
    mod = _load_prepare_module()
    assert mod.hgdp_bcf_url(20).endswith("hgdp1kgp_chr20.filtered.SNV_INDEL.phased.shapeit5.bcf")
    assert mod.hgdp_bcf_url(22) == mod.DEFAULT_CHR22_BCF_URL
    with pytest.raises(ValueError, match=r"1\.\.22"):
        mod.hgdp_bcf_url(23)
