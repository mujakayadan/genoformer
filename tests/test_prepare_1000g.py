"""Portable unit tests for `scripts/prepare_1000g_chr22.py` (no network calls)."""

from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from genoformer.data.loader import ChipMaskCollator, ZarrCohortDataset
from genoformer.data.zarr_v3 import verify_cohort_manifest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_1000g_chr22.py"


def _load_prepare_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_1000g_chr22", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_panel(path: Path) -> None:
    lines = [
        "sample\tpop\tsuper_pop\tgender",
        "HG00096\tGBR\tEUR\tmale",
        "HG00097\tGBR\tEUR\tfemale",
        "NA18486\tYRI\tAFR\tmale",
        "NA18488\tYRI\tAFR\tfemale",
        "NA18525\tCHB\tEAS\tfemale",
        "HG03006\tBEB\tSAS\tmale",
        "HG01112\tCLM\tAMR\tfemale",
        "NA19625\tASW\tAFR\tfemale",
        "NA12878\tCEU\tEUR\tfemale",
        "HG00403\tCHS\tEAS\tmale",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_synthetic_vcf_gz(path: Path) -> None:
    samples = [
        "HG00096",
        "HG00097",
        "NA18486",
        "NA18488",
        "NA18525",
        "HG03006",
        "HG01112",
        "NA19625",
        "NA12878",
        "HG00403",
        "UNLISTED_SAMPLE",
    ]
    header = [
        "##fileformat=VCFv4.2",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples),
    ]
    # 10 samples -> 20 haplotypes. MAF >= 0.05 requires at least 1 alt and <= 19 alt alleles.
    records = [
        # Filtered out: wrong chromosome
        "21\t1000\trs0\tA\tG\t100\tPASS\t.\tGT\t" + "\t".join(["0|1"] * 11),
        # Filtered out: LowQual
        "22\t1001\trs1\tA\tG\t100\tLowQual\t.\tGT\t" + "\t".join(["0|1"] * 11),
        # Filtered out: multiallelic
        "22\t1002\trs2\tA\tG,T\t100\tPASS\t.\tGT\t" + "\t".join(["0|1"] * 11),
        # Filtered out: indel
        "22\t1003\trs3\tA\tAT\t100\tPASS\t.\tGT\t" + "\t".join(["0|1"] * 11),
        # Filtered out: unphased genotype
        "22\t1004\trs4\tC\tT\t100\tPASS\t.\tGT\t" + "\t".join(["0/1"] + ["0|1"] * 10),
        # Filtered out: monomorphic (MAF = 0.0 < 0.05)
        "22\t1005\trs5\tG\tA\t100\tPASS\t.\tGT\t" + "\t".join(["0|0"] * 11),
        # Kept #1: MAF = 0.25 (5 / 20), with FORMAT extra fields
        "chr22\t16000100\trs101\tA\tG\t100\tPASS\t.\tGT:DP\t"
        + "\t".join(["1|0:30", "0|1:30", "1|1:30", "0|1:30"] + ["0|0:30"] * 7),
        # Kept #2: MAF = 0.50 (10 / 20)
        "22\t16000500\trs102\tC\tT\t100\tPASS\t.\tGT\t" + "\t".join(["0|1"] * 10 + ["0|0"]),
        # Kept #3: MAF = 0.20 (4 / 20)
        "22\t16001100\trs103\tG\tC\t100\t.\t.\tGT\t"
        + "\t".join(["1|1", "0|1", "1|0"] + ["0|0"] * 8),
        # Extra locus beyond target_loci=3 (must not be collected)
        "22\t16002000\trs104\tT\tA\t100\tPASS\t.\tGT\t" + "\t".join(["0|1"] * 11),
    ]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(header + records) + "\n")


def test_prepare_from_local_vcf_gz_creates_verified_zarr_cohort(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    panel_path = tmp_path / "test.panel"
    vcf_path = tmp_path / "test_chr22.vcf.gz"
    cohort_dir = tmp_path / "cohort_out"

    _write_synthetic_panel(panel_path)
    _write_synthetic_vcf_gz(vcf_path)

    summary = mod.prepare_from_local_files(
        vcf_path,
        panel_path,
        cohort_dir,
        target_loci=3,
        min_maf=0.05,
    )

    assert summary["n_samples"] == 10
    assert summary["n_loci"] == 3
    assert summary["n_pops"] == 5
    assert summary["min_maf"] == pytest.approx(0.20)
    assert summary["max_maf"] == pytest.approx(0.50)
    assert summary["super_pop_counts"] == {"AFR": 3, "AMR": 1, "EAS": 2, "EUR": 3, "SAS": 1}

    assert verify_cohort_manifest(cohort_dir) is True

    dataset = ZarrCohortDataset(cohort_dir, verify_manifest=True)
    assert len(dataset) == 10
    samples = list(dataset)
    assert len(samples) == 10

    first = samples[0]
    assert np.array_equal(first.chromosomes, np.array([22, 22, 22], dtype=np.uint8))
    assert np.array_equal(
        first.positions_bp, np.array([16000100, 16000500, 16001100], dtype=np.int64)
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
    # HG00096 is EUR -> index 1 in ("AFR", "EUR", "EAS", "SAS", "AMR")
    assert np.array_equal(
        first.global_ancestry, np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    assert np.array_equal(first.lai_hap0, np.array([1, 1, 1], dtype=np.uint8))
    assert np.array_equal(first.lai_hap1, np.array([1, 1, 1], dtype=np.uint8))

    collator = ChipMaskCollator(seed=42)
    batch = collator(samples)
    assert batch.target_dosage.shape == (10, 3)
    assert batch.global_ancestry.shape == (10, 5)


def test_validate_https_url_rejects_non_https() -> None:
    mod = _load_prepare_module()
    with pytest.raises(ValueError, match="https://"):
        mod._validate_https_url("http://example.com/test.vcf.gz")
    with pytest.raises(ValueError, match="https://"):
        mod._validate_https_url("file:///etc/passwd")


def test_split_zarr_cohort_is_disjoint_and_verified(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    panel_path = tmp_path / "test.panel"
    vcf_path = tmp_path / "test_chr22.vcf.gz"
    cohort_dir = tmp_path / "cohort_in"
    split_dir = tmp_path / "cohort_split"

    _write_synthetic_panel(panel_path)
    _write_synthetic_vcf_gz(vcf_path)
    mod.prepare_from_local_files(vcf_path, panel_path, cohort_dir, target_loci=3, min_maf=0.05)

    summary = mod.split_zarr_cohort(
        cohort_dir,
        split_dir,
        seed=42,
        train_samples=7,
        train_shard_size=4,
    )
    assert summary["train"]["n_samples"] == 7
    assert summary["train"]["n_shards"] == 2
    assert summary["val"]["n_samples"] == 3
    assert summary["val"]["n_shards"] == 1

    train_dir = split_dir / "train"
    val_dir = split_dir / "val"
    assert verify_cohort_manifest(train_dir) is True
    assert verify_cohort_manifest(val_dir) is True

    train_ds = ZarrCohortDataset(train_dir, verify_manifest=True)
    val_ds = ZarrCohortDataset(val_dir, verify_manifest=True)
    assert len(list(train_ds)) == 7
    assert len(list(val_ds)) == 3


def test_prepare_nygc_ped_format_and_grch38_metadata(tmp_path: Path) -> None:
    import zarr

    mod = _load_prepare_module()
    ped_path = tmp_path / "nygc_3202_ped.txt"
    ped_lines = [
        "FamilyID SampleID FatherID MotherID Sex Population Superpopulation",
        "HG00096 HG00096 0 0 1 GBR EUR",
        "HG00097 HG00097 0 0 2 GBR EUR",
        "NA18486 NA18486 0 0 1 YRI AFR",
        "NA18488 NA18488 0 0 2 YRI AFR",
        "NA18525 NA18525 0 0 2 CHB EAS",
        "HG03006 HG03006 0 0 1 BEB SAS",
        "HG01112 HG01112 0 0 2 CLM AMR",
        "NA19625 NA19625 0 0 2 ASW AFR",
        "NA12878 NA12878 0 0 2 CEU EUR",
        "HG00403 HG00403 0 0 1 CHS EAS",
    ]
    ped_path.write_text("\n".join(ped_lines) + "\n", encoding="utf-8")

    vcf_path = tmp_path / "nygc_chr22.vcf.gz"
    _write_synthetic_vcf_gz(vcf_path)

    cohort_dir = tmp_path / "nygc_cohort"
    summary = mod.prepare_from_local_files(
        vcf_path,
        ped_path,
        cohort_dir,
        target_loci=3,
        min_maf=0.05,
        assembly="GRCh38",
        source="1000_genomes_nygc_30x",
    )

    assert summary["n_samples"] == 10
    assert summary["n_loci"] == 3
    assert summary["super_pop_counts"] == {"AFR": 3, "AMR": 1, "EAS": 2, "EUR": 3, "SAS": 1}
    assert verify_cohort_manifest(cohort_dir) is True

    group = zarr.open_group(str(cohort_dir / "shard_0000.zarr"), mode="r")
    assert group.attrs["assembly"] == "GRCh38"
    assert group.attrs["source"] == "1000_genomes_nygc_30x"

    split_dir = tmp_path / "nygc_split"
    mod.split_zarr_cohort(cohort_dir, split_dir, seed=42, train_samples=6, train_shard_size=4)
    train_shard = zarr.open_group(str(split_dir / "train" / "shard_0000.zarr"), mode="r")
    assert train_shard.attrs["assembly"] == "GRCh38"
    assert train_shard.attrs["source"] == "1000_genomes_nygc_30x"
    assert "nygc30x-grch38" in mod.SOURCE_PRESETS


def test_min_bp_skips_variants_below_threshold(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    panel_path = tmp_path / "test.panel"
    vcf_path = tmp_path / "test_chr22.vcf.gz"
    cohort_dir = tmp_path / "cohort_min_bp"

    _write_synthetic_panel(panel_path)
    _write_synthetic_vcf_gz(vcf_path)

    summary = mod.prepare_from_local_files(
        vcf_path,
        panel_path,
        cohort_dir,
        target_loci=3,
        min_maf=0.05,
        min_bp=16000500,
    )

    assert summary["n_loci"] == 3
    assert summary["pos_bp_min"] == 16000500
    assert summary["pos_bp_max"] == 16002000

    dataset = ZarrCohortDataset(cohort_dir, verify_manifest=True)
    first = next(iter(dataset))
    assert np.array_equal(
        first.positions_bp, np.array([16000500, 16001100, 16002000], dtype=np.int64)
    )

    with pytest.raises(ValueError, match="min_bp"):
        mod.prepare_from_local_files(
            vcf_path,
            panel_path,
            tmp_path / "cohort_bad_min_bp",
            target_loci=1,
            min_bp=-1,
        )
