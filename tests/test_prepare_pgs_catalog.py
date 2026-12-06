"""Portable unit tests for `scripts/prepare_pgs_catalog.py` (no network calls)."""

from __future__ import annotations

import gzip
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import zarr

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_pgs_catalog.py"


def _load_pgs_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_pgs_catalog", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_is_permissive_license_filtering() -> None:
    mod = _load_pgs_module()

    assert mod.is_permissive_license("CC0 1.0 Universal (CC0 1.0) Public Domain Dedication")
    assert mod.is_permissive_license("CC BY 4.0")
    assert mod.is_permissive_license(
        "PGS obtained from the Catalog should be cited appropriately. "
        "See EBI Terms of Use (https://www.ebi.ac.uk/about/terms-of-use/) for additional details."
    )

    assert not mod.is_permissive_license(None)
    assert not mod.is_permissive_license("   ")
    assert not mod.is_permissive_license("CC BY-NC 4.0")
    assert not mod.is_permissive_license("Non-commercial research use only")
    assert not mod.is_permissive_license(
        "Freely available to the academic community for research use. "
        "Parties interested in using the scores for commercial purposes should contact Broad."
    )
    assert not mod.is_permissive_license(
        "CC BY 4.0",
        terms_licenses="Restricted: academic use only",
    )


def test_filter_permissive_scores_requires_license_and_grch38_url() -> None:
    mod = _load_pgs_module()

    records = [
        {
            "id": "PGS000001",
            "license": "CC0 1.0 Universal",
            "ftp_harmonized_scoring_files": {
                "GRCh38": {"positions": "https://example.org/PGS000001_hmPOS_GRCh38.txt.gz"}
            },
        },
        {
            "id": "PGS000002",
            "license": "CC BY-NC 4.0",
            "ftp_harmonized_scoring_files": {
                "GRCh38": {"positions": "https://example.org/PGS000002_hmPOS_GRCh38.txt.gz"}
            },
        },
        {
            "id": "PGS000003",
            "license": "CC BY 4.0",
            "terms_licenses": "Non-commercial use only",
            "ftp_harmonized_scoring_files": {
                "GRCh38": {"positions": "https://example.org/PGS000003_hmPOS_GRCh38.txt.gz"}
            },
        },
        {
            "id": "PGS000004",
            "license": "CC0 1.0 Universal",
            "ftp_harmonized_scoring_files": {"GRCh37": {"positions": "https://example.org/37.gz"}},
        },
    ]

    kept = mod.filter_permissive_scores(records)
    assert [item["id"] for item in kept] == ["PGS000001"]


def test_parse_grch38_scoring_file_and_zarr_overlap(tmp_path: Path) -> None:
    mod = _load_pgs_module()

    pgs_gz = tmp_path / "PGS_TEST_hmPOS_GRCh38.txt.gz"
    lines = [
        "#pgs_id=PGS_TEST",
        "#HmPOS_build=GRCh38",
        "rsID\tchr_name\teffect_allele\tother_allele\teffect_weight\thm_chr\thm_pos\thm_inferOtherAllele",
        "rs1\t22\tT\tC\t0.5\t22\t17000061\t",
        "rs2\t22\tT\t\t-0.25\tchr22\t17000158\tC",
        "rs3\t22\tA\tG\t1.0\t22\t17001196\t",
        "rs4\t1\tA\tG\t0.8\t1\t123456\t",
        "rs5\t22\tINDEL\tA\t0.3\t22\t17001935\t",
    ]
    with gzip.open(pgs_gz, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    header_meta, variants = mod.parse_pgs_header_and_chr_variants(pgs_gz, target_chr="22")
    assert header_meta["pgs_id"] == "PGS_TEST"
    assert header_meta["HmPOS_build"] == "GRCh38"
    assert len(variants) == 3
    assert variants[1].other_allele == "C"

    shard = tmp_path / "val" / "shard_0000.zarr"
    group = zarr.open_group(shard, mode="w")
    group.create_array("chromosomes", data=np.array([22, 22, 22, 22], dtype=np.uint8))
    group.create_array(
        "positions_bp",
        data=np.array([17000061, 17000158, 17001196, 17001935], dtype=np.int64),
    )
    # 67='C', 84='T', 71='G', 65='A'
    group.create_array("ref_alleles", data=np.array([67, 84, 71, 65], dtype=np.uint8))
    group.create_array("alt_alleles", data=np.array([84, 67, 84, 71], dtype=np.uint8))
    # Sample 0: alt dosages [2, 1, 0, 1] -> rs1(eff=T=alt): 0.5*2=1.0; rs2(eff=T=ref): -0.25*(2-1)=-0.25; rs3 mismatch
    # Sample 1: alt dosages [0, 2, 1, 0] -> rs1: 0.0; rs2: -0.25*(2-2)=0.0; rs3 mismatch
    haps = np.array(
        [
            [[1, 1], [1, 0], [0, 0], [0, 1]],
            [[0, 0], [1, 1], [1, 0], [0, 0]],
        ],
        dtype=np.uint8,
    )
    group.create_array("haplotypes", data=haps)

    pos_bp, ref_bases, alt_bases, dosages = mod.load_zarr_chr_loci_and_dosages(
        tmp_path / "val",
        target_chr=22,
    )
    overlap = mod.compute_linear_pgs_scores(variants, pos_bp, ref_bases, alt_bases, dosages)
    assert overlap.n_chr22_variants == 3
    assert overlap.n_overlap_snps == 2
    assert overlap.matched_positions == (17000061, 17000158)
    np.testing.assert_allclose(overlap.scores, np.array([0.75, 0.0], dtype=np.float64))


def test_evaluate_pgs_score_with_embeddings_deterministic() -> None:
    mod = _load_pgs_module()
    rng = np.random.default_rng(7)
    n_samples = 40
    n_loci = 6

    dosages = rng.integers(0, 3, size=(n_samples, n_loci)).astype(np.float64)
    positions_bp = np.arange(17000000, 17000000 + n_loci * 100, 100, dtype=np.int64)
    ref_bases = np.array(["A"] * n_loci, dtype="U1")
    alt_bases = np.array(["G"] * n_loci, dtype="U1")

    variants = [
        mod.PGSScoringVariant("22", int(positions_bp[i]), "G", "A", float(i + 1) * 0.2)
        for i in range(4)
    ]
    overlap = mod.compute_linear_pgs_scores(variants, positions_bp, ref_bases, alt_bases, dosages)
    embeddings = np.column_stack(
        [
            overlap.scores,
            dosages[:, :4],
            rng.normal(0.0, 0.1, size=(n_samples, 3)),
        ]
    ).astype(np.float64)

    metrics = mod.evaluate_pgs_score_with_embeddings(
        pgs_id="PGS_SYNTH",
        trait_reported="Synthetic Trait",
        license_text="CC0 1.0",
        variants=variants,
        embeddings=embeddings,
        positions_bp=positions_bp,
        ref_bases=ref_bases,
        alt_bases=alt_bases,
        dosages=dosages,
        seed=42,
    )
    assert metrics.n_chr22_variants == 4
    assert metrics.n_overlap_snps == 4
    assert metrics.ridge_probe_r2 > 0.1
    assert metrics.ridge_probe_pearson_r > 0.85
    assert metrics.ridge_probe_auroc > 0.85
