"""Tests for the isolated synthetic cohort Zarr v3 simulator (T-005)."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from pytest import CaptureFixture

from genoformer.data.zarr_v3 import open_zarr_array


def _sim_modules() -> tuple[Any, Any]:
    """Load scripts.sim modules with repository root on sys.path."""
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    return (
        importlib.import_module("scripts.sim.generate"),
        importlib.import_module("scripts.sim.zarr_io"),
    )


def test_smoke_generates_1000_chr22_genomes_with_zarr_v3_and_manifest(
    tmp_path: Path,
) -> None:
    sim_gen, sim_zarr = _sim_modules()
    out_dir = tmp_path / "chr22_smoke"
    summary = sim_gen.run_simulation(
        sim_gen.SimulationConfig(
            output_dir=out_dir,
            engine="mock",
            chrom="22",
            samples=1000,
            loci=64,
            shard_size=250,
            seed=42,
        )
    )

    assert summary.genoformer_zarr_schema == sim_zarr.ZARR_SCHEMA_VERSION
    assert summary.samples == 1000
    assert summary.loci == 64
    assert summary.shard_count == 4
    assert sim_zarr.verify_sha256_manifest(out_dir) is True

    # Cross-check with official zarr.open_group reader
    shard0 = zarr.open_group(out_dir / "shard_0000.zarr", mode="r")
    assert shard0.metadata.zarr_format == 3
    assert shard0.attrs["genoformer_zarr_schema"] == "1.0"
    assert shard0.attrs["chromosome"] == "22"
    assert shard0.attrs["n_samples"] == 250
    assert shard0.attrs["n_loci"] == 64

    hap_arr = open_zarr_array(shard0, "haplotypes")
    assert hap_arr.shape == (250, 64, 2)
    assert str(hap_arr.dtype) == "uint8"
    hap_data = np.asarray(hap_arr[:])
    assert bool(np.all((hap_data == 0) | (hap_data == 1)))

    pos_bp = np.asarray(open_zarr_array(shard0, "positions_bp")[:])
    assert pos_bp.shape == (64,)
    assert bool(np.all(pos_bp[1:] > pos_bp[:-1]))

    pos_cm = np.asarray(open_zarr_array(shard0, "positions_cm")[:])
    assert pos_cm.shape == (64,)
    assert bool(np.all(pos_cm[1:] >= pos_cm[:-1]))

    ga_data = np.asarray(open_zarr_array(shard0, "global_ancestry")[:])
    assert ga_data.shape == (250, 3)
    assert np.allclose(ga_data.sum(axis=1), 1.0, atol=1e-4)

    # Planted IBD segments must match identical haplotype alleles in shard
    ibd_group = shard0["ibd"]
    assert isinstance(ibd_group, zarr.Group)
    sa_list = np.asarray(open_zarr_array(ibd_group, "sample_a")[:])
    sb_list = np.asarray(open_zarr_array(ibd_group, "sample_b")[:])
    sbp_list = np.asarray(open_zarr_array(ibd_group, "start_bp")[:])
    ebp_list = np.asarray(open_zarr_array(ibd_group, "end_bp")[:])
    ha_list = np.asarray(open_zarr_array(ibd_group, "hap_a")[:])
    hb_list = np.asarray(open_zarr_array(ibd_group, "hap_b")[:])
    assert sa_list.size > 0

    bp_to_idx = {int(bp): idx for idx, bp in enumerate(pos_bp.tolist())}
    for sa, sb, sbp, ebp, ha, hb in zip(
        sa_list.tolist(),
        sb_list.tolist(),
        sbp_list.tolist(),
        ebp_list.tolist(),
        ha_list.tolist(),
        hb_list.tolist(),
        strict=True,
    ):
        start_i = bp_to_idx[int(sbp)]
        end_i = bp_to_idx[int(ebp)]
        assert np.array_equal(
            hap_data[sa, start_i : end_i + 1, ha],
            hap_data[sb, start_i : end_i + 1, hb],
        )


def test_simulation_is_deterministic_for_fixed_seed(tmp_path: Path) -> None:
    sim_gen, _ = _sim_modules()
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    sim_gen.run_simulation(
        sim_gen.SimulationConfig(output_dir=dir_a, samples=16, loci=32, shard_size=8, seed=123)
    )
    sim_gen.run_simulation(
        sim_gen.SimulationConfig(output_dir=dir_b, samples=16, loci=32, shard_size=8, seed=123)
    )

    for shard_name in ("shard_0000.zarr", "shard_0001.zarr"):
        grp_a = zarr.open_group(dir_a / shard_name, mode="r")
        grp_b = zarr.open_group(dir_b / shard_name, mode="r")
        assert np.array_equal(
            np.asarray(open_zarr_array(grp_a, "haplotypes")[:]),
            np.asarray(open_zarr_array(grp_b, "haplotypes")[:]),
        )
        assert np.array_equal(
            np.asarray(open_zarr_array(grp_a, "lai_tracts")[:]),
            np.asarray(open_zarr_array(grp_b, "lai_tracts")[:]),
        )
        assert np.array_equal(
            np.asarray(open_zarr_array(grp_a, "positions_bp")[:]),
            np.asarray(open_zarr_array(grp_b, "positions_bp")[:]),
        )


def test_manifest_detects_tampered_shard_file(tmp_path: Path) -> None:
    sim_gen, sim_zarr = _sim_modules()
    out_dir = tmp_path / "tamper_cohort"
    sim_gen.run_simulation(
        sim_gen.SimulationConfig(output_dir=out_dir, samples=8, loci=16, shard_size=8, seed=7)
    )
    assert sim_zarr.verify_sha256_manifest(out_dir) is True

    chunk_file = out_dir / "shard_0000.zarr" / "haplotypes" / "c" / "0" / "0" / "0"
    chunk_file.write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        sim_zarr.verify_sha256_manifest(out_dir)


def test_sim_cli_outputs_json_stdout_and_stderr_diagnostics(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    sim_gen, _ = _sim_modules()
    out_dir = tmp_path / "cli_cohort"
    exit_code = sim_gen.main(
        [
            "--engine",
            "mock",
            "--chrom",
            "22",
            "--samples",
            "10",
            "--loci",
            "16",
            "--shard-size",
            "5",
            "--seed",
            "9",
            "--out",
            str(out_dir),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    stdout_payload = json.loads(captured.out.strip())
    assert stdout_payload["genoformer_zarr_schema"] == "1.0"
    assert stdout_payload["shard_count"] == 2

    stderr_lines = [json.loads(line) for line in captured.err.strip().splitlines()]
    assert all(entry["component"] == "genoformer.sim" for entry in stderr_lines)
    assert stderr_lines[0]["level"] == "INFO"


def test_sim_cli_rejects_invalid_arguments(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    sim_gen, _ = _sim_modules()
    bad_cases = [
        ["--samples", "1", "--out", str(tmp_path / "a")],
        ["--loci", "2", "--out", str(tmp_path / "b")],
        ["--chrom", "CHR99", "--out", str(tmp_path / "c")],
        ["--min-maf", "-0.1", "--out", str(tmp_path / "d")],
        ["--min-maf", "0.6", "--out", str(tmp_path / "e")],
        ["--out", "   "],
    ]
    for argv in bad_cases:
        assert sim_gen.main(argv) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        err_payload = json.loads(captured.err.strip())
        assert err_payload["level"] == "ERROR"


def test_src_genoformer_has_zero_gpl_simulator_imports() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "genoformer"
    forbidden = {"msprime", "stdpopsim"}
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (
                        f"Forbidden GPL import {alias.name} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden, (
                    f"Forbidden GPL import {node.module} in {py_file}"
                )


def test_min_maf_filters_biallelic_sites_in_coalescent_simulation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim_gen, _ = _sim_modules()

    # 10 diploid samples => 20 haplotypes.
    # Site 0: monomorphic 0 (MAF=0.0) -> excluded
    # Site 1: rare 1/20 (MAF=0.05) -> excluded
    # Site 2: multiallelic (contains 2) -> excluded
    # Site 3: common 5/20 (MAF=0.25) -> kept
    # Site 4: common major-alt 16/20 (MAF=0.20) -> kept
    # Site 5: rare major-alt 19/20 (MAF=0.05) -> excluded
    geno = np.zeros((6, 20), dtype=np.int8)
    geno[1, 0] = 1
    geno[2, 0] = 1
    geno[2, 1] = 2
    geno[3, :5] = 1
    geno[4, :16] = 1
    geno[5, :19] = 1

    class _FakeSite:
        def __init__(self, position: int) -> None:
            self.position = position

    class _FakeNode:
        def __init__(self, population: int) -> None:
            self.population = population

    class _FakeTS:
        def genotype_matrix(self) -> np.ndarray:
            return geno

        def sites(self) -> list[_FakeSite]:
            return [_FakeSite((i + 1) * 100) for i in range(6)]

        def samples(self) -> list[int]:
            return list(range(20))

        def node(self, node_id: int) -> _FakeNode:
            return _FakeNode(node_id % 3)

        def ibd_segments(self, **_kwargs: object) -> dict[tuple[int, int], list[object]]:
            return {}

    class _FakeDemography:
        @staticmethod
        def isolated_model(_sizes: list[int]) -> object:
            return object()

    class _FakeMsprime:
        __version__ = "1.4.5-fake"
        Demography = _FakeDemography

        @staticmethod
        def sim_ancestry(**_kwargs: object) -> _FakeTS:
            return _FakeTS()

        @staticmethod
        def sim_mutations(ts: _FakeTS, **_kwargs: object) -> _FakeTS:
            return ts

    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "msprime":
            return _FakeMsprime
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    out_dir = tmp_path / "maf_filtered"
    exit_code = sim_gen.main(
        [
            "--engine",
            "msprime",
            "--chrom",
            "22",
            "--samples",
            "10",
            "--loci",
            "8",
            "--shard-size",
            "10",
            "--min-maf",
            "0.2",
            "--out",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    shard0 = zarr.open_group(out_dir / "shard_0000.zarr", mode="r")
    assert shard0.attrs["n_loci"] == 2
    pos_bp = np.asarray(open_zarr_array(shard0, "positions_bp")[:])
    assert pos_bp.tolist() == [400, 500]

    hap = np.asarray(open_zarr_array(shard0, "haplotypes")[:])
    assert hap.shape == (10, 2, 2)
    flat_haps = hap.reshape(20, 2)
    alt_freqs = flat_haps.mean(axis=0)
    mafs = np.minimum(alt_freqs, 1.0 - alt_freqs)
    assert np.all(mafs >= 0.2)

    # Strict threshold with 0 passing sites fails cleanly
    with pytest.raises(RuntimeError, match=r"MAF >= 0\.5"):
        sim_gen.run_simulation(
            sim_gen.SimulationConfig(
                output_dir=tmp_path / "maf_empty",
                engine="msprime",
                samples=10,
                loci=8,
                shard_size=10,
                min_maf=0.5,
            )
        )


def test_multi_shard_coalescent_cohort_shares_identical_loci(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim_gen, _ = _sim_modules()

    # 12 diploid samples => 24 haplotypes, 5 common sites + 1 rare site.
    n_sites = 6
    geno = np.zeros((n_sites, 24), dtype=np.int8)
    for site in range(1, n_sites):
        geno[site, : 6 + site] = 1
    geno[0, 0] = 1  # rare, MAF ~0.04 => excluded at --min-maf 0.2

    class _FakeSite:
        def __init__(self, position: int) -> None:
            self.position = position

    class _FakeNode:
        def __init__(self, population: int) -> None:
            self.population = population

    class _FakeTS:
        def genotype_matrix(self) -> np.ndarray:
            return geno.copy()

        def sites(self) -> list[_FakeSite]:
            return [_FakeSite((i + 1) * 100) for i in range(n_sites)]

        def samples(self) -> list[int]:
            return list(range(24))

        def node(self, node_id: int) -> _FakeNode:
            return _FakeNode(node_id % 3)

        def ibd_segments(self, **_kwargs: object) -> dict[tuple[int, int], list[object]]:
            return {}

    class _FakeDemography:
        @staticmethod
        def isolated_model(_sizes: list[int]) -> object:
            return object()

    calls: list[int] = []

    class _FakeMsprime:
        __version__ = "1.4.5-fake"
        Demography = _FakeDemography

        @staticmethod
        def sim_ancestry(**_kwargs: object) -> _FakeTS:
            calls.append(1)
            return _FakeTS()

        @staticmethod
        def sim_mutations(ts: _FakeTS, **_kwargs: object) -> _FakeTS:
            return ts

    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "msprime":
            return _FakeMsprime
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    out_dir = tmp_path / "multi_shard"
    summary = sim_gen.run_simulation(
        sim_gen.SimulationConfig(
            output_dir=out_dir,
            engine="msprime",
            samples=12,
            loci=8,
            shard_size=5,
            min_maf=0.2,
        )
    )
    assert calls == [1]  # one simulation for the whole cohort
    assert summary.shard_count == 3

    positions: list[list[int]] = []
    sample_counts: list[int] = []
    for shard_name in summary.shard_names:
        shard = zarr.open_group(out_dir / shard_name, mode="r")
        positions.append(np.asarray(open_zarr_array(shard, "positions_bp")[:]).tolist())
        hap = np.asarray(open_zarr_array(shard, "haplotypes")[:])
        assert hap.shape[1] == 5
        assert shard.attrs["n_loci"] == 5
        sample_counts.append(int(hap.shape[0]))
    assert sample_counts == [5, 5, 2]
    assert positions[0] == positions[1] == positions[2] == [200, 300, 400, 500, 600]
