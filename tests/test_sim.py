"""Tests for the isolated synthetic cohort Zarr v3 simulator (T-005)."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pytest import CaptureFixture

from genoformer.data.zarr_v3 import ZarrV3Group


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

    shard0 = ZarrV3Group.open(out_dir / "shard_0000.zarr")
    assert shard0.attributes["genoformer_zarr_schema"] == "1.0"
    assert shard0.attributes["chromosome"] == "22"
    assert shard0.attributes["n_samples"] == 250
    assert shard0.attributes["n_loci"] == 64

    hap_arr = shard0.open_array("haplotypes")
    assert hap_arr.shape == (250, 64, 2)
    assert hap_arr.data_type == "uint8"
    hap_data = hap_arr.read_all()
    assert all(val in (0, 1) for val in hap_data)

    pos_bp = shard0.open_array("positions_bp").read_all()
    assert len(pos_bp) == 64
    assert all(pos_bp[i] < pos_bp[i + 1] for i in range(len(pos_bp) - 1))

    pos_cm = shard0.open_array("positions_cm").read_all()
    assert len(pos_cm) == 64
    assert all(pos_cm[i] <= pos_cm[i + 1] for i in range(len(pos_cm) - 1))

    ga_data = shard0.open_array("global_ancestry").read_all()
    assert len(ga_data) == 250 * 3
    for row in range(250):
        row_sum = sum(ga_data[row * 3 : (row + 1) * 3])
        assert row_sum == pytest.approx(1.0, abs=1e-4)

    # Planted IBD segments must match identical haplotype alleles in shard
    ibd_group = shard0.open_group("ibd")
    sa_list = ibd_group.open_array("sample_a").read_all()
    sb_list = ibd_group.open_array("sample_b").read_all()
    sbp_list = ibd_group.open_array("start_bp").read_all()
    ebp_list = ibd_group.open_array("end_bp").read_all()
    ha_list = ibd_group.open_array("hap_a").read_all()
    hb_list = ibd_group.open_array("hap_b").read_all()
    assert len(sa_list) > 0

    bp_to_idx = {int(bp): idx for idx, bp in enumerate(pos_bp)}
    for sa, sb, sbp, ebp, ha, hb in zip(
        sa_list, sb_list, sbp_list, ebp_list, ha_list, hb_list, strict=True
    ):
        start_i = bp_to_idx[int(sbp)]
        end_i = bp_to_idx[int(ebp)]
        for locus in range(start_i, end_i + 1):
            val_a = hap_data[(int(sa) * 64 + locus) * 2 + int(ha)]
            val_b = hap_data[(int(sb) * 64 + locus) * 2 + int(hb)]
            assert val_a == val_b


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
        grp_a = ZarrV3Group.open(dir_a / shard_name)
        grp_b = ZarrV3Group.open(dir_b / shard_name)
        assert (
            grp_a.open_array("haplotypes").read_all() == grp_b.open_array("haplotypes").read_all()
        )
        assert (
            grp_a.open_array("lai_tracts").read_all() == grp_b.open_array("lai_tracts").read_all()
        )
        assert (
            grp_a.open_array("positions_bp").read_all()
            == grp_b.open_array("positions_bp").read_all()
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
