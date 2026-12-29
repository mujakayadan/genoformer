"""Tests for Challenge Arms C (Global Ancestry) and D (Local Ancestry Inference)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from genoformer.bench.ancestry import (
    GlobalAncestryBenchConfig,
    LAIBenchConfig,
    _resolve_external_executable,
    compute_classification_accuracy,
    compute_cross_entropy,
    compute_dirichlet_l1_error,
    compute_macro_f1,
    compute_simplex_l1_error,
    compute_switch_boundary_precision_recall,
    extract_switch_positions,
    register_ancestry_arms,
    run_global_ancestry_benchmark,
    run_lai_benchmark,
)
from genoformer.bench.common import BenchmarkContext, BenchmarkRunner, validate_output_path
from genoformer.logger import StructuredLogger


def test_global_ancestry_metric_math() -> None:
    """Verify exact accuracy, Dirichlet L1, simplex L1, and cross-entropy math."""
    y_true = np.array([0, 1, 2, 0])
    y_pred = np.array([0, 1, 1, 0])
    assert compute_classification_accuracy(y_true, y_pred) == pytest.approx(0.75)

    p_true = np.array([[1.0, 0.0, 0.0], [0.2, 0.5, 0.3]], dtype=np.float64)
    p_pred = np.array([[0.8, 0.1, 0.1], [0.2, 0.4, 0.4]], dtype=np.float64)
    # |diff| = [[0.2, 0.1, 0.1], [0.0, 0.1, 0.1]] -> sum = 0.6, count = 6 -> mean = 0.1
    assert compute_dirichlet_l1_error(p_true, p_pred) == pytest.approx(0.1)
    # per-sample sum = [0.4, 0.2] -> mean = 0.3
    assert compute_simplex_l1_error(p_true, p_pred) == pytest.approx(0.3)

    expected_ce = -0.5 * (np.log(0.8) + (0.2 * np.log(0.2) + 0.5 * np.log(0.4) + 0.3 * np.log(0.4)))
    assert compute_cross_entropy(p_true, p_pred) == pytest.approx(float(expected_ce))


def test_macro_f1_math_and_edge_cases() -> None:
    """Verify macro-F1 calculation and handling of absent classes."""
    y_true = np.array([[0, 0, 1, 1], [0, 1, 1, 0]])
    y_pred = np.array([[0, 0, 1, 0], [0, 1, 1, 0]])
    # Class 0: TP=4, FP=1, FN=0 -> F1 = 8/9
    # Class 1: TP=3, FP=0, FN=1 -> F1 = 6/7
    # Class 2 has support=0 -> skipped
    assert compute_macro_f1(y_true, y_pred, n_classes=3) == pytest.approx(
        (8.0 / 9.0 + 6.0 / 7.0) / 2.0
    )

    with pytest.raises(ValueError, match="non-empty and identical"):
        compute_macro_f1(np.array([0, 1]), np.array([0]), n_classes=2)


def test_switch_boundary_precision_and_recall() -> None:
    """Verify switch-point extraction and 1-to-1 tolerance-window matching."""
    y_true = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 2, 2]])
    # True switches at indices 4 and 8.
    assert np.array_equal(extract_switch_positions(y_true[0]), np.array([4, 8]))

    # Predicted switches at 3 (within tol=1 of 4), 4 (duplicate near 4, unmatched), and 8 (exact).
    y_pred = np.array([[0, 0, 0, 1, 0, 0, 0, 0, 2, 2]])
    # Pred switches: 3, 4, 8 -> 2 matched out of 3 pred, 2 out of 2 true.
    prec, rec, n_true, n_pred = compute_switch_boundary_precision_recall(
        y_true, y_pred, tolerance_loci=1
    )
    assert n_true == 2
    assert n_pred == 3
    assert prec == pytest.approx(2.0 / 3.0)
    assert rec == pytest.approx(1.0)

    # Zero-switch edge cases.
    flat = np.zeros((2, 6), dtype=np.int64)
    p_flat, r_flat, _, _ = compute_switch_boundary_precision_recall(flat, flat, tolerance_loci=2)
    assert (p_flat, r_flat) == (1.0, 1.0)

    p_miss, r_miss, _, _ = compute_switch_boundary_precision_recall(y_true, y_true[:, :10] * 0)
    assert (p_miss, r_miss) == (0.0, 0.0)


def test_arm_c_fixed_seed_determinism_and_baselines() -> None:
    """Verify Challenge Arm C runs deterministically and compares all three methods."""
    stream_a = StringIO()
    stream_b = StringIO()
    cfg = GlobalAncestryBenchConfig(
        seed=123,
        n_reference=90,
        n_eval=60,
        n_snps=192,
        n_super_pops=4,
        n_sub_pops_per_super=2,
    )
    res_a = run_global_ancestry_benchmark(cfg, logger=StructuredLogger("test.c", stream=stream_a))
    res_b = run_global_ancestry_benchmark(cfg, logger=StructuredLogger("test.c", stream=stream_b))

    assert [m.method for m in res_a] == ["Genoformer", "Neural ADMIXTURE", "ADMIXTURE"]
    for m_a, m_b in zip(res_a, res_b, strict=True):
        assert m_a.super_population_accuracy == m_b.super_population_accuracy
        assert m_a.sub_population_accuracy == m_b.sub_population_accuracy
        assert m_a.dirichlet_l1_error == m_b.dirichlet_l1_error
        assert m_a.simplex_l1_error == m_b.simplex_l1_error
        assert m_a.cross_entropy == m_b.cross_entropy
        assert m_a.super_population_accuracy >= 0.70
        assert m_a.dirichlet_l1_error <= 0.20

    assert "completed Arm C method evaluation" in stream_a.getvalue()


def test_arm_d_fixed_seed_determinism_and_regimes() -> None:
    """Verify Challenge Arm D runs deterministically across inter/intracontinental cohorts."""
    stream = StringIO()
    cfg = LAIBenchConfig(
        seed=77,
        n_reference_haps=64,
        n_eval_haps=12,
        n_snps=256,
        n_pops=3,
        window_size=16,
        boundary_tolerance_loci=12,
    )
    res_a = run_lai_benchmark(cfg, logger=StructuredLogger("test.d", stream=stream))
    res_b = run_lai_benchmark(cfg, logger=StructuredLogger("test.d", stream=StringIO()))

    assert [m.method for m in res_a] == ["Genoformer", "Gnomix", "RFMix"]
    for m_a, m_b in zip(res_a, res_b, strict=True):
        assert m_a.overall == m_b.overall
        assert m_a.intercontinental == m_b.intercontinental
        assert m_a.intracontinental == m_b.intracontinental
        assert m_a.intercontinental.per_snp_accuracy >= 0.65
        assert m_a.overall.macro_f1 >= 0.55

    assert "completed Arm D method evaluation" in stream.getvalue()


def test_security_path_and_binary_validation(tmp_path: Path) -> None:
    """Reject path traversal, null bytes, and non-allowlisted external binaries."""
    with pytest.raises(ValueError, match="traversal"):
        validate_output_path(Path("paper/../secrets.tex"))

    with pytest.raises(ValueError, match="null bytes"):
        validate_output_path(Path("bad\x00path.json"))

    with pytest.raises(ValueError, match="escapes allowed root"):
        validate_output_path(tmp_path.parent / "escape.tex", allowed_root=tmp_path)

    with pytest.raises(ValueError, match="unsupported external baseline binary"):
        _resolve_external_executable("rm")


def test_benchmark_runner_exports_json_and_latex(tmp_path: Path) -> None:
    """Verify BenchmarkRunner integration for Arms C-D and JSON/LaTeX export."""
    log_stream = StringIO()
    logger = StructuredLogger("test.bench.ancestry", stream=log_stream)
    runner = BenchmarkRunner(logger=logger)
    register_ancestry_arms(runner, logger=logger)
    assert runner.registered_arms() == ("global-ancestry", "lai")

    out_dir = tmp_path / "json"
    tex_dir = tmp_path / "latex"
    ctx = BenchmarkContext(
        seed=42,
        n_samples=32,
        n_loci=256,
        output_dir=out_dir,
        latex_dir=tex_dir,
    )
    report = runner.run_suite("all", ctx)
    assert len(report.arms) == 2
    assert report.arms[0].arm == "global-ancestry"
    assert report.arms[0].arm_id == "Arm C"
    assert report.arms[1].arm == "lai"
    assert report.arms[1].arm_id == "Arm D"
    assert report.arms[1].passed is True

    arm_c_json = out_dir / "arm_c_global_ancestry.json"
    arm_d_json = out_dir / "arm_d_lai.json"
    arm_c_tex = tex_dir / "arm_c_global_ancestry.tex"
    arm_d_tex = tex_dir / "arm_d_lai.tex"
    for artifact in (arm_c_json, arm_d_json, arm_c_tex, arm_d_tex):
        assert artifact.is_file()

    tex_c_text = arm_c_tex.read_text(encoding="utf-8")
    tex_d_text = arm_d_tex.read_text(encoding="utf-8")
    assert r"\begin{tabular}" in tex_c_text
    assert r"\label{tab:arm_c_global_ancestry}" in tex_c_text
    assert "Neural ADMIXTURE" in tex_c_text
    assert r"\begin{tabular}" in tex_d_text
    assert r"\label{tab:arm_d_lai}" in tex_d_text
    assert "Gnomix" in tex_d_text
    assert "Benchmark suite finished" in log_stream.getvalue()


def test_arm_c_checkpoint_and_zarr_cohort_end_to_end(tmp_path: Path) -> None:
    """Verify Challenge Arm C evaluates a real checkpoint on Zarr global_ancestry labels."""
    import zarr

    from genoformer.model.checkpoints import save_checkpoint
    from genoformer.model.config import GenoformerModelConfig
    from genoformer.train import Phase1PretrainModel

    config = GenoformerModelConfig(
        d_model=32,
        n_heads=4,
        n_local_layers=1,
        n_global_layers=1,
        window_size=16,
        use_natten=False,
    )
    model = Phase1PretrainModel(config, contrastive_dim=16)
    ckpt_dir = tmp_path / "ckpt_step_10"
    save_checkpoint(model, ckpt_dir, step=10, epoch=1, config=config.model_dump())

    cohort_dir = tmp_path / "val_cohort"
    cohort_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = cohort_dir / "shard_0000.zarr"
    root = zarr.open_group(shard_dir, mode="w", zarr_format=3)
    root.attrs["genoformer_zarr_schema"] = "1.0"
    root.attrs["shard_id"] = "shard_0000"

    n_samples = 10
    n_loci = 32
    n_pops = 5
    rng = np.random.default_rng(7)
    haps = rng.integers(0, 2, size=(n_samples, n_loci, 2), dtype=np.uint8)
    lais = rng.integers(0, n_pops, size=(n_samples, n_loci, 2), dtype=np.uint8)
    ga = rng.dirichlet(np.ones(n_pops), size=n_samples).astype(np.float32)

    root.create_array("haplotypes", data=haps, chunks=(n_samples, n_loci, 2))
    root.create_array("lai_tracts", data=lais, chunks=(n_samples, n_loci, 2))
    root.create_array("global_ancestry", data=ga, chunks=(n_samples, n_pops))
    root.create_array("chromosomes", data=np.full(n_loci, 22, dtype=np.uint8), chunks=(n_loci,))
    root.create_array(
        "positions_bp",
        data=np.arange(16_000_000, 16_000_000 + n_loci * 1000, 1000, dtype=np.int64),
        chunks=(n_loci,),
    )
    root.create_array(
        "positions_cm", data=np.linspace(0.0, 2.0, n_loci, dtype=np.float32), chunks=(n_loci,)
    )
    root.create_array("ref_alleles", data=np.zeros(n_loci, dtype=np.uint8), chunks=(n_loci,))
    root.create_array("alt_alleles", data=np.ones(n_loci, dtype=np.uint8), chunks=(n_loci,))

    runner = BenchmarkRunner()
    register_ancestry_arms(runner)
    out_dir = tmp_path / "out"
    tex_dir = tmp_path / "tex"
    ctx = BenchmarkContext(
        checkpoint_path=ckpt_dir,
        cohort_dir=cohort_dir,
        seed=42,
        n_samples=n_samples,
        n_loci=n_loci,
        output_dir=out_dir,
        latex_dir=tex_dir,
    )
    result_a = runner.run_arm("global-ancestry", ctx)
    result_b = runner.run_arm(
        "global-ancestry",
        ctx.model_copy(update={"output_dir": None, "latex_dir": None}),
    )

    assert result_a.arm == "global-ancestry"
    assert result_a.arm_id == "Arm C"
    assert result_a.n_samples == n_samples
    assert result_a.n_loci == n_loci
    assert set(result_a.metrics.keys()) == {
        "super_population_accuracy",
        "sub_population_accuracy",
        "dirichlet_l1_error",
        "simplex_l1_error",
        "cross_entropy",
    }
    assert result_a.metrics == result_b.metrics
    assert 0.0 <= result_a.metrics["super_population_accuracy"] <= 1.0
    assert result_a.metrics["dirichlet_l1_error"] >= 0.0
    assert result_a.metrics["simplex_l1_error"] >= 0.0
    assert result_a.metrics["cross_entropy"] >= 0.0
    assert "dosage_linear_probe" in result_a.baselines
    assert any("probe_split=train:7/eval:3" in note for note in result_a.notes)
    assert (out_dir / "arm_c_global_ancestry.json").is_file()
    assert (tex_dir / "arm_c_global_ancestry.tex").is_file()


def test_arm_d_checkpoint_and_zarr_cohort_end_to_end(tmp_path: Path) -> None:
    """Verify Challenge Arm D evaluates a real checkpoint on Zarr lai_tracts labels."""
    import zarr

    from genoformer.model.checkpoints import save_checkpoint
    from genoformer.model.config import GenoformerModelConfig
    from genoformer.train import Phase1PretrainModel

    config = GenoformerModelConfig(
        d_model=32,
        n_heads=4,
        n_local_layers=1,
        n_global_layers=1,
        window_size=16,
        use_natten=False,
    )
    model = Phase1PretrainModel(config, contrastive_dim=16)
    ckpt_dir = tmp_path / "ckpt_step_10"
    save_checkpoint(model, ckpt_dir, step=10, epoch=1, config=config.model_dump())

    cohort_dir = tmp_path / "val_cohort"
    cohort_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = cohort_dir / "shard_0000.zarr"
    root = zarr.open_group(shard_dir, mode="w", zarr_format=3)
    root.attrs["genoformer_zarr_schema"] = "1.0"
    root.attrs["shard_id"] = "shard_0000"

    n_samples = 10
    n_loci = 32
    n_pops = 4
    rng = np.random.default_rng(11)
    haps = rng.integers(0, 2, size=(n_samples, n_loci, 2), dtype=np.uint8)
    lais = np.zeros((n_samples, n_loci, 2), dtype=np.uint8)
    lais[:, 8:16, :] = 1
    lais[:, 16:24, :] = 2
    lais[:, 24:, :] = 3
    ga = rng.dirichlet(np.ones(n_pops), size=n_samples).astype(np.float32)

    root.create_array("haplotypes", data=haps, chunks=(n_samples, n_loci, 2))
    root.create_array("lai_tracts", data=lais, chunks=(n_samples, n_loci, 2))
    root.create_array("global_ancestry", data=ga, chunks=(n_samples, n_pops))
    root.create_array("chromosomes", data=np.full(n_loci, 22, dtype=np.uint8), chunks=(n_loci,))
    root.create_array(
        "positions_bp",
        data=np.arange(16_000_000, 16_000_000 + n_loci * 1000, 1000, dtype=np.int64),
        chunks=(n_loci,),
    )
    root.create_array(
        "positions_cm", data=np.linspace(0.0, 2.0, n_loci, dtype=np.float32), chunks=(n_loci,)
    )
    root.create_array("ref_alleles", data=np.zeros(n_loci, dtype=np.uint8), chunks=(n_loci,))
    root.create_array("alt_alleles", data=np.ones(n_loci, dtype=np.uint8), chunks=(n_loci,))

    runner = BenchmarkRunner()
    register_ancestry_arms(runner)
    out_dir = tmp_path / "out"
    tex_dir = tmp_path / "tex"
    ctx = BenchmarkContext(
        checkpoint_path=ckpt_dir,
        cohort_dir=cohort_dir,
        seed=42,
        n_samples=n_samples,
        n_loci=n_loci,
        output_dir=out_dir,
        latex_dir=tex_dir,
    )
    result_a = runner.run_arm("lai", ctx)
    result_b = runner.run_arm(
        "lai",
        ctx.model_copy(update={"output_dir": None, "latex_dir": None}),
    )

    assert result_a.arm == "lai"
    assert result_a.arm_id == "Arm D"
    assert result_a.n_samples == n_samples
    assert result_a.n_loci == n_loci
    assert set(result_a.metrics.keys()) == {
        "per_snp_accuracy",
        "macro_f1",
        "switch_boundary_precision",
        "switch_boundary_recall",
    }
    assert result_a.metrics == result_b.metrics
    for val in result_a.metrics.values():
        assert 0.0 <= val <= 1.0
    assert "dosage_linear_probe" in result_a.baselines
    assert any("probe_split=train:7/eval:3" in note for note in result_a.notes)
    assert (out_dir / "arm_d_lai.json").is_file()
    assert (tex_dir / "arm_d_lai.tex").is_file()


def test_arm_c_multi_window_pooling_groups_by_individual(tmp_path: Path) -> None:
    import zarr

    from genoformer.bench.ancestry import evaluate_global_ancestry_multi_window
    from genoformer.model.checkpoints import save_checkpoint
    from genoformer.model.config import GenoformerModelConfig
    from genoformer.train import Phase1PretrainModel

    cfg = GenoformerModelConfig(
        d_model=32,
        n_heads=4,
        n_local_layers=1,
        n_global_layers=1,
        window_size=16,
        n_ancestry_pops=3,
        use_natten=False,
    )
    model = Phase1PretrainModel(cfg)
    ckpt_dir = tmp_path / "ckpt_mw"
    save_checkpoint(model, ckpt_dir, config=cfg.model_dump(mode="json"))

    n_samples = 10
    n_loci = 32  # 2 windows of 16 per chromosome
    cohort_dirs: list[Path] = []
    for chrom in (21, 22):
        cdir = tmp_path / f"cohort_chr{chrom}"
        cdir.mkdir()
        shard = cdir / "shard_0000.zarr"
        root = zarr.open_group(shard, mode="w")
        root.attrs["genoformer_zarr_schema"] = "1.0"
        rng = np.random.default_rng(chrom)
        haps = rng.integers(0, 2, size=(n_samples, n_loci, 2), dtype=np.uint8)
        lai = np.zeros((n_samples, n_loci, 2), dtype=np.uint8)
        ga = np.zeros((n_samples, 3), dtype=np.float32)
        for i in range(n_samples):
            ga[i, i % 3] = 1.0
        root.create_array("haplotypes", data=haps, chunks=(n_samples, n_loci, 2))
        root.create_array("lai_tracts", data=lai, chunks=(n_samples, n_loci, 2))
        root.create_array("global_ancestry", data=ga, chunks=(n_samples, 3))
        root.create_array("chromosomes", data=np.full(n_loci, chrom, dtype=np.uint8))
        root.create_array("positions_bp", data=np.arange(1, n_loci + 1, dtype=np.int64) * 1000)
        root.create_array("positions_cm", data=np.linspace(0.0, 1.0, n_loci, dtype=np.float32))
        root.create_array("ref_alleles", data=np.zeros(n_loci, dtype=np.uint8))
        root.create_array("alt_alleles", data=np.ones(n_loci, dtype=np.uint8))
        cohort_dirs.append(cdir)

    out_dir = tmp_path / "mw_out"
    res = evaluate_global_ancestry_multi_window(
        ckpt_dir,
        cohort_dirs,
        max_individuals=n_samples,
        max_windows_per_chrom=2,
        max_loci=16,
        seed=42,
        output_dir=out_dir,
    )
    assert res.arm == "global-ancestry-multi-window"
    assert res.n_samples == n_samples
    assert "ancestry_head_pooled" in res.baselines
    assert any("total_windows=40" in note for note in res.notes)
    assert any("windows_per_individual=4.0" in note for note in res.notes)
    assert (out_dir / "arm_c_multi_window.json").is_file()
