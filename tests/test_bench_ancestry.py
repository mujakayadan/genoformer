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
