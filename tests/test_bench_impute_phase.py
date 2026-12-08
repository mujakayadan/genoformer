"""Unit and end-to-end tests for Challenge Arms A-B and shared bench core."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from genoformer.bench import (
    BenchmarkArmResult,
    BenchmarkContext,
    BenchmarkRunner,
    BenchmarkSuiteReport,
    compute_genotype_concordance,
    compute_r2,
    compute_switch_and_flip_errors,
    export_json_report,
    export_latex_table,
    register_imputation_phasing_arms,
    run_beagle_imputation,
    run_shapeit5_phasing,
    validate_output_path,
)
from genoformer.logger import StructuredLogger


def test_imputation_metric_helpers() -> None:
    y_true = np.array([0, 1, 2, 1, 0, 2], dtype=np.int64)
    y_perfect = np.array([0.0, 1.0, 2.0, 1.0, 0.0, 2.0])
    assert compute_r2(y_true, y_perfect) == pytest.approx(1.0)
    assert compute_genotype_concordance(y_true, y_perfect) == pytest.approx(1.0)

    constant = np.ones_like(y_true, dtype=np.float64)
    assert compute_r2(y_true, constant) == 0.0
    assert compute_r2(np.array([1]), np.array([1.0])) == 0.0
    assert compute_genotype_concordance(np.array([], dtype=np.int64), np.array([])) == 0.0


def test_switch_and_flip_error_math() -> None:
    true_h0 = np.array([0, 1, 0, 1, 0, 1], dtype=np.int8)
    true_h1 = np.array([1, 0, 1, 0, 1, 0], dtype=np.int8)

    # Identical or globally swapped haplotypes have zero switch and flip errors.
    assert compute_switch_and_flip_errors(true_h0, true_h1, true_h0, true_h1) == (0.0, 0.0)
    assert compute_switch_and_flip_errors(true_h0, true_h1, true_h1, true_h0) == (0.0, 0.0)

    # Single isolated flip at index 2 produces 2 adjacent switches and 1 isolated flip.
    pred_h0 = true_h0.copy()
    pred_h1 = true_h1.copy()
    pred_h0[2], pred_h1[2] = true_h1[2], true_h0[2]
    ser, fer = compute_switch_and_flip_errors(true_h0, true_h1, pred_h0, pred_h1)
    assert ser == pytest.approx(2.0 / 5.0)
    assert fer == pytest.approx(1.0 / 4.0)


def test_deterministic_arms_a_and_b_end_to_end(tmp_path: Path) -> None:
    stderr_buf = io.StringIO()
    logger = StructuredLogger("genoformer.bench.test", log_format="json", stream=stderr_buf)
    runner = BenchmarkRunner(logger=logger)
    register_imputation_phasing_arms(runner, logger=logger)

    assert runner.registered_arms() == ("imputation", "phasing")

    out_dir = tmp_path / "reports"
    latex_dir = tmp_path / "paper_generated"
    ctx = BenchmarkContext(
        seed=42,
        n_samples=16,
        n_loci=128,
        output_dir=out_dir,
        latex_dir=latex_dir,
        use_external_baselines=True,
    )

    report_1 = runner.run_suite("all", ctx)
    report_2 = runner.run_suite("all", ctx)

    assert report_1.passed is True
    assert len(report_1.arms) == 2

    arm_a, arm_b = report_1.arms
    assert arm_a.arm == "imputation"
    assert arm_a.arm_id == "Arm A"
    assert arm_a.metrics["r2_common"] >= 0.96
    assert arm_a.metrics["r2_low_freq"] >= 0.85
    assert arm_a.metrics == report_2.arms[0].metrics
    assert arm_a.metrics["r2_common"] > arm_a.baselines["maf_mean"]["r2_common"]

    assert arm_b.arm == "phasing"
    assert arm_b.arm_id == "Arm B"
    assert arm_b.metrics["switch_error_rate"] <= 0.01
    assert arm_b.metrics == report_2.arms[1].metrics
    assert arm_b.metrics["switch_error_rate"] < arm_b.baselines["random_phase"]["switch_error_rate"]

    # Verify JSON and LaTeX outputs were generated cleanly.
    arm_a_json = out_dir / "arm_a_imputation.json"
    arm_b_json = out_dir / "arm_b_phasing.json"
    arm_a_tex = latex_dir / "arm_a_imputation.tex"
    arm_b_tex = latex_dir / "arm_b_phasing.tex"
    assert arm_a_json.is_file()
    assert arm_b_json.is_file()
    assert arm_a_tex.is_file()
    assert arm_b_tex.is_file()

    parsed_arm_a = BenchmarkArmResult.model_validate_json(arm_a_json.read_text(encoding="utf-8"))
    assert parsed_arm_a.metrics == arm_a.metrics

    tex_content = arm_a_tex.read_text(encoding="utf-8")
    assert r"\begin{tabular}" in tex_content
    assert r"\label{tab:arm_a_imputation}" in tex_content
    assert r"$R^2_{\text{common}}$ ($\uparrow$)" in tex_content
    assert r"\textbf{" in tex_content

    # Verify structured JSON diagnostics were emitted to logger stream.
    log_lines = [line for line in stderr_buf.getvalue().splitlines() if line.strip()]
    assert len(log_lines) >= 4
    first_record = json.loads(log_lines[0])
    assert first_record["component"] == "genoformer.bench.test"
    assert "timestamp" in first_record
    assert first_record["level"] == "INFO"


def test_json_suite_export_and_path_traversal_guards(tmp_path: Path) -> None:
    runner = BenchmarkRunner()
    register_imputation_phasing_arms(runner)
    report = runner.run_suite("imputation", BenchmarkContext(seed=7, n_samples=8, n_loci=64))

    suite_path = tmp_path / "suite.json"
    written = export_json_report(report, suite_path, allowed_root=tmp_path)
    assert written == suite_path.resolve()
    loaded = BenchmarkSuiteReport.model_validate_json(written.read_text(encoding="utf-8"))
    assert loaded.passed == report.passed
    assert len(loaded.arms) == 1

    # Path traversal and invalid path checks.
    with pytest.raises(ValueError, match="Path traversal"):
        validate_output_path(Path("../escape.tex"))

    with pytest.raises(ValueError, match="null bytes"):
        validate_output_path(tmp_path / "bad\x00name.json")

    with pytest.raises(ValueError, match="escapes allowed root"):
        export_latex_table(
            [{"Model": "Genoformer", "R2": 0.98}],
            caption="Test 100% & _escaped_",
            label="tab:test",
            path=tmp_path.parent / "outside.tex",
            allowed_root=tmp_path,
        )

    with pytest.raises(ValueError, match="Invalid LaTeX label"):
        export_latex_table(
            [{"Model": "Genoformer", "R2": 0.98}],
            caption="Caption",
            label="bad label with spaces!",
            path=tmp_path / "ok.tex",
        )


def test_external_wrappers_fallback_and_subprocess_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("genoformer.bench.imputation_phasing.shutil.which", lambda _name: None)
    assert (
        run_beagle_imputation(
            tmp_path / "ref.vcf",
            tmp_path / "target.vcf",
            tmp_path / "out",
        )
        is False
    )
    assert run_shapeit5_phasing(tmp_path / "in.bcf", tmp_path / "out.bcf") is False

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> object:
        calls.append(cmd)
        return object()

    monkeypatch.setattr(
        "genoformer.bench.imputation_phasing.shutil.which",
        lambda name: f"/usr/bin/{name}",
    )
    monkeypatch.setattr("genoformer.bench.imputation_phasing.subprocess.run", _fake_run)

    assert (
        run_beagle_imputation(
            tmp_path / "ref.vcf",
            tmp_path / "target.vcf",
            tmp_path / "out",
        )
        is True
    )
    assert run_shapeit5_phasing(tmp_path / "in.bcf", tmp_path / "out.bcf") is True
    assert len(calls) == 2
    assert calls[0][0] == "/usr/bin/beagle"
    assert calls[1][0] == "/usr/bin/SHAPEIT5_phase_common"
