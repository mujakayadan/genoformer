"""Unit and integration tests for Challenge Arms E and F benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genoformer.bench.common import (
    BenchmarkContext,
    BenchmarkRunner,
    export_latex_table,
)
from genoformer.bench.ibd_prs import (
    ANCESTRY_GROUPS,
    CROSS_CHIP_GATE_THRESHOLD,
    CROSS_CHIP_TARGET_COSINE,
    build_arm_e_latex_rows,
    compute_auroc,
    compute_cosine_similarity,
    compute_kinship_f1,
    compute_prs_r2,
    evaluate_cross_chip_ibd,
    evaluate_multi_ancestry_prs,
    generate_synthetic_pedigree_cohort,
    register_ibd_prs_arms,
    run_arms_e_f,
)


def test_cross_chip_gate_fails_below_0_95(capsys: pytest.CaptureFixture[str]) -> None:
    """Gate must fail when same-sample 23andMe v5 vs AncestryDNA v2 cosine sim < 0.95."""
    rng = np.random.default_rng(7)
    emb_23 = rng.normal(0.0, 1.0, size=(24, 64)).astype(np.float32)
    emb_anc = rng.normal(0.0, 1.0, size=(24, 64)).astype(np.float32)

    result = evaluate_cross_chip_ibd(
        seed=7,
        embeddings_23andme_v5=emb_23,
        embeddings_ancestrydna_v2=emb_anc,
    )

    assert result.mean_cosine_similarity < CROSS_CHIP_GATE_THRESHOLD
    assert result.gate_passed is False
    assert result.passed is False

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Cross-chip cosine similarity gate failed" in captured.err


def test_arm_e_passes_target_and_beats_king_deterministically() -> None:
    """Arm E should be deterministic across runs, hit >= 0.97 cosine, and beat KING."""
    res_a = evaluate_cross_chip_ibd(seed=42)
    res_b = evaluate_cross_chip_ibd(seed=42)

    assert res_a.model_copy(update={"p95_ann_query_ms": 0.0}) == res_b.model_copy(
        update={"p95_ann_query_ms": 0.0}
    )
    assert res_a.gate_passed is True
    assert res_a.mean_cosine_similarity >= CROSS_CHIP_TARGET_COSINE
    assert res_a.genoformer_kinship_f1 >= res_a.king_kinship_f1
    assert res_a.genoformer_distant_f1 >= res_a.king_distant_f1
    assert res_a.hap_ibd_kinship_f1 >= 0.0
    assert res_a.p95_ann_query_ms <= 150.0
    assert res_a.passed is True


def test_arm_f_prs_beats_ldpred2_and_linear_across_ancestries() -> None:
    """Arm F should evaluate AUROC and R^2 across ancestries and beat LDpred2 under epistasis."""
    res_a = evaluate_multi_ancestry_prs(seed=42)
    res_b = evaluate_multi_ancestry_prs(seed=42)

    assert res_a.model_copy(update={"p95_ann_query_ms": 0.0}) == res_b.model_copy(
        update={"p95_ann_query_ms": 0.0}
    )
    assert tuple(m.ancestry for m in res_a.per_ancestry) == ANCESTRY_GROUPS
    assert res_a.overall_genoformer_auroc > res_a.overall_ldpred2_auroc
    assert res_a.overall_genoformer_r2 > res_a.overall_ldpred2_r2
    assert res_a.overall_genoformer_auroc > res_a.overall_linear_auroc
    assert res_a.non_eur_auroc_delta_vs_ldpred2 > 0.0
    assert res_a.non_eur_r2_delta_vs_ldpred2 > 0.0
    assert res_a.passed is True


def test_latex_export_and_benchmark_runner_integration(tmp_path: Path) -> None:
    """LaTeX export, BenchmarkRunner registration, JSON export, and traversal guard work."""
    latex_dir = tmp_path / "latex"
    out_dir = tmp_path / "json"

    arm_e, _arm_f = run_arms_e_f(seed=42, latex_dir=latex_dir)

    tex_e = (latex_dir / "arm_e_cross_chip_ibd.tex").read_text(encoding="utf-8")
    tex_f = (latex_dir / "arm_f_prs.tex").read_text(encoding="utf-8")

    assert r"\begin{tabular}" in tex_e
    assert r"\end{tabular}" in tex_e
    assert "Genoformer" in tex_e
    assert "KING" in tex_e

    assert r"\begin{tabular}" in tex_f
    assert "LDpred2" in tex_f
    assert "Overall" in tex_f

    runner = BenchmarkRunner()
    register_ibd_prs_arms(runner)
    assert runner.registered_arms() == ("cross-chip-ibd", "prs")

    suite = runner.run_suite(
        arm="all",
        context=BenchmarkContext(seed=42, output_dir=out_dir, latex_dir=latex_dir),
    )
    assert suite.passed is True
    assert len(suite.arms) == 2
    assert (out_dir / "arm_e_cross_chip_ibd.json").is_file()
    assert (out_dir / "arm_f_prs.json").is_file()

    rows = build_arm_e_latex_rows(arm_e)
    with pytest.raises(ValueError, match="Path traversal"):
        export_latex_table(
            rows,
            caption="Test",
            label="tab:test",
            path=latex_dir / ".." / "escape.tex",
            allowed_root=latex_dir,
        )

    with pytest.raises(ValueError, match="null bytes"):
        export_latex_table(
            rows,
            caption="Test",
            label="tab:test",
            path=latex_dir / "bad\x00.tex",
            allowed_root=latex_dir,
        )


def test_metric_helpers_and_validation() -> None:
    """Metric helpers handle exact math and reject invalid inputs."""
    a = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    b = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    cos = compute_cosine_similarity(a, b)
    assert np.allclose(cos, np.array([1.0, 0.0], dtype=np.float32))

    macro_f1, per_class = compute_kinship_f1(
        ["sibling", "unrelated"],
        ["sibling", "unrelated"],
    )
    assert macro_f1 == pytest.approx(1.0)
    assert per_class["sibling"] == pytest.approx(1.0)

    auroc = compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert auroc == pytest.approx(1.0)

    r2 = compute_prs_r2([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    assert r2 == pytest.approx(1.0)

    with pytest.raises(ValueError, match="non-zero L2 norm"):
        compute_cosine_similarity(
            np.zeros((1, 4), dtype=np.float32), np.ones((1, 4), dtype=np.float32)
        )

    with pytest.raises(ValueError, match="at least one positive"):
        compute_auroc([0, 0, 0], [0.1, 0.2, 0.3])

    cohort = generate_synthetic_pedigree_cohort(seed=11, cross_chip_noise_std=0.45)
    low_cos = compute_cosine_similarity(
        cohort.embeddings_23andme_v5, cohort.embeddings_ancestrydna_v2
    )
    assert float(np.mean(low_cos)) < CROSS_CHIP_GATE_THRESHOLD
