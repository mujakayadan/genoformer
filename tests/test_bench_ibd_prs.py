"""Unit and integration tests for Challenge Arms E and F benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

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
    compute_cross_chip_retrieval,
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
    assert "KING-surrogate" in tex_e
    assert "hap-ibd-surrogate" in tex_e

    assert r"\begin{tabular}" in tex_f
    assert "LDpred2-surrogate" in tex_f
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
    assert set(suite.arms[0].baselines) == {"KING-surrogate", "hap-ibd-surrogate"}
    assert set(suite.arms[1].baselines) == {"LDpred2-surrogate", "linear"}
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

    eye = np.eye(6, dtype=np.float32)
    top1_perfect, top5_perfect = compute_cross_chip_retrieval(eye, eye, top_k=5)
    assert top1_perfect == pytest.approx(1.0)
    assert top5_perfect == pytest.approx(1.0)

    collapsed = np.ones((6, 4), dtype=np.float32)
    top1_collapsed, top5_collapsed = compute_cross_chip_retrieval(collapsed, collapsed, top_k=5)
    assert top1_collapsed == pytest.approx(0.0)
    assert top5_collapsed == pytest.approx(0.0)

    swapped = eye[[1, 0, 2, 3, 4, 5]]
    top1_swapped, top5_swapped = compute_cross_chip_retrieval(eye, swapped, top_k=5)
    assert top1_swapped == pytest.approx(4.0 / 6.0)
    assert top5_swapped == pytest.approx(4.0 / 6.0)

    with pytest.raises(ValueError, match="top_k must be >= 1"):
        compute_cross_chip_retrieval(eye, eye, top_k=0)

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


def _write_synthetic_zarr_cohort(
    cohort_dir: Path,
    *,
    n_samples: int = 4,
    n_loci: int = 32,
    global_ancestry: NDArray[np.float32] | None = None,
) -> Path:
    """Write a minimal valid Zarr v3 cohort shard for Arm E checkpoint evaluation."""
    import zarr

    cohort_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = cohort_dir / "shard_0000.zarr"
    root = zarr.open_group(shard_dir, mode="w", zarr_format=3)
    root.attrs["genoformer_zarr_schema"] = "1.0"
    root.attrs["shard_id"] = "shard_0000"

    n_pops = 5
    rng = np.random.default_rng(123)
    haps = rng.integers(0, 2, size=(n_samples, n_loci, 2), dtype=np.uint8)
    lais = rng.integers(0, n_pops, size=(n_samples, n_loci, 2), dtype=np.uint8)
    ga = (
        global_ancestry
        if global_ancestry is not None
        else np.full((n_samples, n_pops), 1.0 / n_pops, dtype=np.float32)
    )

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
    return cohort_dir


def test_checkpoint_and_zarr_cohort_arm_e_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Real safetensors checkpoint + Zarr v3 cohort runs view_a vs view_b Arm E inference."""
    import json

    from genoformer.cli import main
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

    cohort_dir = _write_synthetic_zarr_cohort(tmp_path / "val_cohort", n_samples=4, n_loci=32)
    out_dir = tmp_path / "out"
    latex_dir = tmp_path / "latex_e"

    runner = BenchmarkRunner()
    register_ibd_prs_arms(runner)
    ctx = BenchmarkContext(
        checkpoint_path=ckpt_dir,
        cohort_dir=cohort_dir,
        seed=42,
        n_samples=4,
        n_loci=32,
        output_dir=out_dir,
        latex_dir=latex_dir,
    )
    result = runner.run_arm("cross-chip-ibd", ctx)

    assert result.arm == "cross-chip-ibd"
    assert result.arm_id == "Arm E"
    assert result.n_samples == 4
    assert result.n_loci == 32
    assert -1.0 <= result.metrics["mean_cosine_similarity"] <= 1.0
    assert -1.0 <= result.metrics["min_cosine_similarity"] <= 1.0
    assert -1.0 <= result.metrics["p05_cosine_similarity"] <= 1.0
    assert result.metrics["min_cosine_similarity"] <= result.metrics["p05_cosine_similarity"]
    assert result.metrics["p05_cosine_similarity"] <= result.metrics["mean_cosine_similarity"]
    assert 0.0 <= result.metrics["cross_chip_top1_retrieval"] <= 1.0
    assert 0.0 <= result.metrics["cross_chip_top5_retrieval"] <= 1.0
    assert (
        result.metrics["cross_chip_top1_retrieval"] <= result.metrics["cross_chip_top5_retrieval"]
    )
    assert "genoformer_kinship_f1" not in result.metrics
    assert "genoformer_distant_f1" not in result.metrics
    assert "p95_ann_query_ms" not in result.metrics
    assert result.baselines == {}
    assert result.stratified_metrics == {}
    assert "mode=checkpoint_cross_chip_retrieval" in result.notes
    assert "synthetic_pedigree_ibd=omitted_in_checkpoint_mode" in result.notes
    assert (out_dir / "arm_e_cross_chip_ibd.json").is_file()
    tex_e = (latex_dir / "arm_e_cross_chip_ibd.tex").read_text(encoding="utf-8")
    assert "Top-1 Retrieval" in tex_e
    assert "Top-5 Retrieval" in tex_e
    assert "KING" not in tex_e
    assert "Macro F1" not in tex_e

    capsys.readouterr()
    cli_out = tmp_path / "cli_out"
    exit_code = main(
        [
            "bench",
            "--checkpoint",
            str(ckpt_dir),
            "--cohort-dir",
            str(cohort_dir),
            "--arm",
            "cross-chip-ibd",
            "--output-dir",
            str(cli_out),
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["command"] == "bench"
    assert payload["status"] == "ok"
    assert payload["config"]["cohort_dir"] == str(cohort_dir)
    assert payload["result"]["arms"][0]["arm"] == "cross-chip-ibd"
    assert payload["result"]["arms"][0]["n_samples"] == 4


def test_checkpoint_and_zarr_cohort_arm_f_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Real safetensors checkpoint + Zarr v3 cohort runs Arm F epistatic PRS probe."""
    import json

    from genoformer.cli import main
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

    n_samples = 24
    n_loci = 32
    ga = np.zeros((n_samples, 5), dtype=np.float32)
    for idx in range(n_samples):
        ga[idx, idx % 3] = 1.0
    cohort_dir = _write_synthetic_zarr_cohort(
        tmp_path / "val_cohort_prs",
        n_samples=n_samples,
        n_loci=n_loci,
        global_ancestry=ga,
    )

    out_dir = tmp_path / "out_prs"
    latex_dir = tmp_path / "latex_prs"
    runner = BenchmarkRunner()
    register_ibd_prs_arms(runner)
    ctx = BenchmarkContext(
        checkpoint_path=ckpt_dir,
        cohort_dir=cohort_dir,
        seed=42,
        n_samples=n_samples,
        n_loci=n_loci,
        output_dir=out_dir,
        latex_dir=latex_dir,
    )
    result_a = runner.run_arm("prs", ctx)
    result_b = runner.run_arm("prs", ctx)

    assert result_a.arm == "prs"
    assert result_a.arm_id == "Arm F"
    assert result_a.n_samples == 7
    assert result_a.n_loci == n_loci
    assert result_a.metrics == result_b.metrics
    assert 0.0 <= result_a.metrics["overall_genoformer_auroc"] <= 1.0
    assert 0.0 <= result_a.metrics["overall_genoformer_r2"] <= 1.0
    assert "non_eur_auroc_delta_vs_ldpred2" in result_a.metrics
    assert "non_eur_r2_delta_vs_ldpred2" in result_a.metrics
    assert "LDpred2-surrogate" in result_a.baselines
    assert "LDpred2" not in result_a.baselines
    assert "linear" in result_a.baselines
    assert any(note.startswith("probe_split=train:") for note in result_a.notes)
    assert "trait_source=synthetic_epistatic_from_dosage" in result_a.notes
    assert (out_dir / "arm_f_prs.json").is_file()
    assert (latex_dir / "arm_f_prs.tex").is_file()
    assert "LDpred2-surrogate" in (latex_dir / "arm_f_prs.tex").read_text(encoding="utf-8")

    capsys.readouterr()
    cli_out = tmp_path / "cli_out_prs"
    exit_code = main(
        [
            "bench",
            "--checkpoint",
            str(ckpt_dir),
            "--cohort-dir",
            str(cohort_dir),
            "--arm",
            "prs",
            "--output-dir",
            str(cli_out),
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["command"] == "bench"
    assert payload["status"] == "ok"
    assert payload["config"]["cohort_dir"] == str(cohort_dir)
    assert payload["result"]["arms"][0]["arm"] == "prs"
    assert payload["result"]["arms"][0]["n_samples"] == 7


def test_fit_predict_ridge_probe_dual_high_dim() -> None:
    """Dual ridge path matches primal ridge when n_features > n_train and stays finite."""
    from genoformer.bench.ibd_prs import _fit_predict_ridge_probe

    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(16, 128))
    w_true = np.zeros(128, dtype=np.float64)
    w_true[:4] = [1.5, -1.0, 0.8, -0.5]
    y_train = x_train @ w_true + 0.1 * rng.normal(size=16)
    x_eval = rng.normal(size=(12, 128))

    preds = _fit_predict_ridge_probe(x_train, y_train, x_eval, ridge_lambda=10.0)
    assert preds.shape == (12,)
    assert np.all(np.isfinite(preds))
    assert float(np.corrcoef(x_eval @ w_true, preds)[0, 1]) > 0.25
