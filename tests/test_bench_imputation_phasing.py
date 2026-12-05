"""End-to-end tests for real safetensors checkpoint + Zarr v3 cohort evaluation in Arm A."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from genoformer.bench import (
    BenchmarkContext,
    BenchmarkRunner,
    load_eval_cohort_batch,
    load_eval_pretrain_model,
    register_imputation_phasing_arms,
)
from genoformer.model.checkpoints import save_checkpoint
from genoformer.model.config import GenoformerModelConfig
from genoformer.train import Phase1PretrainModel


def _write_synthetic_zarr_cohort(cohort_dir: Path, *, n_samples: int = 4, n_loci: int = 32) -> Path:
    """Write a minimal valid Zarr v3 cohort shard for checkpoint evaluation tests."""
    cohort_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = cohort_dir / "shard_0000.zarr"
    root = zarr.open_group(shard_dir, mode="w", zarr_format=3)
    root.attrs["genoformer_zarr_schema"] = "1.0"
    root.attrs["shard_id"] = "shard_0000"

    n_pops = 5
    rng = np.random.default_rng(123)
    haps = rng.integers(0, 2, size=(n_samples, n_loci, 2), dtype=np.uint8)
    lais = rng.integers(0, n_pops, size=(n_samples, n_loci, 2), dtype=np.uint8)
    ga = np.full((n_samples, n_pops), 1.0 / n_pops, dtype=np.float32)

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


def test_checkpoint_and_zarr_cohort_imputation_arm_end_to_end(tmp_path: Path) -> None:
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

    loaded_model = load_eval_pretrain_model(ckpt_dir, torch.device("cpu"))
    assert isinstance(loaded_model, Phase1PretrainModel)
    batch = load_eval_cohort_batch(cohort_dir, max_samples=4, max_loci=32, seed=42)
    assert batch.target_dosage.shape == (4, 32)

    runner = BenchmarkRunner()
    register_imputation_phasing_arms(runner)
    out_dir = tmp_path / "out"
    ctx = BenchmarkContext(
        checkpoint_path=ckpt_dir,
        cohort_dir=cohort_dir,
        seed=42,
        n_samples=4,
        n_loci=32,
        output_dir=out_dir,
    )
    result = runner.run_arm("imputation", ctx)

    assert result.arm == "imputation"
    assert result.arm_id == "Arm A"
    assert result.n_samples == 4
    assert result.n_loci == 32
    assert set(result.metrics.keys()) == {"r2_common", "r2_low_freq", "r2_overall", "concordance"}
    assert 0.0 <= result.metrics["r2_overall"] <= 1.0
    assert 0.0 <= result.metrics["concordance"] <= 1.0
    assert "maf_mean" in result.baselines
    assert (out_dir / "arm_a_imputation.json").is_file()


def test_checkpoint_and_zarr_cohort_phasing_arm_end_to_end(tmp_path: Path) -> None:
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

    cohort_dir = _write_synthetic_zarr_cohort(
        tmp_path / "val_cohort_phasing", n_samples=6, n_loci=32
    )

    runner = BenchmarkRunner()
    register_imputation_phasing_arms(runner)
    out_dir = tmp_path / "out_phasing"
    latex_dir = tmp_path / "latex_phasing"
    ctx = BenchmarkContext(
        checkpoint_path=ckpt_dir,
        cohort_dir=cohort_dir,
        seed=42,
        n_samples=6,
        n_loci=32,
        output_dir=out_dir,
        latex_dir=latex_dir,
    )
    result_1 = runner.run_arm("phasing", ctx)
    result_2 = runner.run_arm("phasing", ctx)

    assert result_1.arm == "phasing"
    assert result_1.arm_id == "Arm B"
    assert result_1.n_samples == 6
    assert result_1.n_loci == 32
    assert set(result_1.metrics.keys()) == {"switch_error_rate", "flip_error_rate"}
    assert 0.0 <= result_1.metrics["switch_error_rate"] <= 1.0
    assert 0.0 <= result_1.metrics["flip_error_rate"] <= 1.0
    assert result_1.metrics == result_2.metrics
    assert "random_phase" in result_1.baselines
    assert any(note.startswith("probe_split=train:") for note in result_1.notes)
    assert (out_dir / "arm_b_phasing.json").is_file()
    assert (latex_dir / "arm_b_phasing.tex").is_file()


@pytest.mark.skipif(
    not Path("runs/phase1_rtx5070/checkpoints/step_00000200").exists()
    or not Path("data/phase1_rtx5070/val").exists(),
    reason="Local phase1_rtx5070 checkpoint or val shard not present",
)
def test_real_phase1_checkpoint_on_val_shard_if_present() -> None:
    ckpt_dir = Path("runs/phase1_rtx5070/checkpoints/step_00000200")
    val_dir = Path("data/phase1_rtx5070/val")

    runner = BenchmarkRunner()
    register_imputation_phasing_arms(runner)
    ctx = BenchmarkContext(
        checkpoint_path=ckpt_dir,
        cohort_dir=val_dir,
        seed=42,
        n_samples=8,
        n_loci=256,
    )
    result = runner.run_arm("imputation", ctx)

    assert result.arm == "imputation"
    assert result.n_samples == 8
    assert result.n_loci == 256
    assert 0.0 <= result.metrics["r2_overall"] <= 1.0
    assert 0.0 <= result.metrics["concordance"] <= 1.0
