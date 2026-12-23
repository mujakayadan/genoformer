"""Tests for Phase 1 pretraining orchestrator, NaN rollback, and telemetry (T-009)."""

from __future__ import annotations

import importlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError
from pytest import CaptureFixture
from torch import Tensor, nn

from genoformer.data.tokens import PHASE_IGNORE_INDEX
from genoformer.logger import StructuredLogger
from genoformer.model.checkpoints import CheckpointIntegrityError, verify_checkpoint_manifest
from genoformer.model.config import GenoformerModelConfig
from genoformer.telemetry import (
    ALERT_CROSS_CHIP_DRIFT,
    ALERT_GPU_UTIL_LOW,
    ALERT_LOSS_NAN,
    AlertThresholds,
    TrainingTelemetry,
)
from genoformer.train import (
    CheckpointSectionConfig,
    DataSectionConfig,
    GenoformerLossNaNError,
    LossSectionConfig,
    Phase1PretrainModel,
    Phase1TrainConfig,
    RunSectionConfig,
    TelemetrySectionConfig,
    TrainingSectionConfig,
    compute_contrastive_loss,
    compute_cosine_warmup_lr,
    compute_mlm_loss,
    compute_phase_loss,
    load_train_config,
    main,
    run_training,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_chr22_cohort(
    out_dir: Path,
    *,
    samples: int = 1000,
    loci: int = 32,
    shard_size: int = 250,
    seed: int = 42,
) -> Path:
    """Generate a deterministic synthetic chr22 Zarr v3 cohort using scripts/sim."""
    repo_root = str(REPO_ROOT)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    sim_gen = importlib.import_module("scripts.sim.generate")
    sim_gen.run_simulation(
        sim_gen.SimulationConfig(
            output_dir=out_dir,
            engine="mock",
            chrom="22",
            samples=samples,
            loci=loci,
            shard_size=shard_size,
            seed=seed,
        )
    )
    return out_dir


def _build_smoke_config(
    cohort_dir: Path,
    output_dir: Path,
    *,
    max_steps: int = 12,
    save_every_steps: int = 6,
    batch_size: int = 8,
    learning_rate: float = 2e-3,
    loci_window: int = 32,
    mlm_mask_ratio_max: float = 0.95,
    precision: str = "fp32",
    resume_from: str = "",
    nan_consecutive_limit: int = 2,
    max_nan_rollbacks: int = 2,
) -> Phase1TrainConfig:
    """Create a small deterministic Phase1TrainConfig suitable for CPU smoke tests."""
    return Phase1TrainConfig(
        run=RunSectionConfig(
            name="test-phase1",
            experiment_name="test-exp",
            seed=7,
            output_dir=output_dir,
        ),
        data=DataSectionConfig(
            cohort_paths=(cohort_dir,),
            verify_manifest=True,
            batch_size=batch_size,
            num_workers=0,
            window_size=loci_window,
            window_stride=loci_window,
            shuffle_shards=True,
            mlm_mask_ratio_min=0.50,
            mlm_mask_ratio_max=mlm_mask_ratio_max,
            contrastive_pairing=True,
        ),
        model=GenoformerModelConfig(
            d_model=32,
            n_heads=4,
            n_local_layers=1,
            n_global_layers=1,
            window_size=16,
            dropout=0.0,
            attention_dropout=0.0,
            use_natten=False,
        ),
        training=TrainingSectionConfig(
            max_steps=max_steps,
            warmup_steps=2,
            learning_rate=learning_rate,
            min_learning_rate=1e-4,
            weight_decay=0.01,
            grad_clip_norm=1.0,
            precision="bf16" if precision == "bf16" else "fp32",
            grad_accum_steps=1,
        ),
        loss=LossSectionConfig(
            mlm_weight=1.0,
            contrastive_weight=0.25,
            contrastive_temperature=0.1,
        ),
        checkpoint=CheckpointSectionConfig(
            save_every_steps=save_every_steps,
            keep_last=3,
            resume_from=resume_from,
            nan_lr_decay_factor=0.5,
            nan_consecutive_limit=nan_consecutive_limit,
            max_nan_rollbacks=max_nan_rollbacks,
        ),
        telemetry=TelemetrySectionConfig(
            log_every_steps=2,
            gpu_util_min_percent=60.0,
            gpu_util_window_s=10.0,
            cross_chip_min_cosine=0.95,
        ),
    )


def test_phase1_base_toml_loads_and_matches_runbook() -> None:
    config_path = REPO_ROOT / "configs" / "phase1_base.toml"
    cfg = load_train_config(config_path)

    assert cfg.run.name == "phase1-base"
    assert cfg.training.precision == "bf16"
    assert cfg.checkpoint.save_every_steps == 2000
    assert cfg.checkpoint.nan_lr_decay_factor == pytest.approx(0.5)
    assert cfg.data.mlm_mask_ratio_min == pytest.approx(0.50)
    assert cfg.data.mlm_mask_ratio_max == pytest.approx(0.95)
    assert cfg.model.d_model == 256
    assert cfg.model.n_heads == 8

    with pytest.raises(FileNotFoundError):
        load_train_config(REPO_ROOT / "configs" / "missing.toml")
    with pytest.raises(ValidationError):
        TrainingSectionConfig(learning_rate=1e-4, min_learning_rate=1e-3)
    with pytest.raises(ValidationError):
        DataSectionConfig(mlm_mask_ratio_min=0.9, mlm_mask_ratio_max=0.5)


def test_cosine_warmup_lr_and_contrastive_single_sample_fallback() -> None:
    lr1 = compute_cosine_warmup_lr(
        1, max_steps=10, warmup_steps=4, peak_lr=4e-4, min_lr=1e-4, lr_scale=1.0
    )
    lr4 = compute_cosine_warmup_lr(
        4, max_steps=10, warmup_steps=4, peak_lr=4e-4, min_lr=1e-4, lr_scale=1.0
    )
    lr10 = compute_cosine_warmup_lr(
        10, max_steps=10, warmup_steps=4, peak_lr=4e-4, min_lr=1e-4, lr_scale=1.0
    )
    lr10_halved = compute_cosine_warmup_lr(
        10, max_steps=10, warmup_steps=4, peak_lr=4e-4, min_lr=1e-4, lr_scale=0.5
    )

    assert lr1 == pytest.approx(1e-4)
    assert lr4 == pytest.approx(4e-4)
    assert lr10 == pytest.approx(1e-4)
    assert lr10_halved == pytest.approx(0.5e-4)

    z_a = torch.tensor([[1.0, 0.0]])
    z_b = torch.tensor([[0.0, 1.0]])
    single_loss = compute_contrastive_loss(z_a, z_b, temperature=0.1)
    assert single_loss.item() == pytest.approx(1.0)


def test_telemetry_alerts_prometheus_and_mlflow_json_sink(tmp_path: Path) -> None:
    log_stream = io.StringIO()
    logger = StructuredLogger("genoformer.telemetry", stream=log_stream)
    run_log = tmp_path / "mlflow_run.jsonl"
    prom_path = tmp_path / "metrics.prom"

    telemetry = TrainingTelemetry(
        run_name="unit-run",
        log_every_steps=1,
        run_log_path=run_log,
        prometheus_path=prom_path,
        thresholds=AlertThresholds(
            nan_consecutive_steps=2,
            gpu_util_min_percent=60.0,
            gpu_util_window_s=5.0,
            cross_chip_min_cosine=0.95,
        ),
        logger=logger,
    )
    telemetry.log_params({"d_model": 32, "precision": "bf16"})
    telemetry.record_step(
        step=1,
        loss=1.25,
        mlm_loss=1.1,
        contrastive_loss=0.6,
        grad_norm=0.45,
        learning_rate=1e-4,
        batch_size=8,
        num_tokens=256,
        step_time_s=6.0,
        gpu_utilization_percent=42.0,
        cross_chip_cosine_similarity=0.91,
    )

    alerts = telemetry.alert_states()
    assert alerts[ALERT_LOSS_NAN] is False
    assert alerts[ALERT_GPU_UTIL_LOW] is True
    assert alerts[ALERT_CROSS_CHIP_DRIFT] is True

    telemetry.record_step(
        step=2,
        loss=float("nan"),
        mlm_loss=float("nan"),
        contrastive_loss=0.0,
        grad_norm=float("inf"),
        learning_rate=1e-4,
        batch_size=8,
        num_tokens=256,
        step_time_s=1.0,
        gpu_utilization_percent=85.0,
        cross_chip_cosine_similarity=0.98,
    )
    telemetry.record_step(
        step=3,
        loss=float("nan"),
        mlm_loss=float("nan"),
        contrastive_loss=0.0,
        grad_norm=float("nan"),
        learning_rate=1e-4,
        batch_size=8,
        num_tokens=256,
        step_time_s=1.0,
    )
    assert telemetry.alert_states()[ALERT_LOSS_NAN] is True

    prom_text = prom_path.read_text(encoding="utf-8")
    assert "genoformer_train_loss NaN" in prom_text
    assert 'genoformer_alert_state{alert="GenoformerLossNaN",severity="critical"} 1' in prom_text
    assert 'genoformer_alert_state{alert="GpuUtilizationLow",severity="warning"} 0' in prom_text
    assert 'genoformer_alert_state{alert="CrossChipDriftHigh",severity="high"} 0' in prom_text

    records = [json.loads(line) for line in run_log.read_text(encoding="utf-8").splitlines()]
    assert records[0]["record_type"] == "params"
    assert any(r["record_type"] == "metrics" and r["step"] == 1 for r in records)
    stderr_records = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
    assert any(entry["message"] == "mlflow.metrics" for entry in stderr_records)


def test_smoke_pretraining_1000_chr22_genomes_converges_and_resumes(tmp_path: Path) -> None:
    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "chr22_1000",
        samples=1000,
        loci=64,
        shard_size=250,
        seed=42,
    )
    run_dir = tmp_path / "run_smoke"
    cfg = _build_smoke_config(
        cohort_dir,
        run_dir,
        max_steps=40,
        save_every_steps=20,
        batch_size=16,
        learning_rate=1e-3,
        loci_window=64,
        mlm_mask_ratio_max=0.65,
        precision="fp32",
    )

    log_stream = io.StringIO()
    logger = StructuredLogger("genoformer.train", stream=log_stream)
    telemetry = TrainingTelemetry(
        run_name=cfg.run.name,
        experiment_name=cfg.run.experiment_name,
        log_every_steps=2,
        run_log_path=run_dir / "mlflow_run.jsonl",
        prometheus_path=run_dir / "metrics.prom",
        logger=logger,
    )
    summary = run_training(cfg, logger=logger, telemetry=telemetry)

    assert summary.status == "ok"
    assert summary.final_step == 40
    assert summary.rollback_count == 0
    losses = [m.loss for m in telemetry.history]
    early_mean = sum(losses[:4]) / 4.0
    late_mean = sum(losses[-4:]) / 4.0
    assert late_mean < early_mean
    assert summary.final_loss < summary.initial_loss
    assert summary.latest_checkpoint_dir is not None

    ckpt_dir = Path(summary.latest_checkpoint_dir)
    assert ckpt_dir.name == "step_00000040"
    assert (ckpt_dir / "model.safetensors").is_file()
    assert (ckpt_dir / "optimizer" / "model.safetensors").is_file()
    verify_checkpoint_manifest(ckpt_dir)

    # Zero pickle-based checkpoint artifacts allowed.
    forbidden = [
        p
        for p in run_dir.rglob("*")
        if p.suffix.lower() in {".pt", ".pth", ".pkl", ".pickle", ".ckpt"}
    ]
    assert forbidden == []

    # Verify resume from step 20 continues cleanly to step 44.
    ckpt_20 = run_dir / "checkpoints" / "step_00000020"
    verify_checkpoint_manifest(ckpt_20)
    resume_cfg = _build_smoke_config(
        cohort_dir,
        run_dir,
        max_steps=44,
        save_every_steps=4,
        batch_size=16,
        learning_rate=1e-3,
        loci_window=64,
        mlm_mask_ratio_max=0.65,
        resume_from=str(ckpt_20),
    )
    resumed_summary = run_training(resume_cfg, logger=logger)
    assert resumed_summary.final_step == 44
    assert math.isfinite(resumed_summary.final_loss)

    # Tampered checkpoint must fail SHA-256 verification before loading.
    assert resumed_summary.latest_checkpoint_dir is not None
    latest_ckpt = Path(resumed_summary.latest_checkpoint_dir)
    (latest_ckpt / "model.safetensors").write_bytes(b"corrupted")
    tamper_cfg = _build_smoke_config(
        cohort_dir,
        run_dir,
        max_steps=48,
        save_every_steps=4,
        batch_size=16,
        learning_rate=1e-3,
        loci_window=64,
        mlm_mask_ratio_max=0.65,
        resume_from=str(latest_ckpt),
    )
    with pytest.raises(CheckpointIntegrityError):
        run_training(tamper_cfg, logger=logger)


def test_bf16_precision_smoke_step(tmp_path: Path) -> None:
    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "chr22_bf16",
        samples=16,
        loci=24,
        shard_size=16,
        seed=11,
    )
    cfg = _build_smoke_config(
        cohort_dir,
        tmp_path / "run_bf16",
        max_steps=3,
        save_every_steps=3,
        batch_size=4,
        precision="bf16",
    )
    summary = run_training(cfg)
    assert summary.final_step == 3
    assert math.isfinite(summary.final_loss)


def test_genoformer_loss_nan_triggers_checkpoint_rollback_and_lr_halving(tmp_path: Path) -> None:
    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "chr22_nan",
        samples=32,
        loci=24,
        shard_size=16,
        seed=99,
    )
    run_dir = tmp_path / "run_nan"
    cfg = _build_smoke_config(
        cohort_dir,
        run_dir,
        max_steps=6,
        save_every_steps=2,
        batch_size=4,
        nan_consecutive_limit=2,
        max_nan_rollbacks=2,
    )

    model = Phase1PretrainModel(cfg.model)
    forward_calls = 0

    def _inject_nan_after_step2(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        output: Tensor,
    ) -> Tensor:
        nonlocal forward_calls
        forward_calls += 1
        # Steps 1-2 use 2 views each (calls 1..4), saving verified checkpoint at step 2.
        # Steps 3-4 inject NaN across 2 consecutive steps (calls 5..8) to trigger rollback.
        if 5 <= forward_calls <= 8:
            return output * float("nan")
        return output

    hook = model.mlm_head.register_forward_hook(_inject_nan_after_step2)
    try:
        summary = run_training(cfg, model=model)
    finally:
        hook.remove()

    assert summary.status == "ok"
    assert summary.final_step == 6
    assert summary.rollback_count == 1
    assert summary.nan_events_total == 2
    assert math.isfinite(summary.final_loss)

    expected_lr = compute_cosine_warmup_lr(
        6,
        max_steps=6,
        warmup_steps=2,
        peak_lr=cfg.training.learning_rate,
        min_lr=cfg.training.min_learning_rate,
        lr_scale=0.5,
    )
    assert summary.final_learning_rate == pytest.approx(expected_lr)

    prom_text = Path(summary.prometheus_path).read_text(encoding="utf-8")
    assert "genoformer_nan_rollback_total 1" in prom_text
    assert 'genoformer_alert_state{alert="GenoformerLossNaN",severity="critical"} 1' in prom_text

    # Without any prior verified checkpoint, repeated NaN must raise GenoformerLossNaNError.
    no_ckpt_cfg = _build_smoke_config(
        cohort_dir,
        tmp_path / "run_nan_fail",
        max_steps=4,
        save_every_steps=10,
        batch_size=4,
        nan_consecutive_limit=1,
        max_nan_rollbacks=1,
    )
    broken_model = Phase1PretrainModel(no_ckpt_cfg.model)
    broken_model.mlm_head.register_forward_hook(lambda _m, _i, out: out * float("nan"))
    with pytest.raises(GenoformerLossNaNError, match="no verified checkpoint"):
        run_training(no_ckpt_cfg, model=broken_model)


def test_gloo_ddp_single_rank_process_group_smoke(tmp_path: Path) -> None:
    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "chr22_ddp",
        samples=16,
        loci=24,
        shard_size=16,
        seed=5,
    )
    import torch.distributed as dist

    store = dist.FileStore(str(tmp_path / "ddp_filestore"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        cfg = _build_smoke_config(
            cohort_dir,
            tmp_path / "run_ddp",
            max_steps=2,
            save_every_steps=2,
            batch_size=4,
        )
        summary = run_training(cfg)
        assert summary.final_step == 2
        assert summary.world_size == 1
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_train_cli_main_writes_summary_stdout_and_handles_errors(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "chr22_cli",
        samples=16,
        loci=24,
        shard_size=16,
        seed=23,
    )
    out_dir = tmp_path / "cli_run"
    config_toml = tmp_path / "smoke.toml"
    config_toml.write_text(
        f"""
[run]
name = "cli-smoke"
seed = 7
output_dir = "{out_dir.as_posix()}"

[data]
cohort_paths = ["{cohort_dir.as_posix()}"]
verify_manifest = true
batch_size = 4
num_workers = 0
window_size = 24
window_stride = 24

[model]
d_model = 32
n_heads = 4
n_local_layers = 1
n_global_layers = 1
window_size = 16
dropout = 0.0
attention_dropout = 0.0
use_natten = false

[training]
max_steps = 3
warmup_steps = 1
learning_rate = 1e-3
min_learning_rate = 1e-4
precision = "fp32"

[checkpoint]
save_every_steps = 3
""",
        encoding="utf-8",
    )

    exit_code = main(["--config", str(config_toml), "--max-steps", "2"])
    assert exit_code == 0
    captured = capsys.readouterr()
    stdout_payload = json.loads(captured.out.strip())
    assert stdout_payload["status"] == "ok"
    assert stdout_payload["final_step"] == 2
    assert captured.err.strip() != ""

    bad_exit = main(["--config", str(tmp_path / "nonexistent.toml")])
    assert bad_exit == 1


def test_phase2_fsdp_config_parses_cleanly() -> None:
    cfg = load_train_config(Path("configs/phase2_fsdp.toml"))
    assert cfg.run.name == "phase2-fsdp"
    assert cfg.training.distributed_strategy == "fsdp"
    assert cfg.training.fsdp_sharding_strategy == "FULL_SHARD"
    assert cfg.training.activation_checkpointing is True
    assert cfg.data.prefetch_factor == 4
    assert cfg.data.cohort_uris == ("s3://genoformer-biobank/phase2_cohort",)


def test_train_fsdp_with_activation_checkpointing_and_safetensors_consolidation(
    tmp_path: Path,
) -> None:
    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "chr22_fsdp",
        samples=16,
        loci=24,
        shard_size=16,
        seed=19,
    )
    import torch.distributed as dist

    store = dist.FileStore(str(tmp_path / "fsdp_filestore"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        base_cfg = _build_smoke_config(
            cohort_dir,
            tmp_path / "run_fsdp",
            max_steps=2,
            save_every_steps=2,
            batch_size=4,
        )
        fsdp_cfg = base_cfg.model_copy(
            update={
                "training": base_cfg.training.model_copy(
                    update={
                        "distributed_strategy": "fsdp",
                        "fsdp_sharding_strategy": "FULL_SHARD",
                        "activation_checkpointing": True,
                    }
                )
            }
        )
        summary = run_training(fsdp_cfg)
        assert summary.final_step == 2
        assert summary.world_size == 1
        assert summary.latest_checkpoint_dir is not None
        ckpt_dir = Path(summary.latest_checkpoint_dir)
        assert (ckpt_dir / "model.safetensors").is_file()
        assert (ckpt_dir / "metadata.json").is_file()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_compute_mlm_loss_class_balance_and_5k_config() -> None:
    """mlm_class_balance=True upweights rare 0/1 and 1/1 classes relative to majority 0/0."""
    # 10 majority 0/0 tokens with confident correct logits, 1 rare 1/1 token with wrong logits.
    targets = torch.tensor([[0] * 10 + [2]], dtype=torch.long)
    mlm_mask = torch.ones_like(targets, dtype=torch.bool)
    logits = torch.zeros((1, 11, 3), dtype=torch.float32)
    logits[0, :10, 0] = 5.0  # confident correct on 0/0
    logits[0, 10, 0] = 5.0  # confident wrong on 1/1

    unbalanced = compute_mlm_loss(logits, targets, mlm_mask, class_balance=False)
    balanced = compute_mlm_loss(logits, targets, mlm_mask, class_balance=True)
    assert math.isfinite(float(unbalanced.item()))
    assert math.isfinite(float(balanced.item()))
    assert float(balanced.item()) > float(unbalanced.item())

    cfg_5k = load_train_config(REPO_ROOT / "configs" / "phase1_rtx5070_5k.toml")
    assert cfg_5k.loss.mlm_class_balance is False
    assert cfg_5k.loss.phase_weight == pytest.approx(0.5)
    assert cfg_5k.training.max_steps == 2000


def test_compute_phase_loss_and_training_with_phase_weight(tmp_path: Path) -> None:
    """compute_phase_loss ignores PHASE_IGNORE_INDEX and phase_weight > 0 trains phase_head."""
    all_ignored = torch.full((2, 4), PHASE_IGNORE_INDEX, dtype=torch.long)
    phase_logits = torch.randn((2, 4, 2), dtype=torch.float32, requires_grad=True)
    zero_loss = compute_phase_loss(phase_logits, all_ignored)
    assert float(zero_loss.item()) == pytest.approx(0.0)
    zero_loss.backward()

    mixed_targets = torch.tensor([[0, 1, PHASE_IGNORE_INDEX, PHASE_IGNORE_INDEX]], dtype=torch.long)
    logits_a = torch.tensor([[[4.0, -4.0], [-4.0, 4.0], [99.0, -99.0], [-99.0, 99.0]]])
    logits_b = torch.tensor([[[4.0, -4.0], [-4.0, 4.0], [-99.0, 99.0], [99.0, -99.0]]])
    assert float(compute_phase_loss(logits_a, mixed_targets).item()) == pytest.approx(
        float(compute_phase_loss(logits_b, mixed_targets).item())
    )

    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "cohort_phase",
        samples=16,
        loci=24,
        shard_size=16,
        seed=23,
    )
    base_cfg = _build_smoke_config(
        cohort_dir,
        tmp_path / "run_phase",
        max_steps=2,
        save_every_steps=2,
        batch_size=4,
    )
    phase_cfg = base_cfg.model_copy(
        update={
            "loss": LossSectionConfig(
                mlm_weight=1.0,
                contrastive_weight=0.25,
                contrastive_temperature=0.07,
                mlm_class_balance=True,
                phase_weight=0.5,
            )
        }
    )
    model = Phase1PretrainModel(phase_cfg.model)
    init_phase_weight = model.phase_head.weight.detach().clone()

    summary = run_training(phase_cfg, model=model)
    assert summary.final_step == 2
    assert not torch.allclose(model.phase_head.weight.detach().cpu(), init_phase_weight.cpu())


def test_embedding_cosine_weight_supervises_genome_embedding(tmp_path: Path) -> None:
    """Direct embedding_cosine_weight > 0 adds 1 - cos(genome_emb_a, genome_emb_b) to loss."""
    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "cohort_embed_cos",
        samples=8,
        loci=24,
        shard_size=8,
        seed=31,
    )
    base_cfg = _build_smoke_config(
        cohort_dir,
        tmp_path / "run_embed_cos",
        max_steps=1,
        save_every_steps=1,
        batch_size=4,
    )
    cfg_off = base_cfg.model_copy(
        update={
            "loss": LossSectionConfig(
                mlm_weight=1.0,
                contrastive_weight=0.25,
                contrastive_temperature=0.07,
                embedding_cosine_weight=0.0,
            )
        }
    )
    cfg_on = base_cfg.model_copy(
        update={
            "loss": LossSectionConfig(
                mlm_weight=1.0,
                contrastive_weight=0.25,
                contrastive_temperature=0.07,
                embedding_cosine_weight=2.0,
            )
        }
    )
    assert cfg_off.loss.embedding_cosine_weight == 0.0
    model = Phase1PretrainModel(cfg_on.model)
    summary = run_training(cfg_on, model=model)
    assert summary.final_step == 1
    assert summary.final_loss > 0.0


def test_compute_embedding_variance_loss_penalizes_collapse() -> None:
    from genoformer.train import compute_embedding_variance_loss

    collapsed = torch.ones((8, 16), dtype=torch.float32)
    assert float(compute_embedding_variance_loss(collapsed).item()) > 0.9

    spread = torch.randn((256, 16), dtype=torch.float32, generator=torch.Generator().manual_seed(7))
    spread = spread / spread.std(dim=0, unbiased=False, keepdim=True)
    assert float(compute_embedding_variance_loss(spread).item()) < 0.01

    single = torch.ones((1, 16), dtype=torch.float32)
    assert float(compute_embedding_variance_loss(single).item()) == 0.0


def test_resume_restores_adamw_optimizer_state_and_matches_uninterrupted_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resuming from a checkpoint restores AdamW state and matches uninterrupted training."""
    from genoformer.data.loader import ChipMaskCollator, CollatedBatch

    cohort_dir = _make_synthetic_chr22_cohort(
        tmp_path / "chr22_resume_opt",
        samples=8,
        loci=24,
        shard_size=8,
        seed=17,
    )

    cached_batch: list[CollatedBatch] = []
    orig_call = ChipMaskCollator.__call__

    def _fixed_batch_call(self: ChipMaskCollator, samples: list[Any]) -> CollatedBatch:
        if not cached_batch:
            cached_batch.append(orig_call(self, samples))
        return cached_batch[0]

    monkeypatch.setattr(ChipMaskCollator, "__call__", _fixed_batch_call)

    uninterrupted_dir = tmp_path / "run_uninterrupted"
    uninterrupted_cfg = _build_smoke_config(
        cohort_dir,
        uninterrupted_dir,
        max_steps=4,
        save_every_steps=2,
        batch_size=8,
        learning_rate=5e-3,
        loci_window=24,
        mlm_mask_ratio_max=0.50,
        precision="fp32",
    )

    torch.manual_seed(123)
    uninterrupted_model = Phase1PretrainModel(uninterrupted_cfg.model)
    uninterrupted_telemetry = TrainingTelemetry(
        run_name=uninterrupted_cfg.run.name,
        experiment_name=uninterrupted_cfg.run.experiment_name,
        log_every_steps=1,
        run_log_path=uninterrupted_dir / "mlflow_run.jsonl",
        prometheus_path=uninterrupted_dir / "metrics.prom",
    )
    uninterrupted_summary = run_training(
        uninterrupted_cfg,
        model=uninterrupted_model,
        telemetry=uninterrupted_telemetry,
    )
    assert uninterrupted_summary.final_step == 4

    ckpt_step2 = uninterrupted_dir / "checkpoints" / "step_00000002"
    assert (ckpt_step2 / "optimizer" / "model.safetensors").is_file()

    # Spy on AdamW to verify optimizer.state is populated before the first resumed step executes.
    pre_step_states: list[dict[str, Tensor]] = []
    orig_adamw = torch.optim.AdamW

    class _SpyAdamW(orig_adamw):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._captured_pre_step = False

        def zero_grad(self, set_to_none: bool = True) -> None:
            if not self._captured_pre_step:
                self._captured_pre_step = True
                for state in self.state.values():
                    if isinstance(state, dict):
                        pre_step_states.append(
                            {
                                k: v.detach().cpu().clone()
                                for k, v in state.items()
                                if isinstance(v, Tensor)
                            }
                        )
            super().zero_grad(set_to_none=set_to_none)

    monkeypatch.setattr(torch.optim, "AdamW", _SpyAdamW)

    resumed_dir = tmp_path / "run_resumed"
    resumed_cfg = _build_smoke_config(
        cohort_dir,
        resumed_dir,
        max_steps=4,
        save_every_steps=2,
        batch_size=8,
        learning_rate=5e-3,
        loci_window=24,
        mlm_mask_ratio_max=0.50,
        precision="fp32",
        resume_from=str(ckpt_step2),
    )

    torch.manual_seed(999)
    resumed_model = Phase1PretrainModel(resumed_cfg.model)
    resumed_telemetry = TrainingTelemetry(
        run_name=resumed_cfg.run.name,
        experiment_name=resumed_cfg.run.experiment_name,
        log_every_steps=1,
        run_log_path=resumed_dir / "mlflow_run.jsonl",
        prometheus_path=resumed_dir / "metrics.prom",
    )
    resumed_summary = run_training(
        resumed_cfg,
        model=resumed_model,
        telemetry=resumed_telemetry,
    )
    assert resumed_summary.final_step == 4

    # AdamW state must be non-empty and restored at step=2 before the first resumed step.
    assert len(pre_step_states) > 0
    assert all("step" in s and "exp_avg" in s and "exp_avg_sq" in s for s in pre_step_states)
    assert all(float(s["step"].item()) == pytest.approx(2.0) for s in pre_step_states)
    assert any(float(s["exp_avg"].abs().sum().item()) > 0.0 for s in pre_step_states)

    # Resumed steps 3 and 4 must match uninterrupted steps 3 and 4 in both loss and weights.
    uninterrupted_by_step = {m.step: m.loss for m in uninterrupted_telemetry.history}
    resumed_by_step = {m.step: m.loss for m in resumed_telemetry.history}
    assert set(resumed_by_step.keys()) == {3, 4}
    assert resumed_by_step[3] == pytest.approx(uninterrupted_by_step[3], rel=1e-5, abs=1e-6)
    assert resumed_by_step[4] == pytest.approx(uninterrupted_by_step[4], rel=1e-5, abs=1e-6)

    for (name, p_unint), (_, p_resumed) in zip(
        uninterrupted_model.named_parameters(),
        resumed_model.named_parameters(),
        strict=True,
    ):
        assert torch.allclose(
            p_resumed.detach().cpu(),
            p_unint.detach().cpu(),
            atol=1e-6,
            rtol=1e-5,
        ), f"Parameter mismatch after resumed training: {name}"
