"""Phase 1 DDP pretraining orchestrator with safetensors checkpointing and NaN rollback."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import tomllib
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import torch
import torch.distributed as dist
import torch.nn.functional as nnf
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor, nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from genoformer.data.loader import (
    ChipMaskCollator,
    CohortSample,
    CollatedBatch,
    ZarrCohortDataset,
)
from genoformer.data.tokens import PHASE_IGNORE_INDEX, VENDOR_CHIPS, VendorChip
from genoformer.logger import StructuredLogger
from genoformer.model.backbone import (
    BackboneOutput,
    GenoformerBackbone,
    GlobalTransformerBlock,
    LocalLDTransformerBlock,
)
from genoformer.model.checkpoints import (
    CheckpointIntegrityError,
    load_checkpoint,
    save_checkpoint,
)
from genoformer.model.config import GenoformerModelConfig
from genoformer.telemetry import (
    ALERT_LOSS_NAN,
    AlertThresholds,
    TrainingTelemetry,
    sample_gpu_utilization_percent,
)

PrecisionMode = Literal["bf16", "fp32"]
DistributedStrategy = Literal["ddp", "fsdp"]
FsdpShardingMode = Literal["FULL_SHARD", "SHARD_GRAD_OP", "NO_SHARD"]


class GenoformerLossNaNError(RuntimeError):
    """Raised when non-finite loss divergence cannot be recovered via checkpoint rollback."""


class _StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RunSectionConfig(_StrictConfig):
    """Top-level run metadata and artifact output directory."""

    name: str = "phase1-base"
    experiment_name: str = "genoformer-phase1"
    seed: int = Field(default=42, ge=0)
    output_dir: Path = Path("runs/phase1_base")


class DataSectionConfig(_StrictConfig):
    """Zarr v3 streaming and chip-dropout collator parameters."""

    cohort_paths: tuple[Path, ...] = (Path("data/phase1_cohort"),)
    cohort_uris: tuple[str, ...] = ()
    s3_endpoint_url: str | None = None
    verify_manifest: bool = True
    batch_size: int = Field(default=8, ge=1)
    num_workers: int = Field(default=4, ge=0)
    prefetch_factor: int | None = Field(default=2, ge=1)
    window_size: int | None = Field(default=2048, ge=1)
    window_stride: int | None = Field(default=2048, ge=1)
    shuffle_shards: bool = True
    mlm_mask_ratio_min: float = Field(default=0.50, ge=0.0, le=1.0)
    mlm_mask_ratio_max: float = Field(default=0.95, ge=0.0, le=1.0)
    chips: tuple[VendorChip, ...] = VENDOR_CHIPS
    contrastive_pairing: bool = True
    phased_inputs: bool = False

    @model_validator(mode="after")
    def _validate_ranges(self) -> DataSectionConfig:
        if not self.cohort_paths and not self.cohort_uris:
            raise ValueError("cohort_paths or cohort_uris must contain at least one entry")
        if self.mlm_mask_ratio_min > self.mlm_mask_ratio_max:
            raise ValueError("mlm_mask_ratio_min must be <= mlm_mask_ratio_max")
        if not self.chips:
            raise ValueError("chips must contain at least one vendor chip")
        return self


class TrainingSectionConfig(_StrictConfig):
    """Optimizer, schedule, precision, and DDP/FSDP settings."""

    max_steps: int = Field(default=100_000, ge=1)
    warmup_steps: int = Field(default=2000, ge=0)
    learning_rate: float = Field(default=3e-4, gt=0.0)
    min_learning_rate: float = Field(default=1e-5, ge=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, gt=0.0)
    precision: PrecisionMode = "bf16"
    grad_accum_steps: int = Field(default=1, ge=1)
    ddp_find_unused_parameters: bool = False
    distributed_strategy: DistributedStrategy = "ddp"
    fsdp_sharding_strategy: FsdpShardingMode = "FULL_SHARD"
    fsdp_cpu_offload: bool = False
    activation_checkpointing: bool = False
    compile_model: bool = False

    @model_validator(mode="after")
    def _validate_lr_bounds(self) -> TrainingSectionConfig:
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate must be <= learning_rate")
        return self


class LossSectionConfig(_StrictConfig):
    """Pretraining loss weights and contrastive temperature."""

    mlm_weight: float = Field(default=1.0, ge=0.0)
    contrastive_weight: float = Field(default=0.25, ge=0.0)
    contrastive_temperature: float = Field(default=0.07, gt=0.0)
    mlm_class_balance: bool = False
    phase_weight: float = Field(default=0.0, ge=0.0)
    embedding_cosine_weight: float = Field(default=0.0, ge=0.0)
    embedding_variance_weight: float = Field(default=0.0, ge=0.0)
    ancestry_weight: float = Field(default=0.0, ge=0.0)


class CheckpointSectionConfig(_StrictConfig):
    """Periodic checkpointing and GenoformerLossNaN rollback configuration."""

    save_every_steps: int = Field(default=2000, ge=1)
    keep_last: int = Field(default=3, ge=1)
    resume_from: str = ""
    nan_lr_decay_factor: float = Field(default=0.5, gt=0.0, lt=1.0)
    nan_consecutive_limit: int = Field(default=2, ge=1)
    max_nan_rollbacks: int = Field(default=3, ge=0)


class TelemetrySectionConfig(_StrictConfig):
    """Telemetry emission intervals and runbook alert thresholds."""

    log_every_steps: int = Field(default=50, ge=1)
    gpu_util_min_percent: float = Field(default=60.0, ge=0.0, le=100.0)
    gpu_util_window_s: float = Field(default=900.0, ge=0.0)
    cross_chip_min_cosine: float = Field(default=0.95, ge=-1.0, le=1.0)


class Phase1TrainConfig(_StrictConfig):
    """Complete validated configuration for Phase 1 self-supervised pretraining."""

    run: RunSectionConfig = Field(default_factory=RunSectionConfig)
    data: DataSectionConfig = Field(default_factory=DataSectionConfig)
    model: GenoformerModelConfig = Field(default_factory=GenoformerModelConfig)
    training: TrainingSectionConfig = Field(default_factory=TrainingSectionConfig)
    loss: LossSectionConfig = Field(default_factory=LossSectionConfig)
    checkpoint: CheckpointSectionConfig = Field(default_factory=CheckpointSectionConfig)
    telemetry: TelemetrySectionConfig = Field(default_factory=TelemetrySectionConfig)


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    """Final metrics and artifact paths returned by Phase 1 training."""

    status: str
    run_name: str
    final_step: int
    epochs_completed: int
    initial_loss: float
    final_loss: float
    final_learning_rate: float
    rollback_count: int
    nan_events_total: int
    latest_checkpoint_dir: str | None
    mlflow_log_path: str
    prometheus_path: str
    world_size: int


@dataclass(frozen=True, slots=True)
class _DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    is_distributed: bool
    device: torch.device


class _ShardedZarrIterableDataset(IterableDataset[CohortSample]):
    """Wrap ZarrCohortDataset so each (DDP rank, DataLoader worker) reads disjoint shards."""

    def __init__(self, dataset: ZarrCohortDataset, *, rank: int, world_size: int) -> None:
        super().__init__()
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[CohortSample]:
        worker_info = get_worker_info()
        if worker_info is None:
            worker_id = self.rank
            num_workers = self.world_size
        else:
            worker_id = self.rank * worker_info.num_workers + worker_info.id
            num_workers = self.world_size * worker_info.num_workers
        return self.dataset.iter_worker(worker_id=worker_id, num_workers=num_workers)


class Phase1PretrainModel(nn.Module):
    """GenoformerBackbone paired with Phase 1 MLM dosage and cross-chip contrastive heads."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        contrastive_dim: int = 128,
        logger: StructuredLogger | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.backbone = GenoformerBackbone(config, logger=logger)
        self.mlm_head = nn.Sequential(
            nn.LayerNorm(config.d_model, eps=config.layer_norm_eps),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, 3),
        )
        self.contrastive_proj = nn.Sequential(
            nn.LayerNorm(config.d_model, eps=config.layer_norm_eps),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, contrastive_dim),
        )
        self.phase_head = nn.Linear(config.d_model, 2)
        self.ancestry_head = nn.Linear(config.d_model, config.n_ancestry_pops)

    def encode_view(
        self,
        states: Tensor,
        chrom_ids: Tensor,
        positions_bp: Tensor,
        positions_cm: Tensor,
        ref_alleles: Tensor,
        alt_alleles: Tensor,
    ) -> tuple[BackboneOutput, Tensor, Tensor]:
        """Encode one masked chip view into backbone output, dosage logits, and projection."""
        backbone_out = self.backbone(
            states,
            chrom_ids,
            positions_bp,
            positions_cm,
            ref_alleles,
            alt_alleles,
        )
        dosage_logits = self.mlm_head(backbone_out.token_states)
        proj = nnf.normalize(self.contrastive_proj(backbone_out.genome_embedding), p=2, dim=-1)
        return backbone_out, dosage_logits, proj

    def forward(
        self,
        states: Tensor,
        chrom_ids: Tensor,
        positions_bp: Tensor,
        positions_cm: Tensor,
        ref_alleles: Tensor,
        alt_alleles: Tensor,
    ) -> tuple[BackboneOutput, Tensor, Tensor]:
        """Forward pass delegating to encode_view so DDP/FSDP hooks execute."""
        return self.encode_view(
            states,
            chrom_ids,
            positions_bp,
            positions_cm,
            ref_alleles,
            alt_alleles,
        )


def load_train_config(config_path: Path) -> Phase1TrainConfig:
    """Load and strictly validate a Phase 1 TOML training configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Training config file not found: {config_path}")
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return Phase1TrainConfig.model_validate(raw)


def compute_cosine_warmup_lr(
    step: int,
    *,
    max_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
    lr_scale: float = 1.0,
) -> float:
    """Compute linear warmup + cosine decay learning rate scaled by NaN decay factor."""
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    if warmup_steps > 0 and step <= warmup_steps:
        base_lr = peak_lr * (step / float(warmup_steps))
    elif max_steps <= warmup_steps:
        base_lr = peak_lr
    else:
        clamped = min(step, max_steps)
        progress = (clamped - warmup_steps) / float(max(1, max_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        base_lr = min_lr + (peak_lr - min_lr) * cosine
    return base_lr * lr_scale


def compute_mlm_loss(
    logits: Tensor,
    target_dosage: Tensor,
    mlm_mask: Tensor,
    probe_mask: Tensor | None = None,
    class_balance: bool = False,
) -> Tensor:
    """Compute masked genotype dosage cross-entropy loss over masked loci."""
    active_mask = mlm_mask.to(torch.bool)
    if not bool(active_mask.any()):
        if probe_mask is not None and bool((~probe_mask.to(torch.bool)).any()):
            active_mask = ~probe_mask.to(torch.bool)
        else:
            active_mask = torch.ones_like(active_mask, dtype=torch.bool)

    masked_logits = logits[active_mask].float()
    masked_targets = target_dosage[active_mask].to(dtype=torch.long)
    weight: Tensor | None = None
    if class_balance and masked_targets.numel() > 0:
        counts = torch.bincount(masked_targets.clamp(0, 2), minlength=3).float()
        present = counts > 0
        if bool(present.any()):
            total = counts.sum()
            inv_freq = torch.ones(3, dtype=torch.float32, device=masked_logits.device)
            inv_freq[present] = (total / counts[present]).clamp(min=0.5, max=10.0)
            inv_freq[present] = inv_freq[present] / inv_freq[present].mean()
            weight = inv_freq
    return nnf.cross_entropy(masked_logits, masked_targets, weight=weight)


def compute_phase_loss(
    phase_logits: Tensor,
    target_phase: Tensor,
) -> Tensor:
    """Compute cross-entropy phasing loss over heterozygous loci, ignoring PHASE_IGNORE_INDEX."""
    valid_mask = target_phase != PHASE_IGNORE_INDEX
    if not bool(valid_mask.any()):
        return phase_logits.float().sum() * 0.0
    return nnf.cross_entropy(
        phase_logits.float().reshape(-1, 2),
        target_phase.to(dtype=torch.long).reshape(-1),
        ignore_index=PHASE_IGNORE_INDEX,
    )


def compute_ancestry_loss(
    ancestry_logits: Tensor,
    target_ancestry: Tensor,
) -> Tensor:
    """Compute soft cross-entropy loss against global ancestry simplex targets."""
    probs = target_ancestry.float()
    row_sums = probs.sum(dim=-1, keepdim=True)
    valid = row_sums.squeeze(-1) > 0.0
    if not bool(valid.any()):
        return ancestry_logits.float().sum() * 0.0
    probs_valid = probs[valid] / row_sums[valid]
    log_probs = nnf.log_softmax(ancestry_logits.float()[valid], dim=-1)
    return -(probs_valid * log_probs).sum(dim=-1).mean()


def compute_embedding_variance_loss(
    embeddings: Tensor,
    *,
    target_std: float = 1.0,
) -> Tensor:
    """VICReg-style hinge loss keeping per-dimension batch std above target_std."""
    if embeddings.shape[0] < 2:
        return embeddings.float().sum() * 0.0
    std = torch.sqrt(embeddings.float().var(dim=0, unbiased=False) + 1e-4)
    return nnf.relu(target_std - std).mean()


def compute_contrastive_loss(
    proj_a: Tensor,
    proj_b: Tensor,
    *,
    temperature: float,
) -> Tensor:
    """Compute symmetric InfoNCE loss between paired cross-chip genome embeddings."""
    z_a = nnf.normalize(proj_a.float(), p=2, dim=-1)
    z_b = nnf.normalize(proj_b.float(), p=2, dim=-1)
    batch_size = z_a.shape[0]
    if batch_size < 2:
        # Single-sample batches lack negatives; align the cross-chip pair directly.
        return (1.0 - nnf.cosine_similarity(z_a, z_b, dim=-1)).mean()

    logits = (z_a @ z_b.transpose(0, 1)) / temperature
    labels = torch.arange(batch_size, device=z_a.device, dtype=torch.long)
    return 0.5 * (
        nnf.cross_entropy(logits, labels) + nnf.cross_entropy(logits.transpose(0, 1), labels)
    )


def _init_distributed(logger: StructuredLogger) -> _DistributedContext:
    """Initialize single-device or torch.distributed DDP runtime context."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()

    if world_size > 1 or dist.is_initialized():
        backend = "nccl" if (use_cuda and sys.platform != "win32") else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        else:
            backend = str(dist.get_backend())
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        if use_cuda and not (backend == "gloo" and sys.platform == "win32"):
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        logger.info(
            "Initialized torch.distributed DDP process",
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            backend=backend,
            device=str(device),
        )
        return _DistributedContext(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            is_distributed=True,
            device=device,
        )

    device = torch.device("cuda", 0) if use_cuda else torch.device("cpu")
    return _DistributedContext(
        rank=0,
        local_rank=0,
        world_size=1,
        is_distributed=False,
        device=device,
    )


def _cleanup_distributed(ctx: _DistributedContext) -> None:
    """Destroy the active DDP process group cleanly."""
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def _synchronize_finite_flag(is_finite: bool, ctx: _DistributedContext) -> bool:
    """Ensure all DDP ranks agree on loss/gradient finiteness before stepping or rolling back."""
    if not ctx.is_distributed:
        return is_finite
    flag = torch.tensor(1 if is_finite else 0, dtype=torch.int32, device=ctx.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return int(flag.item()) == 1


def _extract_optimizer_tensors(optimizer: torch.optim.Optimizer) -> dict[str, Tensor]:
    """Flatten AdamW state tensors into a safetensors-compatible mapping."""
    tensors: dict[str, Tensor] = {}
    for group_idx, group in enumerate(optimizer.param_groups):
        for param_idx, param in enumerate(group["params"]):
            state = optimizer.state.get(param)
            if not state:
                continue
            for key, val in state.items():
                if isinstance(val, torch.Tensor):
                    tensors[f"g{group_idx}.p{param_idx}.{key}"] = val
    return tensors


def _restore_optimizer_tensors(
    optimizer: torch.optim.Optimizer,
    tensors: dict[str, Tensor],
    device: torch.device,
) -> None:
    """Restore AdamW state tensors from a verified safetensors mapping."""
    optimizer.state.clear()
    for group_idx, group in enumerate(optimizer.param_groups):
        for param_idx, param in enumerate(group["params"]):
            prefix = f"g{group_idx}.p{param_idx}."
            restored: dict[str, Tensor] = {}
            for full_key, tensor in tensors.items():
                if full_key.startswith(prefix):
                    field_name = full_key[len(prefix) :]
                    target_device = torch.device("cpu") if field_name == "step" else device
                    restored[field_name] = tensor.to(device=target_device).clone()
            if restored:
                optimizer.state[param] = restored


def _apply_activation_checkpointing(model: Phase1PretrainModel) -> None:
    """Wrap local and global transformer blocks with non-reentrant activation checkpointing."""

    def _check_fn(submodule: nn.Module) -> bool:
        return isinstance(submodule, (LocalLDTransformerBlock, GlobalTransformerBlock))

    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=lambda module: checkpoint_wrapper(
            module, checkpoint_impl=CheckpointImpl.NO_REENTRANT
        ),
        check_fn=_check_fn,
    )


def _wrap_distributed_model(
    raw_model: Phase1PretrainModel,
    config: Phase1TrainConfig,
    ctx: _DistributedContext,
    logger: StructuredLogger,
) -> nn.Module:
    """Wrap model in DDP or FSDP according to training configuration."""
    if not ctx.is_distributed:
        return raw_model

    if config.training.distributed_strategy == "fsdp":
        if ctx.device.type != "cuda":
            logger.warning(
                "FSDP requires a CUDA accelerator; falling back to DDP on CPU",
                extra={"device": str(ctx.device), "rank": ctx.rank},
            )
        else:
            sharding_map: dict[FsdpShardingMode, ShardingStrategy] = {
                "FULL_SHARD": ShardingStrategy.FULL_SHARD,
                "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
                "NO_SHARD": ShardingStrategy.NO_SHARD,
            }
            mixed_precision: MixedPrecision | None = None
            if config.training.precision == "bf16":
                mixed_precision = MixedPrecision(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.bfloat16,
                    buffer_dtype=torch.bfloat16,
                )
            return FullyShardedDataParallel(
                raw_model,
                sharding_strategy=sharding_map[config.training.fsdp_sharding_strategy],
                cpu_offload=CPUOffload(offload_params=config.training.fsdp_cpu_offload),
                mixed_precision=mixed_precision,
                device_id=ctx.local_rank,
                use_orig_params=True,
            )

    return DistributedDataParallel(
        raw_model,
        device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None,
        find_unused_parameters=config.training.ddp_find_unused_parameters,
    )


def _save_training_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoints_root: Path,
    step: int,
    epoch: int,
    lr_scale: float,
    rollback_count: int,
    config: Phase1TrainConfig,
    keep_last: int,
    rank: int = 0,
    logger: StructuredLogger,
) -> Path | None:
    """Save verified safetensors model + optimizer state and prune older checkpoints."""
    ckpt_dir = checkpoints_root / f"step_{step:08d}"
    if isinstance(model, FullyShardedDataParallel):
        full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FullyShardedDataParallel.state_dict_type(
            model,
            StateDictType.FULL_STATE_DICT,
            full_cfg,
        ):
            consolidated = model.state_dict()
        if rank != 0:
            return None
        save_checkpoint(
            consolidated,
            ckpt_dir,
            step=step,
            epoch=epoch,
            config=config.model.model_dump(mode="json"),
            extra_metadata={
                "lr_scale": lr_scale,
                "rollback_count": rollback_count,
                "run_name": config.run.name,
                "distributed_strategy": config.training.distributed_strategy,
            },
            logger=logger,
        )
    else:
        if rank != 0:
            return None
        inner_model = cast(nn.Module, getattr(model, "_orig_mod", model))
        target_model = (
            inner_model.module if isinstance(inner_model, DistributedDataParallel) else inner_model
        )
        save_checkpoint(
            target_model,
            ckpt_dir,
            step=step,
            epoch=epoch,
            config=config.model.model_dump(mode="json"),
            extra_metadata={
                "lr_scale": lr_scale,
                "rollback_count": rollback_count,
                "run_name": config.run.name,
                "distributed_strategy": config.training.distributed_strategy,
            },
            logger=logger,
        )
    opt_tensors = _extract_optimizer_tensors(optimizer)
    if opt_tensors and not isinstance(model, FullyShardedDataParallel):
        save_checkpoint(
            opt_tensors,
            ckpt_dir / "optimizer",
            step=step,
            epoch=epoch,
            extra_metadata={"format": "adamw_safetensors"},
            logger=logger,
        )

    latest_pointer = checkpoints_root / "latest.json"
    latest_pointer.write_text(
        json.dumps({"step": step, "checkpoint_dir": ckpt_dir.name}, indent=2) + "\n",
        encoding="utf-8",
    )

    existing = sorted(
        p for p in checkpoints_root.iterdir() if p.is_dir() and p.name.startswith("step_")
    )
    while len(existing) > keep_last:
        stale = existing.pop(0)
        if stale != ckpt_dir:
            shutil.rmtree(stale)

    return ckpt_dir


def _load_training_checkpoint(
    *,
    ckpt_dir: Path,
    model: Phase1PretrainModel,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    logger: StructuredLogger,
) -> tuple[int, int, float]:
    """Load verified safetensors model and optional optimizer state from ckpt_dir."""
    loaded = load_checkpoint(
        ckpt_dir,
        model=model,
        device=str(device),
        strict=True,
        verify_sha256=True,
        logger=logger,
    )
    if optimizer is not None:
        opt_dir = ckpt_dir / "optimizer"
        if opt_dir.is_dir():
            loaded_opt = load_checkpoint(
                opt_dir,
                device="cpu",
                verify_sha256=True,
                logger=logger,
            )
            _restore_optimizer_tensors(optimizer, loaded_opt.tensors, device)
        else:
            optimizer.state.clear()

    raw_step = loaded.metadata.get("step", 0)
    raw_epoch = loaded.metadata.get("epoch", 0)
    extra = loaded.metadata.get("extra", {})
    raw_lr_scale = extra.get("lr_scale", 1.0) if isinstance(extra, dict) else 1.0
    if not isinstance(raw_step, int) or not isinstance(raw_epoch, int):
        raise CheckpointIntegrityError(f"Invalid step/epoch metadata in {ckpt_dir}")
    if not isinstance(raw_lr_scale, (int, float)):
        raise CheckpointIntegrityError(f"Invalid lr_scale metadata in {ckpt_dir}")
    return raw_step, raw_epoch, float(raw_lr_scale)


@dataclass(frozen=True, slots=True)
class _BatchLosses:
    total_loss: Tensor
    mlm_loss: Tensor
    contrastive_loss: Tensor
    phase_loss: Tensor
    ancestry_loss: Tensor
    embedding_align_loss: Tensor
    embedding_variance_loss: Tensor
    cross_chip_cosine: float | None


def _compute_batch_losses(
    model: nn.Module,
    batch: CollatedBatch,
    config: Phase1TrainConfig,
    device: torch.device,
    autocast_enabled: bool,
) -> _BatchLosses:
    """Run forward pass on paired cross-chip views and compute total pretraining loss."""
    chrom_ids = torch.as_tensor(batch.chromosomes, dtype=torch.long, device=device)
    positions_bp = torch.as_tensor(batch.positions_bp, dtype=torch.long, device=device)
    positions_cm = torch.as_tensor(batch.positions_cm, dtype=torch.float32, device=device)
    ref_alleles = torch.as_tensor(batch.ref_alleles, dtype=torch.long, device=device)
    alt_alleles = torch.as_tensor(batch.alt_alleles, dtype=torch.long, device=device)
    target_dosage = torch.as_tensor(batch.target_dosage, dtype=torch.long, device=device)

    states_a = torch.as_tensor(batch.view_a.input_states, dtype=torch.long, device=device)
    mlm_mask_a = torch.as_tensor(batch.view_a.mlm_mask, dtype=torch.bool, device=device)
    probe_mask_a = torch.as_tensor(batch.view_a.probe_mask, dtype=torch.bool, device=device)

    with torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=autocast_enabled,
    ):
        out_a, logits_a, proj_a = cast(
            tuple[BackboneOutput, Tensor, Tensor],
            model(states_a, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles),
        )
        mlm_loss = compute_mlm_loss(
            logits_a,
            target_dosage,
            mlm_mask_a,
            probe_mask_a,
            class_balance=config.loss.mlm_class_balance,
        )

        phase_loss = torch.zeros((), dtype=torch.float32, device=device)
        inner_model = getattr(model, "_orig_mod", model)
        base_model = cast(
            Phase1PretrainModel,
            inner_model.module if isinstance(inner_model, DistributedDataParallel) else inner_model,
        )
        target_phase: Tensor | None = None
        if config.loss.phase_weight > 0.0:
            target_phase = torch.as_tensor(batch.target_phase, dtype=torch.long, device=device)
            phase_loss = compute_phase_loss(base_model.phase_head(out_a.token_states), target_phase)
        else:
            # Keep phase_head in the autograd graph with zero grad when DDP has find_unused_parameters=False.
            phase_loss = base_model.phase_head(out_a.token_states).float().sum() * 0.0

        target_ancestry: Tensor | None = None
        if config.loss.ancestry_weight > 0.0:
            target_ancestry = torch.as_tensor(
                batch.global_ancestry, dtype=torch.float32, device=device
            )
            ancestry_loss = compute_ancestry_loss(
                base_model.ancestry_head(out_a.genome_embedding), target_ancestry
            )
        else:
            ancestry_loss = base_model.ancestry_head(out_a.genome_embedding).float().sum() * 0.0

        contrastive_loss = torch.zeros((), dtype=torch.float32, device=device)
        embedding_align_loss = torch.zeros((), dtype=torch.float32, device=device)
        embedding_variance_loss = torch.zeros((), dtype=torch.float32, device=device)
        if config.loss.embedding_variance_weight > 0.0:
            embedding_variance_loss = compute_embedding_variance_loss(out_a.genome_embedding)
        cross_chip_cos: float | None = None
        if batch.view_b is not None:
            states_b = torch.as_tensor(batch.view_b.input_states, dtype=torch.long, device=device)
            mlm_mask_b = torch.as_tensor(batch.view_b.mlm_mask, dtype=torch.bool, device=device)
            probe_mask_b = torch.as_tensor(batch.view_b.probe_mask, dtype=torch.bool, device=device)
            out_b, logits_b, proj_b = cast(
                tuple[BackboneOutput, Tensor, Tensor],
                model(states_b, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles),
            )
            mlm_loss_b = compute_mlm_loss(
                logits_b,
                target_dosage,
                mlm_mask_b,
                probe_mask_b,
                class_balance=config.loss.mlm_class_balance,
            )
            mlm_loss = 0.5 * (mlm_loss + mlm_loss_b)
            if target_phase is not None:
                phase_loss_b = compute_phase_loss(
                    base_model.phase_head(out_b.token_states), target_phase
                )
                phase_loss = 0.5 * (phase_loss + phase_loss_b)
            if target_ancestry is not None:
                ancestry_loss_b = compute_ancestry_loss(
                    base_model.ancestry_head(out_b.genome_embedding), target_ancestry
                )
                ancestry_loss = 0.5 * (ancestry_loss + ancestry_loss_b)
            contrastive_loss = compute_contrastive_loss(
                proj_a,
                proj_b,
                temperature=config.loss.contrastive_temperature,
            )
            cos_vals = nnf.cosine_similarity(
                out_a.genome_embedding.float(),
                out_b.genome_embedding.float(),
                dim=-1,
            )
            if config.loss.embedding_cosine_weight > 0.0:
                embedding_align_loss = (1.0 - cos_vals).mean()
            if config.loss.embedding_variance_weight > 0.0:
                embedding_variance_loss = 0.5 * (
                    embedding_variance_loss
                    + compute_embedding_variance_loss(out_b.genome_embedding)
                )
            cross_chip_cos = float(cos_vals.detach().mean().item())

        total_loss = (
            config.loss.mlm_weight * mlm_loss
            + config.loss.contrastive_weight * contrastive_loss
            + config.loss.phase_weight * phase_loss
            + config.loss.embedding_cosine_weight * embedding_align_loss
            + config.loss.embedding_variance_weight * embedding_variance_loss
            + config.loss.ancestry_weight * ancestry_loss
        )

    return _BatchLosses(
        total_loss=total_loss,
        mlm_loss=mlm_loss.detach(),
        contrastive_loss=contrastive_loss.detach(),
        phase_loss=phase_loss.detach(),
        ancestry_loss=ancestry_loss.detach(),
        embedding_align_loss=embedding_align_loss.detach(),
        embedding_variance_loss=embedding_variance_loss.detach(),
        cross_chip_cosine=cross_chip_cos,
    )


def _resolve_latest_checkpoint(checkpoints_root: Path, explicit_resume: str) -> Path | None:
    """Resolve an explicit resume checkpoint path or latest.json inside checkpoints_root."""
    if explicit_resume.strip():
        candidate = Path(explicit_resume)
        if not candidate.exists():
            raise FileNotFoundError(f"Configured resume_from checkpoint not found: {candidate}")
        return candidate

    latest_ptr = checkpoints_root / "latest.json"
    if latest_ptr.is_file():
        payload = json.loads(latest_ptr.read_text(encoding="utf-8"))
        name = payload.get("checkpoint_dir")
        if isinstance(name, str) and name:
            candidate = checkpoints_root / name
            if candidate.is_dir():
                return candidate
    return None


def _compute_total_grad_norm(model: nn.Module) -> float:
    """Compute the L2 norm of all parameter gradients without mutating them."""
    sq_sum = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm = float(param.grad.detach().float().norm(2).item())
            if not math.isfinite(grad_norm):
                return grad_norm
            sq_sum += grad_norm * grad_norm
    return math.sqrt(sq_sum)


def run_training(
    config: Phase1TrainConfig,
    *,
    model: Phase1PretrainModel | None = None,
    logger: StructuredLogger | None = None,
    telemetry: TrainingTelemetry | None = None,
) -> TrainingSummary:
    """Execute Phase 1 single-device or DDP pretraining with NaN rollback and telemetry."""
    log = logger if logger is not None else StructuredLogger("genoformer.train")
    ctx = _init_distributed(log)
    try:
        torch.manual_seed(config.run.seed + ctx.rank)
        output_dir = config.run.output_dir
        checkpoints_root = output_dir / "checkpoints"
        if ctx.rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            checkpoints_root.mkdir(parents=True, exist_ok=True)
        if ctx.is_distributed:
            dist.barrier()

        active_telemetry = (
            telemetry
            if telemetry is not None
            else TrainingTelemetry(
                run_name=config.run.name,
                experiment_name=config.run.experiment_name,
                rank=ctx.rank,
                log_every_steps=config.telemetry.log_every_steps,
                run_log_path=output_dir / "mlflow_run.jsonl",
                prometheus_path=output_dir / "metrics.prom",
                thresholds=AlertThresholds(
                    nan_consecutive_steps=config.checkpoint.nan_consecutive_limit,
                    gpu_util_min_percent=config.telemetry.gpu_util_min_percent,
                    gpu_util_window_s=config.telemetry.gpu_util_window_s,
                    cross_chip_min_cosine=config.telemetry.cross_chip_min_cosine,
                ),
                logger=log,
            )
        )
        active_telemetry.log_params(
            {
                "d_model": config.model.d_model,
                "n_heads": config.model.n_heads,
                "n_local_layers": config.model.n_local_layers,
                "n_global_layers": config.model.n_global_layers,
                "precision": config.training.precision,
                "learning_rate": config.training.learning_rate,
                "max_steps": config.training.max_steps,
                "world_size": ctx.world_size,
            }
        )

        cohort_sources: list[Path | str] = (
            list(config.data.cohort_uris)
            if config.data.cohort_uris
            else list(config.data.cohort_paths)
        )
        dataset = ZarrCohortDataset(
            cohort_sources,
            verify_manifest=config.data.verify_manifest,
            window_size=config.data.window_size,
            window_stride=config.data.window_stride,
            shuffle_shards=config.data.shuffle_shards,
            seed=config.run.seed,
            logger=log,
        )
        collator = ChipMaskCollator(
            mlm_mask_ratio_range=(
                config.data.mlm_mask_ratio_min,
                config.data.mlm_mask_ratio_max,
            ),
            chips=config.data.chips,
            contrastive_pairing=config.data.contrastive_pairing,
            phased_inputs=config.data.phased_inputs,
            seed=config.run.seed + ctx.rank,
        )
        iterable_ds = _ShardedZarrIterableDataset(dataset, rank=ctx.rank, world_size=ctx.world_size)
        loader: DataLoader[CohortSample] = DataLoader(
            iterable_ds,
            batch_size=config.data.batch_size,
            num_workers=config.data.num_workers,
            prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None,
            collate_fn=collator,
            pin_memory=(ctx.device.type == "cuda"),
        )

        raw_model = (Phase1PretrainModel(config.model, logger=log) if model is None else model).to(
            ctx.device
        )
        if config.training.activation_checkpointing:
            _apply_activation_checkpointing(raw_model)

        wrapped_model = _wrap_distributed_model(raw_model, config, ctx, log)
        if config.training.compile_model and ctx.device.type == "cuda":
            wrapped_model = cast(nn.Module, torch.compile(wrapped_model))
        optimizer = torch.optim.AdamW(
            wrapped_model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

        step = 0
        epoch = 0
        lr_scale = 1.0
        last_verified_ckpt: Path | None = None
        resume_target = _resolve_latest_checkpoint(checkpoints_root, config.checkpoint.resume_from)
        if resume_target is not None:
            step, epoch, lr_scale = _load_training_checkpoint(
                ckpt_dir=resume_target,
                model=raw_model,
                optimizer=(None if config.training.distributed_strategy == "fsdp" else optimizer),
                device=ctx.device,
                logger=log,
            )
            last_verified_ckpt = resume_target

        autocast_enabled = config.training.precision == "bf16"
        initial_loss: float | None = None
        final_loss = 0.0
        current_lr = config.training.learning_rate * lr_scale
        consecutive_nan = 0
        rollback_count = 0

        wrapped_model.train()
        while step < config.training.max_steps:
            dataset.set_epoch(epoch)
            batch_iter = iter(loader)
            had_batches = False

            while step < config.training.max_steps:
                optimizer.zero_grad(set_to_none=True)
                accum_loss_val = 0.0
                accum_mlm_val = 0.0
                accum_con_val = 0.0
                accum_phase_val = 0.0
                accum_anc_val = 0.0
                accum_align_val = 0.0
                accum_var_val = 0.0
                accum_samples = 0
                accum_tokens = 0
                cross_chip_cos: float | None = None
                step_start = time.perf_counter()

                micro_ran = 0
                for _micro_idx in range(config.training.grad_accum_steps):
                    try:
                        batch = next(batch_iter)
                    except StopIteration:
                        break
                    had_batches = True
                    micro_ran += 1
                    batch_losses = _compute_batch_losses(
                        wrapped_model,
                        batch,
                        config,
                        ctx.device,
                        autocast_enabled,
                    )
                    scaled_loss = batch_losses.total_loss / float(config.training.grad_accum_steps)
                    scaled_loss.backward()

                    accum_loss_val += float(batch_losses.total_loss.detach().item())
                    accum_mlm_val += float(batch_losses.mlm_loss.item())
                    accum_con_val += float(batch_losses.contrastive_loss.item())
                    accum_phase_val += float(batch_losses.phase_loss.item())
                    accum_anc_val += float(batch_losses.ancestry_loss.item())
                    accum_align_val += float(batch_losses.embedding_align_loss.item())
                    accum_var_val += float(batch_losses.embedding_variance_loss.item())
                    accum_samples += len(batch.sample_ids)
                    accum_tokens += int(batch.view_a.input_states.size)
                    if batch_losses.cross_chip_cosine is not None:
                        cross_chip_cos = batch_losses.cross_chip_cosine

                if micro_ran == 0:
                    break

                mean_loss = accum_loss_val / float(micro_ran)
                mean_mlm = accum_mlm_val / float(micro_ran)
                mean_con = accum_con_val / float(micro_ran)
                mean_phase = accum_phase_val / float(micro_ran)
                mean_anc = accum_anc_val / float(micro_ran)
                mean_align = accum_align_val / float(micro_ran)
                mean_var = accum_var_val / float(micro_ran)

                next_step = step + 1
                current_lr = compute_cosine_warmup_lr(
                    next_step,
                    max_steps=config.training.max_steps,
                    warmup_steps=config.training.warmup_steps,
                    peak_lr=config.training.learning_rate,
                    min_lr=config.training.min_learning_rate,
                    lr_scale=lr_scale,
                )
                for group in optimizer.param_groups:
                    group["lr"] = current_lr

                grad_norm = _compute_total_grad_norm(wrapped_model)
                local_finite = math.isfinite(mean_loss) and math.isfinite(grad_norm)
                all_finite = _synchronize_finite_flag(local_finite, ctx)
                step_elapsed = time.perf_counter() - step_start

                if not all_finite:
                    optimizer.zero_grad(set_to_none=True)
                    consecutive_nan += 1
                    active_telemetry.record_step(
                        step=next_step,
                        loss=mean_loss,
                        mlm_loss=mean_mlm,
                        contrastive_loss=mean_con,
                        grad_norm=grad_norm,
                        learning_rate=current_lr,
                        batch_size=accum_samples,
                        num_tokens=accum_tokens,
                        step_time_s=step_elapsed,
                        gpu_utilization_percent=sample_gpu_utilization_percent(ctx.local_rank),
                        cross_chip_cosine_similarity=cross_chip_cos,
                        phase_loss=mean_phase,
                        ancestry_loss=mean_anc,
                        embedding_align_loss=mean_align,
                        embedding_variance_loss=mean_var,
                    )
                    if consecutive_nan >= config.checkpoint.nan_consecutive_limit:
                        if last_verified_ckpt is None:
                            raise GenoformerLossNaNError(
                                f"{ALERT_LOSS_NAN} triggered at step {next_step} with no verified checkpoint"
                            )
                        if rollback_count >= config.checkpoint.max_nan_rollbacks:
                            raise GenoformerLossNaNError(
                                f"{ALERT_LOSS_NAN} exceeded max_nan_rollbacks ({config.checkpoint.max_nan_rollbacks})"
                            )

                        restored_step, restored_epoch, _ = _load_training_checkpoint(
                            ckpt_dir=last_verified_ckpt,
                            model=raw_model,
                            optimizer=(
                                None
                                if config.training.distributed_strategy == "fsdp"
                                else optimizer
                            ),
                            device=ctx.device,
                            logger=log,
                        )
                        old_lr = current_lr
                        lr_scale *= config.checkpoint.nan_lr_decay_factor
                        new_lr = compute_cosine_warmup_lr(
                            max(1, restored_step),
                            max_steps=config.training.max_steps,
                            warmup_steps=config.training.warmup_steps,
                            peak_lr=config.training.learning_rate,
                            min_lr=config.training.min_learning_rate,
                            lr_scale=lr_scale,
                        )
                        rollback_count += 1
                        consecutive_nan = 0
                        step = restored_step
                        epoch = restored_epoch
                        current_lr = new_lr
                        active_telemetry.record_rollback(
                            from_step=next_step,
                            to_step=restored_step,
                            old_lr=old_lr,
                            new_lr=new_lr,
                            checkpoint_dir=last_verified_ckpt,
                        )
                    continue

                if isinstance(wrapped_model, FullyShardedDataParallel):
                    wrapped_model.clip_grad_norm_(config.training.grad_clip_norm)
                else:
                    torch.nn.utils.clip_grad_norm_(
                        wrapped_model.parameters(),
                        max_norm=config.training.grad_clip_norm,
                    )
                optimizer.step()
                consecutive_nan = 0
                step = next_step
                if initial_loss is None:
                    initial_loss = mean_loss
                final_loss = mean_loss

                active_telemetry.record_step(
                    step=step,
                    loss=mean_loss,
                    mlm_loss=mean_mlm,
                    contrastive_loss=mean_con,
                    grad_norm=grad_norm,
                    learning_rate=current_lr,
                    batch_size=accum_samples,
                    num_tokens=accum_tokens,
                    step_time_s=step_elapsed,
                    gpu_utilization_percent=sample_gpu_utilization_percent(ctx.local_rank),
                    cross_chip_cosine_similarity=cross_chip_cos,
                    phase_loss=mean_phase,
                    ancestry_loss=mean_anc,
                    embedding_align_loss=mean_align,
                    embedding_variance_loss=mean_var,
                )

                if (
                    step % config.checkpoint.save_every_steps == 0
                    or step == config.training.max_steps
                ):
                    saved_ckpt = _save_training_checkpoint(
                        model=wrapped_model,
                        optimizer=optimizer,
                        checkpoints_root=checkpoints_root,
                        step=step,
                        epoch=epoch,
                        lr_scale=lr_scale,
                        rollback_count=rollback_count,
                        config=config,
                        keep_last=config.checkpoint.keep_last,
                        rank=ctx.rank,
                        logger=log,
                    )
                    if saved_ckpt is not None:
                        last_verified_ckpt = saved_ckpt
                    if ctx.is_distributed:
                        dist.barrier()
                        last_verified_ckpt = _resolve_latest_checkpoint(checkpoints_root, "")

            if not had_batches:
                raise RuntimeError("Dataset yielded zero training batches")
            if step < config.training.max_steps:
                epoch += 1

        if ctx.rank == 0:
            active_telemetry.write_prometheus_file(output_dir / "metrics.prom")

        return TrainingSummary(
            status="ok",
            run_name=config.run.name,
            final_step=step,
            epochs_completed=epoch,
            initial_loss=0.0 if initial_loss is None else initial_loss,
            final_loss=final_loss,
            final_learning_rate=current_lr,
            rollback_count=rollback_count,
            nan_events_total=active_telemetry.nan_events_total,
            latest_checkpoint_dir=None if last_verified_ckpt is None else str(last_verified_ckpt),
            mlflow_log_path=str(output_dir / "mlflow_run.jsonl"),
            prometheus_path=str(output_dir / "metrics.prom"),
            world_size=ctx.world_size,
        )
    finally:
        _cleanup_distributed(ctx)


def _build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `python -m genoformer.train`."""
    parser = argparse.ArgumentParser(
        description="Run Genoformer Phase 1 DDP self-supervised pretraining."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to Phase 1 TOML configuration file (e.g. configs/phase1_base.toml).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional override for training.max_steps.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for run.output_dir.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional override for checkpoint.resume_from.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python -m genoformer.train`."""
    parser = _build_parser()
    args = parser.parse_args(None if argv is None else list(argv))
    logger = StructuredLogger("genoformer.train")
    try:
        config = load_train_config(args.config)
        if args.max_steps is not None:
            config = config.model_copy(
                update={
                    "training": config.training.model_copy(update={"max_steps": args.max_steps})
                }
            )
        if args.output_dir is not None:
            config = config.model_copy(
                update={"run": config.run.model_copy(update={"output_dir": args.output_dir})}
            )
        if args.resume_from is not None:
            config = config.model_copy(
                update={
                    "checkpoint": config.checkpoint.model_copy(
                        update={"resume_from": args.resume_from}
                    )
                }
            )
        summary = run_training(config, logger=logger)
    except Exception as exc:
        logger.error("Phase 1 pretraining failed", error=str(exc))
        return 1

    if int(os.environ.get("RANK", "0")) == 0:
        sys.stdout.write(f"{json.dumps(asdict(summary))}\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
