"""Training telemetry, Prometheus exposition, and MLflow-compatible JSON run logging."""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from genoformer.logger import StructuredLogger

ALERT_LOSS_NAN = "GenoformerLossNaN"
ALERT_GPU_UTIL_LOW = "GpuUtilizationLow"
ALERT_CROSS_CHIP_DRIFT = "CrossChipDriftHigh"


def _format_prom_float(value: float) -> str:
    """Format a float according to the Prometheus text exposition specification."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return f"{value:.6g}"


def _sanitize_mlflow_float(value: float) -> float | None:
    """Return finite floats for strict JSON serialization, mapping non-finite to None."""
    return value if math.isfinite(value) else None


@dataclass(frozen=True, slots=True)
class StepMetrics:
    """Snapshot of training metrics recorded for a single optimizer step."""

    step: int
    loss: float
    mlm_loss: float
    contrastive_loss: float
    grad_norm: float
    learning_rate: float
    samples_per_sec: float
    tokens_per_sec: float
    step_time_s: float
    is_finite: bool
    gpu_utilization_percent: float | None = None
    cross_chip_cosine_similarity: float | None = None
    phase_loss: float | None = None
    ancestry_loss: float | None = None
    embedding_align_loss: float | None = None
    embedding_variance_loss: float | None = None
    timestamp_ms: int = 0


@dataclass(slots=True)
class AlertThresholds:
    """Thresholds controlling Prometheus alert state evaluation."""

    nan_consecutive_steps: int = 2
    gpu_util_min_percent: float = 60.0
    gpu_util_window_s: float = 900.0
    cross_chip_min_cosine: float = 0.95


@dataclass(slots=True)
class TrainingTelemetry:
    """Tracks training dynamics, alert states, Prometheus text metrics, and MLflow JSON logs."""

    run_name: str = "phase1-pretrain"
    experiment_name: str = "genoformer-phase1"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    rank: int = 0
    log_every_steps: int = 10
    run_log_path: Path | None = None
    prometheus_path: Path | None = None
    thresholds: AlertThresholds = field(default_factory=AlertThresholds)
    logger: StructuredLogger = field(
        default_factory=lambda: StructuredLogger("genoformer.telemetry")
    )

    _params: dict[str, str] = field(default_factory=dict, init=False)
    _history: list[StepMetrics] = field(default_factory=list, init=False)
    _last_step: int = field(default=0, init=False)
    _last_loss: float = field(default=0.0, init=False)
    _last_mlm_loss: float = field(default=0.0, init=False)
    _last_contrastive_loss: float = field(default=0.0, init=False)
    _last_grad_norm: float = field(default=0.0, init=False)
    _last_lr: float = field(default=0.0, init=False)
    _last_samples_per_sec: float = field(default=0.0, init=False)
    _last_tokens_per_sec: float = field(default=0.0, init=False)
    _last_gpu_util_percent: float | None = field(default=None, init=False)
    _last_cross_chip_cosine: float | None = field(default=None, init=False)
    _nan_events_total: int = field(default=0, init=False)
    _consecutive_nan_steps: int = field(default=0, init=False)
    _rollback_count: int = field(default=0, init=False)
    _low_gpu_util_duration_s: float = field(default=0.0, init=False)
    _loss_nan_alert_latched: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.log_every_steps < 1:
            raise ValueError("log_every_steps must be >= 1")
        if self.rank < 0:
            raise ValueError("rank must be >= 0")

    def _is_primary(self) -> bool:
        return self.rank == 0

    def _append_mlflow_record(self, record_type: str, payload: dict[str, Any]) -> None:
        """Persist an MLflow-compatible JSON record when run_log_path is configured."""
        if not self._is_primary() or self.run_log_path is None:
            return
        self.run_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "record_type": record_type,
            "experiment_name": self.experiment_name,
            "run_id": self.run_id,
            "run_name": self.run_name,
            "timestamp_ms": int(time.time() * 1000),
            **payload,
        }
        with self.run_log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{json.dumps(entry, allow_nan=False)}\n")

    def log_params(self, params: Mapping[str, object]) -> None:
        """Record run hyperparameters in MLflow-compatible format via StructuredLogger."""
        serialized = {str(k): str(v) for k, v in params.items()}
        self._params.update(serialized)
        if not self._is_primary():
            return
        mlflow_params = [{"key": k, "value": v} for k, v in serialized.items()]
        self.logger.info(
            "mlflow.params",
            run_id=self.run_id,
            run_name=self.run_name,
            experiment_name=self.experiment_name,
            params=mlflow_params,
        )
        self._append_mlflow_record("params", {"params": mlflow_params})

    def record_step(
        self,
        *,
        step: int,
        loss: float,
        mlm_loss: float,
        contrastive_loss: float,
        grad_norm: float,
        learning_rate: float,
        batch_size: int,
        num_tokens: int,
        step_time_s: float,
        gpu_utilization_percent: float | None = None,
        cross_chip_cosine_similarity: float | None = None,
        phase_loss: float | None = None,
        ancestry_loss: float | None = None,
        embedding_align_loss: float | None = None,
        embedding_variance_loss: float | None = None,
    ) -> StepMetrics:
        """Update training metrics, alert states, and emit MLflow JSON telemetry."""
        elapsed = max(step_time_s, 1e-9)
        samples_per_sec = float(batch_size) / elapsed
        tokens_per_sec = float(num_tokens) / elapsed
        ts_ms = int(time.time() * 1000)

        is_finite = math.isfinite(loss) and math.isfinite(grad_norm)
        if not is_finite:
            self._nan_events_total += 1
            self._consecutive_nan_steps += 1
            if self._consecutive_nan_steps >= self.thresholds.nan_consecutive_steps:
                self._loss_nan_alert_latched = True
        else:
            self._consecutive_nan_steps = 0

        if gpu_utilization_percent is not None and math.isfinite(gpu_utilization_percent):
            self._last_gpu_util_percent = float(gpu_utilization_percent)
            if gpu_utilization_percent < self.thresholds.gpu_util_min_percent:
                self._low_gpu_util_duration_s += elapsed
            else:
                self._low_gpu_util_duration_s = 0.0

        if cross_chip_cosine_similarity is not None and math.isfinite(cross_chip_cosine_similarity):
            self._last_cross_chip_cosine = float(cross_chip_cosine_similarity)

        self._last_step = step
        self._last_loss = float(loss)
        self._last_mlm_loss = float(mlm_loss)
        self._last_contrastive_loss = float(contrastive_loss)
        self._last_grad_norm = float(grad_norm)
        self._last_lr = float(learning_rate)
        self._last_samples_per_sec = samples_per_sec
        self._last_tokens_per_sec = tokens_per_sec

        metrics = StepMetrics(
            step=step,
            loss=float(loss),
            mlm_loss=float(mlm_loss),
            contrastive_loss=float(contrastive_loss),
            grad_norm=float(grad_norm),
            learning_rate=float(learning_rate),
            samples_per_sec=samples_per_sec,
            tokens_per_sec=tokens_per_sec,
            step_time_s=elapsed,
            is_finite=is_finite,
            gpu_utilization_percent=self._last_gpu_util_percent,
            cross_chip_cosine_similarity=self._last_cross_chip_cosine,
            phase_loss=None if phase_loss is None else float(phase_loss),
            ancestry_loss=None if ancestry_loss is None else float(ancestry_loss),
            embedding_align_loss=(
                None if embedding_align_loss is None else float(embedding_align_loss)
            ),
            embedding_variance_loss=(
                None if embedding_variance_loss is None else float(embedding_variance_loss)
            ),
            timestamp_ms=ts_ms,
        )
        self._history.append(metrics)

        if self._is_primary() and (not is_finite or step == 1 or step % self.log_every_steps == 0):
            self._emit_step_mlflow(metrics)

        if self._is_primary() and self.prometheus_path is not None:
            self.write_prometheus_file(self.prometheus_path)

        return metrics

    def _emit_step_mlflow(self, metrics: StepMetrics) -> None:
        """Emit one MLflow-compatible metrics batch to StructuredLogger and run log."""
        raw_pairs: list[tuple[str, float | None]] = [
            ("train_loss", _sanitize_mlflow_float(metrics.loss)),
            ("mlm_loss", _sanitize_mlflow_float(metrics.mlm_loss)),
            ("contrastive_loss", _sanitize_mlflow_float(metrics.contrastive_loss)),
            ("grad_norm", _sanitize_mlflow_float(metrics.grad_norm)),
            ("learning_rate", _sanitize_mlflow_float(metrics.learning_rate)),
            ("samples_per_sec", _sanitize_mlflow_float(metrics.samples_per_sec)),
            ("tokens_per_sec", _sanitize_mlflow_float(metrics.tokens_per_sec)),
            ("loss_is_finite", 1.0 if metrics.is_finite else 0.0),
        ]
        if metrics.gpu_utilization_percent is not None:
            raw_pairs.append(
                ("gpu_utilization_percent", _sanitize_mlflow_float(metrics.gpu_utilization_percent))
            )
        if metrics.cross_chip_cosine_similarity is not None:
            raw_pairs.append(
                (
                    "cross_chip_cosine_similarity",
                    _sanitize_mlflow_float(metrics.cross_chip_cosine_similarity),
                )
            )
        for key, value in (
            ("phase_loss", metrics.phase_loss),
            ("ancestry_loss", metrics.ancestry_loss),
            ("embedding_align_loss", metrics.embedding_align_loss),
            ("embedding_variance_loss", metrics.embedding_variance_loss),
        ):
            if value is not None:
                raw_pairs.append((key, _sanitize_mlflow_float(value)))

        mlflow_metrics = [
            {
                "key": key,
                "value": value,
                "timestamp": metrics.timestamp_ms,
                "step": metrics.step,
            }
            for key, value in raw_pairs
            if value is not None
        ]
        self.logger.info(
            "mlflow.metrics",
            run_id=self.run_id,
            step=metrics.step,
            is_finite=metrics.is_finite,
            metrics=mlflow_metrics,
        )
        self._append_mlflow_record("metrics", {"step": metrics.step, "metrics": mlflow_metrics})

    def record_rollback(
        self,
        *,
        from_step: int,
        to_step: int,
        old_lr: float,
        new_lr: float,
        checkpoint_dir: Path | str,
    ) -> None:
        """Record a GenoformerLossNaN rollback event and reset consecutive NaN state."""
        self._rollback_count += 1
        self._loss_nan_alert_latched = True
        self._consecutive_nan_steps = 0
        if self._is_primary():
            self.logger.warning(
                "GenoformerLossNaN rollback triggered",
                alert=ALERT_LOSS_NAN,
                run_id=self.run_id,
                from_step=from_step,
                to_step=to_step,
                old_lr=old_lr,
                new_lr=new_lr,
                rollback_count=self._rollback_count,
                checkpoint_dir=str(checkpoint_dir),
            )
            self._append_mlflow_record(
                "event",
                {
                    "alert": ALERT_LOSS_NAN,
                    "from_step": from_step,
                    "to_step": to_step,
                    "old_lr": old_lr,
                    "new_lr": new_lr,
                    "rollback_count": self._rollback_count,
                },
            )
            if self.prometheus_path is not None:
                self.write_prometheus_file(self.prometheus_path)

    def clear_loss_nan_alert(self) -> None:
        """Clear the latched GenoformerLossNaN alert after stable finite steps."""
        self._loss_nan_alert_latched = False

    def alert_states(self) -> dict[str, bool]:
        """Evaluate current boolean states for the runbook training alerts."""
        loss_nan_active = (
            self._loss_nan_alert_latched
            or self._consecutive_nan_steps >= self.thresholds.nan_consecutive_steps
        )
        gpu_low_active = (
            self._last_gpu_util_percent is not None
            and self._last_gpu_util_percent < self.thresholds.gpu_util_min_percent
            and self._low_gpu_util_duration_s >= self.thresholds.gpu_util_window_s
        )
        drift_high_active = (
            self._last_cross_chip_cosine is not None
            and self._last_cross_chip_cosine < self.thresholds.cross_chip_min_cosine
        )
        return {
            ALERT_LOSS_NAN: loss_nan_active,
            ALERT_GPU_UTIL_LOW: gpu_low_active,
            ALERT_CROSS_CHIP_DRIFT: drift_high_active,
        }

    def format_prometheus(self) -> str:
        """Render current training metrics and alert gauges in Prometheus text format."""
        alerts = self.alert_states()
        lines: list[str] = [
            "# HELP genoformer_train_step Current training optimizer step.",
            "# TYPE genoformer_train_step counter",
            f"genoformer_train_step {self._last_step}",
            "# HELP genoformer_train_loss Latest total training loss.",
            "# TYPE genoformer_train_loss gauge",
            f"genoformer_train_loss {_format_prom_float(self._last_loss)}",
            "# HELP genoformer_mlm_loss Latest masked genotype prediction loss.",
            "# TYPE genoformer_mlm_loss gauge",
            f"genoformer_mlm_loss {_format_prom_float(self._last_mlm_loss)}",
            "# HELP genoformer_contrastive_loss Latest cross-chip contrastive invariance loss.",
            "# TYPE genoformer_contrastive_loss gauge",
            f"genoformer_contrastive_loss {_format_prom_float(self._last_contrastive_loss)}",
            "# HELP genoformer_grad_norm Latest gradient L2 norm.",
            "# TYPE genoformer_grad_norm gauge",
            f"genoformer_grad_norm {_format_prom_float(self._last_grad_norm)}",
            "# HELP genoformer_learning_rate Current optimizer learning rate.",
            "# TYPE genoformer_learning_rate gauge",
            f"genoformer_learning_rate {_format_prom_float(self._last_lr)}",
            "# HELP genoformer_throughput_samples_per_sec Training throughput in samples per second.",
            "# TYPE genoformer_throughput_samples_per_sec gauge",
            f"genoformer_throughput_samples_per_sec {_format_prom_float(self._last_samples_per_sec)}",
            "# HELP genoformer_throughput_tokens_per_sec Training throughput in SNP tokens per second.",
            "# TYPE genoformer_throughput_tokens_per_sec gauge",
            f"genoformer_throughput_tokens_per_sec {_format_prom_float(self._last_tokens_per_sec)}",
            "# HELP genoformer_loss_nan_total Cumulative count of non-finite loss/grad steps.",
            "# TYPE genoformer_loss_nan_total counter",
            f"genoformer_loss_nan_total {self._nan_events_total}",
            "# HELP genoformer_loss_nan_consecutive Consecutive non-finite loss/grad steps.",
            "# TYPE genoformer_loss_nan_consecutive gauge",
            f"genoformer_loss_nan_consecutive {self._consecutive_nan_steps}",
            "# HELP genoformer_nan_rollback_total Total automatic checkpoint rollbacks triggered by non-finite loss.",
            "# TYPE genoformer_nan_rollback_total counter",
            f"genoformer_nan_rollback_total {self._rollback_count}",
        ]

        if self._last_gpu_util_percent is not None:
            lines.extend(
                [
                    "# HELP genoformer_gpu_utilization_percent Observed GPU SM utilization percentage.",
                    "# TYPE genoformer_gpu_utilization_percent gauge",
                    f"genoformer_gpu_utilization_percent {_format_prom_float(self._last_gpu_util_percent)}",
                ]
            )
        if self._last_cross_chip_cosine is not None:
            lines.extend(
                [
                    "# HELP genoformer_cross_chip_cosine_similarity Mean cross-chip representation cosine similarity.",
                    "# TYPE genoformer_cross_chip_cosine_similarity gauge",
                    f"genoformer_cross_chip_cosine_similarity {_format_prom_float(self._last_cross_chip_cosine)}",
                ]
            )

        lines.extend(
            [
                "# HELP genoformer_alert_state Active state (1=firing, 0=ok) for runbook alerts.",
                "# TYPE genoformer_alert_state gauge",
                f'genoformer_alert_state{{alert="{ALERT_LOSS_NAN}",severity="critical"}} {1 if alerts[ALERT_LOSS_NAN] else 0}',
                f'genoformer_alert_state{{alert="{ALERT_GPU_UTIL_LOW}",severity="warning"}} {1 if alerts[ALERT_GPU_UTIL_LOW] else 0}',
                f'genoformer_alert_state{{alert="{ALERT_CROSS_CHIP_DRIFT}",severity="high"}} {1 if alerts[ALERT_CROSS_CHIP_DRIFT] else 0}',
            ]
        )
        return "\n".join(lines) + "\n"

    def write_prometheus_file(self, path: Path) -> None:
        """Atomically write the Prometheus text-exposition metrics file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f"{path.suffix}.tmp")
        tmp_path.write_text(self.format_prometheus(), encoding="utf-8")
        tmp_path.replace(path)

    @property
    def history(self) -> tuple[StepMetrics, ...]:
        """Return recorded step snapshots in chronological order."""
        return tuple(self._history)

    @property
    def rollback_count(self) -> int:
        """Return total NaN-triggered checkpoint rollbacks."""
        return self._rollback_count

    @property
    def nan_events_total(self) -> int:
        """Return cumulative non-finite step count."""
        return self._nan_events_total


def sample_gpu_utilization_percent(device_index: int = 0) -> float | None:
    """Best-effort query of GPU SM utilization percentage without requiring pynvml."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    try:
        util_fn = getattr(torch.cuda, "utilization", None)
        if callable(util_fn):
            return float(util_fn(device_index))
    except Exception:
        return None
    return None
