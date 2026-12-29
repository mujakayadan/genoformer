"""Shared schemas, report exporters, and runner registry for Challenge Arm benchmarks."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from genoformer.logger import StructuredLogger

if TYPE_CHECKING:
    import torch

    from genoformer.data.loader import CollatedBatch
    from genoformer.train import Phase1PretrainModel

DEFAULT_LATEX_OUTPUT_DIR = Path("paper/generated")

_LABEL_RE = re.compile(r"^[A-Za-z0-9:_-]{1,128}$")
_LATEX_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\\", r"\textbackslash{}"),
    ("&", r"\&"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
)


class _StrictBenchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BenchmarkArmResult(_StrictBenchModel):
    """Structured evaluation result for a single Challenge Arm."""

    arm: str = Field(min_length=1, max_length=64)
    arm_id: str = ""
    passed: bool
    seed: int = 42
    n_samples: int = Field(default=0, ge=0)
    n_loci: int = Field(default=0, ge=0)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    metrics: dict[str, float] = Field(default_factory=dict)
    baselines: dict[str, dict[str, float]] = Field(default_factory=dict)
    stratified_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class BenchmarkSuiteReport(_StrictBenchModel):
    """Aggregated report across one or more Challenge Arm evaluations."""

    suite_version: str = "1.0"
    checkpoint_path: str | None = None
    seed: int = 42
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    passed: bool
    arms: list[BenchmarkArmResult]

    @classmethod
    def from_arms(
        cls,
        arms: Sequence[BenchmarkArmResult],
        *,
        seed: int = 42,
        checkpoint_path: Path | str | None = None,
    ) -> BenchmarkSuiteReport:
        """Build a suite report from evaluated arm results."""
        arm_list = list(arms)
        return cls(
            checkpoint_path=None if checkpoint_path is None else str(checkpoint_path),
            seed=seed,
            passed=bool(arm_list) and all(item.passed for item in arm_list),
            arms=arm_list,
        )


class BenchmarkContext(_StrictBenchModel):
    """Execution context passed to registered Challenge Arm evaluators."""

    checkpoint_path: Path | None = None
    cohort_dir: Path | None = None
    seed: int = 42
    n_samples: int = Field(default=32, ge=2)
    n_loci: int = Field(default=256, ge=16)
    output_dir: Path | None = None
    latex_dir: Path | None = None
    use_external_baselines: bool = False


def load_eval_pretrain_model(
    checkpoint_path: Path,
    device: torch.device,
    logger: StructuredLogger | None = None,
) -> Phase1PretrainModel:
    """Load and verify a safetensors Phase1PretrainModel checkpoint onto device."""
    from genoformer.model.checkpoints import WEIGHTS_FILENAME, load_checkpoint
    from genoformer.model.config import GenoformerModelConfig
    from genoformer.train import Phase1PretrainModel

    ckpt_dir = (
        checkpoint_path.parent
        if checkpoint_path.is_file() and checkpoint_path.name == WEIGHTS_FILENAME
        else checkpoint_path
    )
    loaded = load_checkpoint(
        ckpt_dir,
        device="cpu",
        verify_sha256=True,
        logger=logger,
    )
    raw_config = loaded.metadata.get("config")
    model_config = (
        GenoformerModelConfig.model_validate(raw_config)
        if isinstance(raw_config, Mapping)
        else GenoformerModelConfig()
    )
    proj_weight = loaded.tensors.get("contrastive_proj.3.weight")
    contrastive_dim = int(proj_weight.shape[0]) if proj_weight is not None else 128

    model = Phase1PretrainModel(
        model_config,
        contrastive_dim=contrastive_dim,
        logger=logger,
    )
    incompat = model.load_state_dict(loaded.tensors, strict=False)
    missing_non_optional = [
        k for k in incompat.missing_keys if not k.startswith(("phase_head.", "ancestry_head."))
    ]
    if missing_non_optional or incompat.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint state_dict mismatch: missing={missing_non_optional}, "
            f"unexpected={list(incompat.unexpected_keys)}"
        )
    if "phase_head.weight" in incompat.missing_keys:
        import torch

        torch.nn.init.zeros_(model.phase_head.weight)
        torch.nn.init.zeros_(model.phase_head.bias)
    if "ancestry_head.weight" in incompat.missing_keys:
        import torch

        torch.nn.init.zeros_(model.ancestry_head.weight)
        torch.nn.init.zeros_(model.ancestry_head.bias)
    model.to(device)
    model.eval()
    return model


def select_eval_mini_batch_size(device: torch.device, total_samples: int) -> int:
    """Choose a VRAM-safe evaluation mini-batch size for the target device."""
    if total_samples <= 1:
        return max(1, total_samples)
    if device.type == "cuda":
        import torch

        props = torch.cuda.get_device_properties(device)
        total_gib = float(props.total_memory) / float(1024**3)
        cap = 4 if total_gib < 20.0 else 16
        return min(cap, total_samples)
    return min(8, total_samples)


def load_eval_multi_window_batches(
    cohort_dirs: Sequence[Path],
    *,
    max_individuals: int = 128,
    max_windows_per_chrom: int = 4,
    max_loci: int = 4096,
    seed: int = 42,
    logger: StructuredLogger | None = None,
) -> list[CollatedBatch]:
    """Load evenly spaced non-overlapping windows per individual across one or more cohorts."""
    from genoformer.data.loader import ChipMaskCollator, CohortSample, ZarrCohortDataset

    if not cohort_dirs:
        raise ValueError("cohort_dirs must contain at least one cohort directory")
    if max_individuals < 2:
        raise ValueError("max_individuals must be >= 2")
    if max_windows_per_chrom < 1:
        raise ValueError("max_windows_per_chrom must be >= 1")
    if max_loci < 1:
        raise ValueError("max_loci must be >= 1")

    batches: list[CollatedBatch] = []
    for chrom_idx, cohort_dir in enumerate(cohort_dirs):
        dataset = ZarrCohortDataset(
            cohort_dir,
            verify_manifest=True,
            window_size=max_loci,
            window_stride=max_loci,
            shuffle_shards=False,
            seed=seed,
            logger=logger,
        )
        per_individual: dict[str, list[CohortSample]] = {}
        ordered_ids: list[str] = []
        for sample in dataset.iter_worker(worker_id=0, num_workers=1):
            base_id = sample.sample_id.rsplit(":w", 1)[0]
            if base_id not in per_individual:
                if len(ordered_ids) >= max_individuals:
                    break
                ordered_ids.append(base_id)
                per_individual[base_id] = []
            per_individual[base_id].append(sample)

        selected: list[CohortSample] = []
        for base_id in ordered_ids:
            wins = per_individual[base_id]
            if len(wins) <= max_windows_per_chrom:
                chosen = wins
            else:
                step = float(len(wins) - 1) / float(max(1, max_windows_per_chrom - 1))
                idxs = sorted({round(i * step) for i in range(max_windows_per_chrom)})
                chosen = [wins[i] for i in idxs]
            selected.extend(chosen)

        if not selected:
            raise ValueError(f"No samples found in cohort directory: {cohort_dir}")
        expected_loci = len(selected[0].hap0)
        aligned = [s for s in selected if len(s.hap0) == expected_loci]
        collator = ChipMaskCollator(
            mlm_mask_ratio_range=(0.50, 0.50),
            contrastive_pairing=False,
            seed=seed + chrom_idx,
        )
        batches.append(collator(aligned))

    return batches


def load_eval_cohort_batch(
    cohort_dir: Path,
    max_samples: int = 64,
    max_loci: int = 1024,
    *,
    seed: int = 42,
    logger: StructuredLogger | None = None,
) -> CollatedBatch:
    """Load up to max_samples windows of at most max_loci from a Zarr v3 cohort."""
    from itertools import islice

    from genoformer.data.loader import ChipMaskCollator, ZarrCohortDataset

    if max_samples < 1:
        raise ValueError("max_samples must be >= 1")
    if max_loci < 1:
        raise ValueError("max_loci must be >= 1")

    dataset = ZarrCohortDataset(
        cohort_dir,
        verify_manifest=True,
        window_size=max_loci,
        window_stride=max_loci,
        shuffle_shards=False,
        seed=seed,
        logger=logger,
    )
    raw_samples = list(islice(dataset.iter_worker(worker_id=0, num_workers=1), max_samples))
    if not raw_samples:
        raise ValueError(f"No samples found in cohort directory: {cohort_dir}")

    expected_loci = len(raw_samples[0].hap0)
    aligned_samples = [sample for sample in raw_samples if len(sample.hap0) == expected_loci]
    collator = ChipMaskCollator(
        mlm_mask_ratio_range=(0.50, 0.50),
        contrastive_pairing=False,
        seed=seed,
    )
    return collator(aligned_samples)


@runtime_checkable
class ArmBenchmark(Protocol):
    """Protocol implemented by Challenge Arm benchmark evaluators."""

    arm_name: str

    def run(self, context: BenchmarkContext) -> BenchmarkArmResult:
        """Execute the Challenge Arm and return structured metrics."""
        ...


ArmRunnerFn = Callable[[BenchmarkContext], BenchmarkArmResult]


def validate_output_path(path: Path, *, allowed_root: Path | None = None) -> Path:
    """Validate an output file path against empty inputs, null bytes, and traversal."""
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise ValueError("Output path must be non-empty and free of null bytes")
    if ".." in path.parts:
        raise ValueError(f"Path traversal segment '..' is not allowed: {path}")

    resolved = path.resolve()
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
            raise ValueError(f"Output path {path} escapes allowed root {allowed_root}")
    return resolved


def escape_latex(value: object) -> str:
    """Escape LaTeX special characters in table captions, headers, and cells."""
    text = f"{value:.4f}" if isinstance(value, float) else str(value)
    for old, new in _LATEX_REPLACEMENTS:
        text = text.replace(old, new)
    return text


def export_json_report(
    report: BenchmarkSuiteReport | BenchmarkArmResult,
    path: Path,
    *,
    allowed_root: Path | None = None,
) -> Path:
    """Write a benchmark arm or suite report as formatted JSON after path validation."""
    resolved = validate_output_path(path, allowed_root=allowed_root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(f"{report.model_dump_json(indent=2)}\n", encoding="utf-8")
    return resolved


def _numeric_cell_value(value: object) -> float | None:
    """Return finite float value for numeric table cells, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _column_winners(
    rows: Sequence[Mapping[str, object]],
    higher_is_better: Mapping[str, bool],
) -> set[tuple[int, str]]:
    """Identify (row_idx, col) pairs achieving the best value in each metric column."""
    winners: set[tuple[int, str]] = set()
    for col, maximize in higher_is_better.items():
        scored = [
            (idx, val)
            for idx, row in enumerate(rows)
            if (val := _numeric_cell_value(row.get(col))) is not None
        ]
        if not scored:
            continue
        best = max(v for _, v in scored) if maximize else min(v for _, v in scored)
        for idx, val in scored:
            if abs(val - best) <= 1e-12:
                winners.add((idx, col))
    return winners


def _row_group_winners(
    rows: Sequence[Mapping[str, object]],
    bold_row_groups: Sequence[Sequence[str]],
    *,
    higher_is_better: bool = True,
) -> set[tuple[int, str]]:
    """Identify (row_idx, col) pairs winning across column groups within each row."""
    winners: set[tuple[int, str]] = set()
    for idx, row in enumerate(rows):
        for group in bold_row_groups:
            scored = [
                (col, val)
                for col in group
                if (val := _numeric_cell_value(row.get(col))) is not None
            ]
            if not scored:
                continue
            best = max(v for _, v in scored) if higher_is_better else min(v for _, v in scored)
            for col, val in scored:
                if abs(val - best) <= 1e-12:
                    winners.add((idx, col))
    return winners


def export_latex_table(
    rows: Sequence[Mapping[str, object]],
    caption: str,
    label: str,
    path: Path,
    *,
    columns: Sequence[str] | None = None,
    headers: Mapping[str, str] | None = None,
    higher_is_better: Mapping[str, bool] | None = None,
    bold_row_groups: Sequence[Sequence[str]] | None = None,
    allowed_root: Path | None = None,
) -> Path:
    """Render rows as a clean LaTeX tabular snippet and write it to disk."""
    if not rows:
        raise ValueError("rows must contain at least one entry")
    if not _LABEL_RE.match(label):
        raise ValueError(f"Invalid LaTeX label {label!r}; expected ^[A-Za-z0-9:_-]{{1,128}}$")

    resolved = validate_output_path(path, allowed_root=allowed_root)
    col_names = list(rows[0].keys()) if columns is None else list(columns)
    if not col_names:
        raise ValueError("columns must be non-empty")

    winners: set[tuple[int, str]] = set()
    if higher_is_better:
        winners |= _column_winners(rows, higher_is_better)
    if bold_row_groups:
        winners |= _row_group_winners(rows, bold_row_groups)

    col_spec = " ".join("l" if idx == 0 else "r" for idx in range(len(col_names)))
    header = (
        " & ".join(
            f"\\textbf{{{headers[col]}}}"
            if headers is not None and col in headers
            else f"\\textbf{{{escape_latex(col)}}}"
            for col in col_names
        )
        + r" \\"
    )

    body_lines: list[str] = []
    for idx, row in enumerate(rows):
        cells = []
        for col in col_names:
            text = escape_latex(row.get(col, ""))
            cells.append(f"\\textbf{{{text}}}" if (idx, col) in winners else text)
        body_lines.append(" & ".join(cells) + r" \\")

    caption_tex = escape_latex(caption)
    if (higher_is_better or bold_row_groups) and "higher is better" not in caption.lower():
        caption_tex += (
            r" Best value per metric in \textbf{bold};"
            r" $\uparrow$ higher is better, $\downarrow$ lower is better."
        )

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption_tex}}}",
        f"\\label{{{label}}}",
        r"\small",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\hline",
        header,
        r"\hline",
        *body_lines,
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ]

    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return resolved


class BenchmarkRunner:
    """Registry and orchestrator for Challenge Arm benchmark evaluators."""

    def __init__(self, *, logger: StructuredLogger | None = None) -> None:
        self._logger = logger or StructuredLogger("genoformer.bench")
        self._arms: dict[str, ArmRunnerFn] = {}

    def register(self, arm: str, runner: ArmBenchmark | ArmRunnerFn) -> None:
        """Register a Challenge Arm evaluator under its canonical arm name."""
        if not arm.strip():
            raise ValueError("arm name must be non-empty")
        fn: ArmRunnerFn = runner.run if isinstance(runner, ArmBenchmark) else runner
        self._arms[arm] = fn

    def registered_arms(self) -> tuple[str, ...]:
        """Return registered Challenge Arm names in registration order."""
        return tuple(self._arms.keys())

    def run_arm(
        self,
        arm: str,
        context: BenchmarkContext | None = None,
    ) -> BenchmarkArmResult:
        """Execute a single registered Challenge Arm and log diagnostics to stderr."""
        if arm not in self._arms:
            available = ", ".join(self._arms.keys()) or "(none)"
            raise KeyError(f"Unknown benchmark arm {arm!r}; registered: {available}")

        ctx = BenchmarkContext() if context is None else context
        self._logger.info("Starting challenge arm", arm=arm, seed=ctx.seed)
        start = time.perf_counter()
        result = self._arms[arm](ctx)
        elapsed = time.perf_counter() - start
        if result.duration_seconds == 0.0 and elapsed > 0.0:
            result = result.model_copy(update={"duration_seconds": round(elapsed, 6)})

        self._logger.info(
            "Completed challenge arm",
            arm=result.arm,
            arm_id=result.arm_id,
            passed=result.passed,
            duration_seconds=result.duration_seconds,
            metrics=result.metrics,
        )
        return result

    def run_suite(
        self,
        arm: str = "all",
        context: BenchmarkContext | None = None,
    ) -> BenchmarkSuiteReport:
        """Execute either one arm or all registered Challenge Arms."""
        ctx = BenchmarkContext() if context is None else context
        targets = list(self._arms.keys()) if arm == "all" else [arm]
        if not targets:
            raise ValueError("No benchmark arms are registered")

        results = [self.run_arm(target, ctx) for target in targets]
        report = BenchmarkSuiteReport.from_arms(
            results,
            seed=ctx.seed,
            checkpoint_path=ctx.checkpoint_path,
        )
        self._logger.info(
            "Benchmark suite finished",
            arm_count=len(report.arms),
            passed=report.passed,
        )
        return report
