"""Shared schemas, report exporters, and runner registry for Challenge Arm benchmarks."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from genoformer.logger import StructuredLogger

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
    seed: int = 42
    n_samples: int = Field(default=32, ge=2)
    n_loci: int = Field(default=256, ge=16)
    output_dir: Path | None = None
    latex_dir: Path | None = None
    use_external_baselines: bool = False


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


def export_latex_table(
    rows: Sequence[Mapping[str, object]],
    caption: str,
    label: str,
    path: Path,
    *,
    columns: Sequence[str] | None = None,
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

    col_spec = " ".join("l" if idx == 0 else "r" for idx in range(len(col_names)))
    header = " & ".join(f"\\textbf{{{escape_latex(col)}}}" for col in col_names) + r" \\"

    body_lines: list[str] = []
    for row in rows:
        cells = [escape_latex(row.get(col, "")) for col in col_names]
        body_lines.append(" & ".join(cells) + r" \\")

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{escape_latex(caption)}}}",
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
