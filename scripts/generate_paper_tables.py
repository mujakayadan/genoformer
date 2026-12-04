"""Regenerate deterministic Challenge Arm LaTeX tables into paper/generated/."""

from __future__ import annotations

import argparse
from pathlib import Path

from genoformer.bench.ancestry import register_ancestry_arms
from genoformer.bench.common import BenchmarkContext, BenchmarkRunner
from genoformer.bench.ibd_prs import register_ibd_prs_arms
from genoformer.bench.imputation_phasing import register_imputation_phasing_arms
from genoformer.logger import StructuredLogger


def main() -> int:
    """Run all six Challenge Arms on deterministic synthetic cohorts and export LaTeX tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Deterministic evaluation seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/generated"),
        help="Destination directory for generated .tex tables.",
    )
    args = parser.parse_args()

    logger = StructuredLogger("genoformer.paper_tables")
    runner = BenchmarkRunner(logger=logger)
    register_imputation_phasing_arms(runner, logger=logger)
    register_ancestry_arms(runner, logger=logger)
    register_ibd_prs_arms(runner)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = BenchmarkContext(seed=args.seed, latex_dir=args.output_dir)
    report = runner.run_suite(arm="all", context=context)

    for tex_file in args.output_dir.glob("arm_*.tex"):
        content = tex_file.read_text(encoding="utf-8")
        if "super\\_population\\_accuracy" in content and "\\resizebox" not in content:
            content = content.replace(
                "\\begin{tabular}",
                "\\resizebox{\\linewidth}{!}{\\begin{tabular}",
                1,
            ).replace(
                "\\end{tabular}",
                "\\end{tabular}}",
                1,
            )
            tex_file.write_text(content, encoding="utf-8")

    logger.info(
        "Generated Challenge Arm LaTeX tables",
        extra={"output_dir": str(args.output_dir), "arm_count": len(report.arms)},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
