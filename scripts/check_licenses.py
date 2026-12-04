"""Audit runtime Python dependencies for strong-copyleft (GPL/AGPL) licenses."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

from packaging.markers import Marker

from genoformer.logger import StructuredLogger

# Forbidden GPL simulation tools that must remain isolated outside pyproject.toml (ADR-0003).
FORBIDDEN_PACKAGES: frozenset[str] = frozenset({"msprime", "stdpopsim"})

# Matches strong-copyleft identifiers without false-matching weak-copyleft LGPL.
_STRONG_COPYLEFT_RE = re.compile(
    r"(?<![A-Za-z])(?:A?GPL(?:v?[123](?:\.\d+)?(?:-(?:only|or-later|\+))?)?"
    r"|GNU\s+(?:Affero\s+)?General\s+Public\s+License"
    r"|SSPL(?:-\d+(?:\.\d+)?)?)(?![A-Za-z])",
    re.IGNORECASE,
)

_REQ_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


@dataclass(frozen=True)
class ExportedRequirement:
    """One pinned package entry emitted by `uv export`."""

    name: str
    version: str
    marker: str | None = None


@dataclass(frozen=True)
class PackageLicenseReport:
    """Extracted license metadata and verdict for one runtime package."""

    name: str
    version: str
    license_expression: str | None
    license_field: str | None
    classifiers: tuple[str, ...]
    strong_copyleft: bool
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class AuditResult:
    """Complete license audit outcome serialized to stdout."""

    status: str
    checked_count: int
    skipped_marker_count: int
    forbidden_dependencies: tuple[str, ...]
    missing_packages: tuple[str, ...]
    violations: tuple[PackageLicenseReport, ...]
    packages: tuple[PackageLicenseReport, ...]


def normalize_package_name(name: str) -> str:
    """Normalize a Python distribution name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def extract_requirement_name(spec: str) -> str | None:
    """Extract and normalize the distribution name from a PEP 508 requirement string."""
    match = _REQ_NAME_RE.match(spec.strip())
    if match is None:
        return None
    return normalize_package_name(match.group(1))


def find_forbidden_pyproject_deps(
    pyproject_path: Path,
    *,
    forbidden: frozenset[str] = FORBIDDEN_PACKAGES,
) -> list[str]:
    """Return any forbidden package names declared in core or optional dependencies."""
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"pyproject.toml not found at {pyproject_path}")

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project")
    if not isinstance(project, dict):
        return []

    found: list[str] = []
    specs: list[object] = []

    deps = project.get("dependencies")
    if isinstance(deps, list):
        specs.extend(deps)

    optional_deps = project.get("optional-dependencies")
    if isinstance(optional_deps, dict):
        for group_specs in optional_deps.values():
            if isinstance(group_specs, list):
                specs.extend(group_specs)

    for raw_spec in specs:
        if not isinstance(raw_spec, str):
            continue
        pkg_name = extract_requirement_name(raw_spec)
        if pkg_name is not None and pkg_name in forbidden and pkg_name not in found:
            found.append(pkg_name)

    return sorted(found)


def parse_uv_export(export_text: str) -> list[ExportedRequirement]:
    """Parse pinned `name==version` entries from `uv export --no-hashes` output."""
    requirements: list[ExportedRequirement] = []
    for raw_line in export_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        req_part, _, marker_part = line.partition(";")
        req_part = req_part.strip()
        marker = marker_part.strip() or None
        if "==" not in req_part:
            continue
        name_part, _, version_part = req_part.partition("==")
        # Strip optional extras like `pkg[extra]==1.0`.
        base_name = name_part.split("[", maxsplit=1)[0].strip()
        if not base_name or not version_part.strip():
            continue
        requirements.append(
            ExportedRequirement(
                name=normalize_package_name(base_name),
                version=version_part.strip(),
                marker=marker,
            )
        )
    return requirements


def _has_strong_copyleft_expression(expr: str) -> tuple[bool, list[str]]:
    """Evaluate a PEP 639 License-Expression, honoring disjunctive `OR` choices."""
    branches = re.split(r"\s+OR\s+", expr)
    if len(branches) > 1:
        # Dual-licensed `A OR B` is acceptable if at least one branch avoids strong copyleft.
        branch_matches = [_STRONG_COPYLEFT_RE.findall(branch) for branch in branches]
        if any(not matches for matches in branch_matches):
            return False, []
        flattened = [term for matches in branch_matches for term in matches]
        return True, flattened

    matches = _STRONG_COPYLEFT_RE.findall(expr)
    return bool(matches), matches


def detect_strong_copyleft(
    *,
    license_expression: str | None,
    license_field: str | None,
    classifiers: Sequence[str],
) -> tuple[bool, tuple[str, ...]]:
    """Return `(is_strong_copyleft, matched_terms)` from distribution metadata fields."""
    matched: list[str] = []

    if license_expression:
        flagged, expr_terms = _has_strong_copyleft_expression(license_expression)
        if flagged:
            matched.extend(expr_terms)

    if license_field:
        matched.extend(_STRONG_COPYLEFT_RE.findall(license_field))

    for classifier in classifiers:
        if "license" in classifier.lower():
            matched.extend(_STRONG_COPYLEFT_RE.findall(classifier))

    deduped = tuple(dict.fromkeys(matched))
    return bool(deduped), deduped


def inspect_installed_distribution(
    package_name: str,
) -> PackageLicenseReport | None:
    """Read license metadata for an installed distribution via `importlib.metadata`."""
    try:
        dist = metadata.distribution(package_name)
    except metadata.PackageNotFoundError:
        return None

    meta = dist.metadata
    license_expression = meta.get("License-Expression")
    license_field = meta.get("License")
    classifiers = tuple(c for c in meta.get_all("Classifier", []) if c.startswith("License ::"))
    strong_copyleft, matched_terms = detect_strong_copyleft(
        license_expression=license_expression,
        license_field=license_field,
        classifiers=classifiers,
    )
    return PackageLicenseReport(
        name=normalize_package_name(meta["Name"]),
        version=dist.version,
        license_expression=license_expression,
        license_field=license_field,
        classifiers=classifiers,
        strong_copyleft=strong_copyleft,
        matched_terms=matched_terms,
    )


def run_uv_export(project_dir: Path, *, all_extras: bool = False) -> str:
    """Export the locked runtime dependency graph using `uv export`."""
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("`uv` executable not found on PATH")

    cmd = [
        uv_bin,
        "--directory",
        str(project_dir),
        "export",
        "--locked",
        "--no-dev",
        "--no-hashes",
        "--no-emit-project",
    ]
    if all_extras:
        cmd.append("--all-extras")

    # Executable resolved via shutil.which and arguments are fixed flags without shell=True.
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0:
        raise RuntimeError(f"uv export failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def audit_runtime_licenses(
    project_dir: Path,
    *,
    all_extras: bool = False,
    export_text: str | None = None,
    inspector: Callable[[str], PackageLicenseReport | None] = inspect_installed_distribution,
    logger: StructuredLogger | None = None,
) -> AuditResult:
    """Audit pyproject.toml and the exported runtime dependency graph for copyleft licenses."""
    log = logger or StructuredLogger("genoformer.license_audit")
    pyproject_path = project_dir / "pyproject.toml"
    forbidden = tuple(find_forbidden_pyproject_deps(pyproject_path))
    if forbidden:
        log.error("Forbidden copyleft packages found in pyproject.toml", packages=list(forbidden))

    raw_export = (
        export_text
        if export_text is not None
        else run_uv_export(project_dir, all_extras=all_extras)
    )
    requirements = parse_uv_export(raw_export)

    packages: list[PackageLicenseReport] = []
    violations: list[PackageLicenseReport] = []
    missing_packages: list[str] = []
    skipped_markers = 0

    for req in requirements:
        if req.marker is not None and not Marker(req.marker).evaluate():
            skipped_markers += 1
            continue

        report = inspector(req.name)
        if report is None:
            missing_packages.append(req.name)
            log.error("Runtime package missing from environment", package=req.name)
            continue

        packages.append(report)
        if req.name in FORBIDDEN_PACKAGES or report.strong_copyleft:
            violations.append(report)
            log.error(
                "Strong-copyleft dependency detected",
                package=report.name,
                version=report.version,
                matched_terms=list(report.matched_terms),
            )
        elif not report.license_expression and not report.license_field and not report.classifiers:
            log.warning(
                "Package lacks license metadata", package=report.name, version=report.version
            )

    failed = bool(forbidden or violations or missing_packages)
    status = "failed" if failed else "ok"
    log.info(
        "License audit completed",
        status=status,
        checked_count=len(packages),
        skipped_marker_count=skipped_markers,
        violation_count=len(violations),
    )

    return AuditResult(
        status=status,
        checked_count=len(packages),
        skipped_marker_count=skipped_markers,
        forbidden_dependencies=forbidden,
        missing_packages=tuple(sorted(missing_packages)),
        violations=tuple(violations),
        packages=tuple(packages),
    )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify runtime dependencies contain zero strong-copyleft (GPL/AGPL) packages."
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing pyproject.toml and uv.lock.",
    )
    parser.add_argument(
        "--all-extras",
        action="store_true",
        help="Include optional extras (such as train/gpu) when exporting dependencies.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the CI license audit script."""
    args = _parse_args(argv)
    logger = StructuredLogger("genoformer.license_audit")
    try:
        result = audit_runtime_licenses(
            args.project_dir.resolve(),
            all_extras=args.all_extras,
            logger=logger,
        )
    except Exception as exc:
        logger.error("License audit aborted", error=str(exc))
        return 2

    payload = asdict(result)
    sys.stdout.write(f"{json.dumps(payload)}\n")
    sys.stdout.flush()
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
