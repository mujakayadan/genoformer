"""Unit and integration tests for `scripts/check_licenses.py`."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path
from types import ModuleType

import pytest

from genoformer.logger import StructuredLogger

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_licenses.py"


def _load_audit_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_licenses", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_detect_strong_copyleft_flags_gpl_and_agpl() -> None:
    mod = _load_audit_module()

    for expr in ("GPL-3.0-or-later", "GPL-2.0-only", "AGPL-3.0", "MIT AND GPL-3.0-only"):
        flagged, terms = mod.detect_strong_copyleft(
            license_expression=expr,
            license_field=None,
            classifiers=(),
        )
        assert flagged is True
        assert terms

    flagged_cls, terms_cls = mod.detect_strong_copyleft(
        license_expression=None,
        license_field=None,
        classifiers=("License :: OSI Approved :: GNU General Public License v3 (GPLv3)",),
    )
    assert flagged_cls is True
    assert terms_cls


def test_detect_strong_copyleft_allows_permissive_lgpl_and_or_dual() -> None:
    mod = _load_audit_module()

    for expr in ("MIT", "Apache-2.0", "BSD-3-Clause", "LGPL-2.1-or-later", "MIT OR GPL-3.0-only"):
        flagged, terms = mod.detect_strong_copyleft(
            license_expression=expr,
            license_field=None,
            classifiers=(),
        )
        assert flagged is False
        assert terms == ()


def test_find_forbidden_pyproject_deps_rejects_msprime_and_stdpopsim(tmp_path: Path) -> None:
    mod = _load_audit_module()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[project]
name = "example"
version = "0.1.0"
dependencies = ["polars>=2.2.0", "msprime>=1.4.5"]

[project.optional-dependencies]
sim = ["stdpopsim>=0.3.0"]
""",
        encoding="utf-8",
    )

    forbidden = mod.find_forbidden_pyproject_deps(pyproject)
    assert forbidden == ["msprime", "stdpopsim"]


def test_audit_runtime_licenses_rejects_gpl_package_in_graph(tmp_path: Path) -> None:
    mod = _load_audit_module()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[project]
name = "example"
version = "0.1.0"
dependencies = ["polars>=2.2.0"]
""",
        encoding="utf-8",
    )

    fake_export = "polars==2.2.0\ngpl-widget==1.0.0\n"
    reports = {
        "polars": mod.PackageLicenseReport(
            name="polars",
            version="2.2.0",
            license_expression="MIT",
            license_field=None,
            classifiers=(),
            strong_copyleft=False,
            matched_terms=(),
        ),
        "gpl-widget": mod.PackageLicenseReport(
            name="gpl-widget",
            version="1.0.0",
            license_expression="GPL-3.0-or-later",
            license_field=None,
            classifiers=(),
            strong_copyleft=True,
            matched_terms=("GPL-3.0-or-later",),
        ),
    }

    buffer = StringIO()
    logger = StructuredLogger("genoformer.test", stream=buffer)
    result = mod.audit_runtime_licenses(
        tmp_path,
        export_text=fake_export,
        inspector=reports.get,
        logger=logger,
    )

    assert result.status == "failed"
    assert len(result.violations) == 1
    assert result.violations[0].name == "gpl-widget"
    assert "Strong-copyleft dependency detected" in buffer.getvalue()


def test_audit_runtime_licenses_skips_non_matching_platform_markers(tmp_path: Path) -> None:
    mod = _load_audit_module()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "example"\nversion = "0.1.0"\ndependencies = ["polars>=2.2.0"]\n',
        encoding="utf-8",
    )

    impossible_marker = "sys_platform == 'nonexistent-os'"
    fake_export = f"polars==2.2.0\nplatform-only==1.0.0 ; {impossible_marker}\n"

    def _inspect(name: str) -> object:
        if name == "polars":
            return mod.PackageLicenseReport(
                name="polars",
                version="2.2.0",
                license_expression="MIT",
                license_field=None,
                classifiers=(),
                strong_copyleft=False,
                matched_terms=(),
            )
        pytest.fail(f"Marker-excluded package {name} should not be inspected")

    result = mod.audit_runtime_licenses(
        tmp_path,
        export_text=fake_export,
        inspector=_inspect,
        logger=StructuredLogger("genoformer.test", stream=StringIO()),
    )

    assert result.status == "ok"
    assert result.checked_count == 1
    assert result.skipped_marker_count == 1


def test_repo_license_audit_cli_succeeds_on_current_project() -> None:
    # Invokes the repository's own script path with fixed arguments.
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT_PATH), "--project-dir", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert payload["status"] == "ok"
    assert payload["forbidden_dependencies"] == []
    assert payload["missing_packages"] == []
    assert payload["violations"] == []
    assert payload["checked_count"] > 0

    stderr_lines = [json.loads(line) for line in proc.stderr.strip().splitlines() if line.strip()]
    assert any(entry["component"] == "genoformer.license_audit" for entry in stderr_lines)
