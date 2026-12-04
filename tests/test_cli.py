"""Unit and CLI integration tests for `genoformer`."""

import json
import subprocess
import sys

from pytest import CaptureFixture
from typer.testing import CliRunner

from genoformer.cli import app, main


def test_cli_help_lists_all_subcommands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command_name in ("tokenize", "train", "predict", "ibd-search", "bench"):
        assert command_name in result.stdout


def test_tokenize_writes_json_to_stdout_and_diagnostics_to_stderr(
    capsys: CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "tokenize",
            "--input",
            "sample_23andme.txt",
            "--output",
            "out.zarr",
            "--vendor",
            "23andme",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()

    stdout_payload = json.loads(captured.out.strip())
    assert stdout_payload["command"] == "tokenize"
    assert stdout_payload["status"] == "ready"
    assert stdout_payload["config"]["vendor"] == "23andme"

    stderr_payload = json.loads(captured.err.strip())
    assert stderr_payload["level"] == "INFO"
    assert stderr_payload["component"] == "genoformer.cli"


def test_subcommands_validate_and_return_zero(capsys: CaptureFixture[str]) -> None:
    cases = [
        ["train", "--config", "configs/phase1.toml", "--gpus", "4"],
        ["predict", "--input", "kit.txt", "--checkpoint", "ckpt.safetensors", "--ibd-search"],
        ["ibd-search", "--query", "kit.txt", "--top-k", "25"],
        ["bench", "--checkpoint", "ckpt.safetensors", "--arm", "lai"],
    ]
    for args in cases:
        assert main(args) == 0
        captured = capsys.readouterr()
        payload = json.loads(captured.out.strip())
        assert payload["command"] == args[0]
        assert json.loads(captured.err.strip())["level"] == "INFO"


def test_invalid_arguments_emit_error_on_stderr_and_exit_nonzero(
    capsys: CaptureFixture[str],
) -> None:
    exit_code = main(["train", "--config", "configs/phase1.toml", "--gpus", "0"])

    assert exit_code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    err_payload = json.loads(captured.err.strip())
    assert err_payload["level"] == "ERROR"


def test_invalid_empty_path_rejected_for_all_commands(capsys: CaptureFixture[str]) -> None:
    for args in (
        ["tokenize", "--input", "   ", "--output", "out.zarr"],
        ["predict", "--input", "   ", "--checkpoint", "ckpt.safetensors"],
        ["ibd-search", "--query", "   "],
        ["bench", "--checkpoint", "   "],
    ):
        assert main(args) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert json.loads(captured.err.strip())["level"] == "ERROR"


def test_python_module_entrypoint_runs_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "genoformer", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "tokenize" in proc.stdout
