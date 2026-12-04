"""Hardening suite: Prometheus alert parity, restore drill, O(L) scaling, and parser fuzzing."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest
import torch
import yaml

from genoformer.model.checkpoints import WEIGHTS_FILENAME, CheckpointIntegrityError, load_checkpoint
from genoformer.ops import (
    DEFAULT_BIOBANK_SEQ_LENGTHS,
    RestoreDrillConfig,
    benchmark_empirical_scaling,
    estimate_analytical_scaling,
    run_restore_drill,
)
from genoformer.telemetry import TrainingTelemetry
from genoformer.tokenizer.parsers import parse_dtc_file, parse_vcf_file
from genoformer.tokenizer.validation import BoundaryLimits, TokenizerValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
ALERTS_PATH = REPO_ROOT / "deploy" / "prometheus" / "alerts.yml"
ARCHITECTURE_PATH = REPO_ROOT / "ARCHITECTURE.md"
RUNBOOK_PATH = REPO_ROOT / "docs" / "runbook.md"

EXPECTED_ALERTS: dict[str, str] = {
    "GenoformerLossNaN": "critical",
    "GpuUtilizationLow": "warning",
    "CrossChipDriftHigh": "high",
    "ImputationRegression": "high",
    "QdrantIndexLatencyHigh": "warning",
}


def test_prometheus_alerts_match_architecture_and_runbook() -> None:
    """All five runbook alerts must be defined in Prometheus rules, ARCHITECTURE.md, and runbook."""
    assert ALERTS_PATH.is_file(), f"Missing Prometheus alert rules at {ALERTS_PATH}"
    parsed = yaml.safe_load(ALERTS_PATH.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    groups = parsed.get("groups")
    assert isinstance(groups, list) and len(groups) >= 1

    rules_by_name: dict[str, dict[str, object]] = {}
    for group in groups:
        assert isinstance(group, dict)
        rules = group.get("rules")
        assert isinstance(rules, list)
        for rule in rules:
            assert isinstance(rule, dict)
            name = rule.get("alert")
            assert isinstance(name, str) and name
            rules_by_name[name] = rule

    arch_text = ARCHITECTURE_PATH.read_text(encoding="utf-8")
    runbook_text = RUNBOOK_PATH.read_text(encoding="utf-8")

    assert set(rules_by_name) == set(EXPECTED_ALERTS)
    for alert_name, expected_severity in EXPECTED_ALERTS.items():
        assert alert_name in arch_text, f"{alert_name} missing from ARCHITECTURE.md"
        assert alert_name in runbook_text, f"{alert_name} missing from docs/runbook.md"

        rule = rules_by_name[alert_name]
        expr = rule.get("expr")
        for_window = rule.get("for")
        labels = rule.get("labels")
        annotations = rule.get("annotations")

        assert isinstance(expr, str) and expr.strip()
        assert isinstance(for_window, str) and for_window.strip()
        assert isinstance(labels, dict)
        assert labels.get("severity") == expected_severity
        assert isinstance(annotations, dict)
        assert isinstance(annotations.get("summary"), str) and annotations["summary"]
        assert isinstance(annotations.get("description"), str) and annotations["description"]


def test_telemetry_prometheus_exposition_emits_alert_gauges() -> None:
    """TrainingTelemetry Prometheus output must expose alert state gauges for training alerts."""
    telemetry = TrainingTelemetry(run_name="hardening-check")
    telemetry.record_step(
        step=1,
        loss=float("nan"),
        mlm_loss=float("nan"),
        contrastive_loss=0.0,
        grad_norm=float("nan"),
        learning_rate=1e-4,
        batch_size=4,
        num_tokens=128,
        step_time_s=0.1,
        gpu_utilization_percent=45.0,
        cross_chip_cosine_similarity=0.91,
    )
    telemetry.record_step(
        step=2,
        loss=float("nan"),
        mlm_loss=float("nan"),
        contrastive_loss=0.0,
        grad_norm=float("nan"),
        learning_rate=1e-4,
        batch_size=4,
        num_tokens=128,
        step_time_s=0.1,
        gpu_utilization_percent=45.0,
        cross_chip_cosine_similarity=0.91,
    )
    prom_text = telemetry.format_prometheus()
    assert 'genoformer_alert_state{alert="GenoformerLossNaN",severity="critical"} 1' in prom_text
    assert 'genoformer_alert_state{alert="CrossChipDriftHigh",severity="high"} 1' in prom_text
    assert "genoformer_loss_nan_consecutive 2" in prom_text
    assert "genoformer_gpu_utilization_percent 45" in prom_text
    assert "genoformer_cross_chip_cosine_similarity 0.91" in prom_text


def test_restore_drill_end_to_end_and_tamper_detection(tmp_path: Path) -> None:
    """Checkpoint restore drill must verify SHA-256, pass chr22 eval, and reject tampering."""
    result = run_restore_drill(
        workspace_dir=tmp_path,
        config=RestoreDrillConfig(n_loci=64, lai_window_size=16, seed=11),
    )
    assert result.passed is True
    assert result.checkpoint_alias == "@champion"
    assert len(result.weights_sha256) == 64
    assert result.n_loci == 64
    assert result.max_dosage_diff <= 1e-5
    assert result.max_prs_diff <= 1e-5
    assert result.ancestry_sum == pytest.approx(1.0, abs=1e-3)
    assert result.lai_interval_count >= 1
    assert result.restored_checkpoint_dir.is_dir()

    weights_file = result.restored_checkpoint_dir / WEIGHTS_FILENAME
    raw_bytes = bytearray(weights_file.read_bytes())
    raw_bytes[-1] ^= 0xFF
    weights_file.write_bytes(bytes(raw_bytes))

    with pytest.raises(CheckpointIntegrityError):
        load_checkpoint(result.restored_checkpoint_dir, verify_sha256=True)


def test_scaling_analytical_and_empirical_linear_bounds() -> None:
    """Both analytical biobank (100k/650k/2M) and empirical backbone passes must scale O(L)."""
    analytical = estimate_analytical_scaling(DEFAULT_BIOBANK_SEQ_LENGTHS)
    assert [p.seq_len for p in analytical.points] == [100_000, 650_000, 2_000_000]
    assert analytical.is_linear_memory is True
    assert analytical.memory_linear_r2 >= 0.99
    assert analytical.memory_per_locus_ratio <= 1.5

    empirical = benchmark_empirical_scaling(
        (512, 1024, 2048),
        d_model=32,
        n_heads=4,
        window_size=64,
        n_local_layers=1,
        n_global_layers=1,
        device="cpu",
    )
    assert [p.seq_len for p in empirical.points] == [512, 1024, 2048]
    assert empirical.is_linear_memory is True
    assert empirical.memory_linear_r2 >= 0.98
    assert empirical.memory_per_locus_ratio <= 2.0
    assert all(p.latency_ms > 0.0 for p in empirical.points)


@pytest.mark.parametrize(
    "payload",
    [
        "# rsid\tchromosome\tposition\tgenotype\nrs1\t1\t100\tA\x00G\n",
        "# rsid\tchromosome\tposition\tgenotype\nrs1\t99\t100\tAG\n",
        "# rsid\tchromosome\tposition\tgenotype\nrs1\tchrUn_gl000\t100\tAG\n",
        "# rsid\tchromosome\tposition\tgenotype\nrs1\t1\t-5\tAG\n",
        "# rsid\tchromosome\tposition\tgenotype\nrs1\t1\t999999999999\tAG\n",
        "# rsid\tchromosome\tposition\tgenotype\nrs1\t1\t100\tZZ\n",
        "# rsid\tchromosome\tposition\tgenotype\nrs1\t1\t100\tA;G\n",
        "# rsid\tchromosome\tposition\tgenotype\nrs1\t1\t100\n",
        "not_a_valid_header_only\n",
    ],
)
def test_adversarial_dtc_inputs_rejected_cleanly(tmp_path: Path, payload: str) -> None:
    """Malformed DTC files must raise TokenizerValidationError without unhandled crashes."""
    bad_file = tmp_path / "bad_dtc.txt"
    bad_file.write_bytes(payload.encode("utf-8"))
    with pytest.raises(TokenizerValidationError):
        parse_dtc_file(bad_file, allowed_root=tmp_path)


@pytest.mark.parametrize(
    "payload",
    [
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n99\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t0/1\n",
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n1\t0\trs1\tA\tG\t.\tPASS\t.\tGT\t0/1\n",
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n1\t100\trs1\tZ\tG\t.\tPASS\t.\tGT\t0/1\n",
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t9/9\n",
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t0/1/2\n",
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t\x00\n",
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\n1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\n",
    ],
)
def test_adversarial_vcf_inputs_rejected_cleanly(tmp_path: Path, payload: str) -> None:
    """Malformed VCF files must raise TokenizerValidationError without unhandled crashes."""
    bad_vcf = tmp_path / "bad.vcf"
    bad_vcf.write_bytes(payload.encode("utf-8"))
    with pytest.raises(TokenizerValidationError):
        parse_vcf_file(bad_vcf, allowed_root=tmp_path)


def test_adversarial_oversized_lines_null_paths_and_gzip_bombs(tmp_path: Path) -> None:
    """Oversized lines, null-byte paths, and gzip bombs must be blocked at the boundary."""
    with pytest.raises(TokenizerValidationError):
        parse_dtc_file(tmp_path / "evil\x00.txt", allowed_root=tmp_path)

    oversized_dtc = tmp_path / "oversized.txt"
    oversized_dtc.write_text(
        "# rsid\tchromosome\tposition\tgenotype\n" + ("A" * 2048) + "\n",
        encoding="utf-8",
    )
    tight_limits = BoundaryLimits(max_line_length=512, max_decompressed_bytes=4096)
    with pytest.raises(TokenizerValidationError, match="maximum length"):
        parse_dtc_file(oversized_dtc, limits=tight_limits, allowed_root=tmp_path)

    bomb_vcf = tmp_path / "bomb.vcf.gz"
    header = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
    repeated_row = "1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t0/1\n"
    with gzip.open(bomb_vcf, "wt", encoding="utf-8") as gz_out:
        gz_out.write(header)
        gz_out.write(repeated_row * 500)

    with pytest.raises(TokenizerValidationError, match="decompressed input exceeds limit"):
        parse_vcf_file(bomb_vcf, limits=tight_limits, allowed_root=tmp_path)

    corrupt_gz = tmp_path / "corrupt.vcf.gz"
    corrupt_gz.write_bytes(b"\x1f\x8b\x08\x00not-a-valid-gzip-payload")
    with pytest.raises(TokenizerValidationError, match="corrupt gzip stream"):
        parse_vcf_file(corrupt_gz, allowed_root=tmp_path)


def test_deterministic_fuzz_corpus_never_crashes_unhandled(tmp_path: Path) -> None:
    """Randomly mutated DTC and VCF payloads must only fail with TokenizerValidationError."""
    gen = torch.Generator().manual_seed(2026)
    alphabet = "ACGTIN0123456789\t,;:|/!@#$%^&*()\x00\xff"
    for idx in range(20):
        length = int(torch.randint(8, 129, (1,), generator=gen).item())
        indices = torch.randint(0, len(alphabet), (length,), generator=gen).tolist()
        raw = "".join(alphabet[i] for i in indices)
        fuzz_path = tmp_path / f"fuzz_{idx}.txt"
        fuzz_path.write_bytes(raw.encode("latin-1"))
        with pytest.raises(TokenizerValidationError):
            parse_dtc_file(fuzz_path, allowed_root=tmp_path)
        with pytest.raises(TokenizerValidationError):
            parse_vcf_file(fuzz_path, allowed_root=tmp_path)
