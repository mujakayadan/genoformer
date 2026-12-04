"""Tests for ZarrCohortDataset and ChipMaskCollator (T-006)."""

from __future__ import annotations

import importlib
import io
import json
import sys
from pathlib import Path

import pytest

from genoformer.data import (
    PHASE_IGNORE_INDEX,
    STATE_HET_01,
    STATE_HET_10,
    STATE_HET_UNPHASED,
    STATE_HOM_ALT,
    STATE_HOM_REF,
    STATE_MASK,
    STATE_UNPROBED,
    ChipMaskCollator,
    ZarrCohortDataset,
)
from genoformer.logger import StructuredLogger


@pytest.fixture()
def sample_cohort_dir(tmp_path: Path) -> Path:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    sim_gen = importlib.import_module("scripts.sim.generate")
    cohort_dir = tmp_path / "cohort"
    sim_gen.run_simulation(
        sim_gen.SimulationConfig(
            output_dir=cohort_dir,
            engine="mock",
            chrom="22",
            samples=24,
            loci=40,
            shard_size=10,
            seed=17,
        )
    )
    return cohort_dir


def test_dataset_streams_all_samples_and_logs_to_stderr(sample_cohort_dir: Path) -> None:
    log_stream = io.StringIO()
    logger = StructuredLogger("genoformer.data", stream=log_stream)
    dataset = ZarrCohortDataset(sample_cohort_dir, logger=logger)

    assert len(dataset) == 24
    samples = list(dataset)
    assert len(samples) == 24
    assert len({sample.sample_id for sample in samples}) == 24
    assert all(len(sample.hap0) == 40 for sample in samples)
    assert all(len(sample.global_ancestry) == 3 for sample in samples)

    log_entry = json.loads(log_stream.getvalue().strip())
    assert log_entry["component"] == "genoformer.data"
    assert log_entry["fields"]["shard_count"] == 3


def test_dataset_multi_worker_partitioning_is_disjoint_and_complete(
    sample_cohort_dir: Path,
) -> None:
    dataset = ZarrCohortDataset(sample_cohort_dir)
    all_ids = {s.sample_id for s in dataset}

    worker_sets = [
        [s.sample_id for s in dataset.iter_worker(worker_id=wid, num_workers=4)] for wid in range(4)
    ]
    combined: list[str] = [sid for subset in worker_sets for sid in subset]
    assert len(combined) == len(all_ids)
    assert set(combined) == all_ids


def test_dataset_window_slicing_and_epoch_shuffling(sample_cohort_dir: Path) -> None:
    dataset = ZarrCohortDataset(
        sample_cohort_dir,
        window_size=16,
        window_stride=16,
        shuffle_shards=True,
        seed=5,
    )
    # 40 loci with window_size=16, stride=16 -> 3 windows: [0:16], [16:32], [32:40]
    assert len(dataset) == 24 * 3

    dataset.set_epoch(0)
    epoch0_order = [s.shard_id for s in dataset]
    dataset.set_epoch(1)
    epoch1_order = [s.shard_id for s in dataset]
    assert set(epoch0_order) == set(epoch1_order)
    assert epoch0_order != epoch1_order


def test_dataset_validates_paths_checksums_and_schema(
    sample_cohort_dir: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ZarrCohortDataset("   ")
    with pytest.raises(ValueError, match="null bytes"):
        ZarrCohortDataset("bad\x00path")
    with pytest.raises(FileNotFoundError):
        ZarrCohortDataset(tmp_path / "does_not_exist")
    with pytest.raises(NotImplementedError, match="s3://"):
        ZarrCohortDataset("s3://genoformer-bucket/cohort")

    # Corrupt shard metadata and verify checksum rejection
    meta_path = sample_cohort_dir / "shard_0000.zarr" / "zarr.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["attributes"]["genoformer_zarr_schema"] = "9.9"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        ZarrCohortDataset(sample_cohort_dir, verify_manifest=True)
    with pytest.raises(ValueError, match="schema"):
        ZarrCohortDataset(sample_cohort_dir, verify_manifest=False)


def test_collator_emits_paired_cross_chip_views_and_exact_targets(
    sample_cohort_dir: Path,
) -> None:
    dataset = ZarrCohortDataset(sample_cohort_dir)
    samples = list(dataset)[:8]
    collator = ChipMaskCollator(
        mlm_mask_ratio_range=(0.50, 0.95),
        chips=("23andme_v5", "ancestrydna_v2", "ftdna"),
        contrastive_pairing=True,
        phased_inputs=False,
        seed=99,
    )
    batch = collator(samples)

    assert batch.view_b is not None
    assert len(batch.sample_ids) == 8

    for b_idx, sample in enumerate(samples):
        for view in (batch.view_a, batch.view_b):
            states = view.input_states[b_idx]
            probed = view.probe_mask[b_idx]
            mlm = view.mlm_mask[b_idx]

            n_probed = sum(probed)
            n_masked = sum(mlm)
            assert n_probed > 0
            ratio = n_masked / n_probed
            assert 0.45 <= ratio <= 0.96  # allows integer rounding on ~20 probed loci

            for j in range(len(sample.hap0)):
                if not probed[j]:
                    assert states[j] == STATE_UNPROBED
                    assert mlm[j] is False
                elif mlm[j]:
                    assert states[j] == STATE_MASK
                else:
                    expected_dosage = sample.hap0[j] + sample.hap1[j]
                    if expected_dosage == 0:
                        assert states[j] == STATE_HOM_REF
                    elif expected_dosage == 1:
                        assert states[j] == STATE_HET_UNPHASED
                    else:
                        assert states[j] == STATE_HOM_ALT

                assert batch.target_dosage[b_idx][j] == sample.hap0[j] + sample.hap1[j]
                if sample.hap0[j] == sample.hap1[j]:
                    assert batch.target_phase[b_idx][j] == PHASE_IGNORE_INDEX
                elif sample.hap0[j] == 0:
                    assert batch.target_phase[b_idx][j] == 0
                    assert batch.target_states[b_idx][j] == STATE_HET_01
                else:
                    assert batch.target_phase[b_idx][j] == 1
                    assert batch.target_states[b_idx][j] == STATE_HET_10

        # Ensure view_a and view_b received distinct chip probe masks on the same sample
        assert batch.view_a.probe_mask[b_idx] != batch.view_b.probe_mask[b_idx]


def test_collator_phased_mode_and_fallback_chip_masks(sample_cohort_dir: Path) -> None:
    dataset = ZarrCohortDataset(sample_cohort_dir)
    sample = next(iter(dataset))
    # Strip precomputed chip_masks to exercise deterministic fallback probe masks
    sample_no_masks = type(sample)(
        sample_id=sample.sample_id,
        shard_id=sample.shard_id,
        chromosomes=sample.chromosomes,
        positions_bp=sample.positions_bp,
        positions_cm=sample.positions_cm,
        ref_alleles=sample.ref_alleles,
        alt_alleles=sample.alt_alleles,
        hap0=sample.hap0,
        hap1=sample.hap1,
        lai_hap0=sample.lai_hap0,
        lai_hap1=sample.lai_hap1,
        global_ancestry=sample.global_ancestry,
        chip_masks={},
    )
    collator = ChipMaskCollator(
        mlm_mask_ratio_range=(0.0, 0.0),
        chips=("23andme_v5", "ancestrydna_v2"),
        contrastive_pairing=False,
        phased_inputs=True,
        seed=1,
    )
    batch = collator([sample_no_masks])
    assert batch.view_b is None
    assert all(not flag for flag in batch.view_a.mlm_mask[0])
    assert any(batch.view_a.probe_mask[0])

    # Unmasked het sites in phased_inputs=True must carry STATE_HET_01 or STATE_HET_10
    for j, is_probed in enumerate(batch.view_a.probe_mask[0]):
        if is_probed and sample.hap0[j] != sample.hap1[j]:
            expected = STATE_HET_01 if sample.hap0[j] == 0 else STATE_HET_10
            assert batch.view_a.input_states[0][j] == expected


def test_collator_rejects_invalid_inputs(sample_cohort_dir: Path) -> None:
    with pytest.raises(ValueError, match="mlm_mask_ratio_range"):
        ChipMaskCollator(mlm_mask_ratio_range=(0.8, 0.5))
    with pytest.raises(ValueError, match="at least one vendor chip"):
        ChipMaskCollator(chips=())

    collator = ChipMaskCollator()
    with pytest.raises(ValueError, match="empty batch"):
        collator([])

    dataset = ZarrCohortDataset(sample_cohort_dir)
    samples = list(dataset)[:2]
    mismatched_sample = type(samples[1])(
        sample_id=samples[1].sample_id,
        shard_id=samples[1].shard_id,
        chromosomes=samples[1].chromosomes[:10],
        positions_bp=samples[1].positions_bp[:10],
        positions_cm=samples[1].positions_cm[:10],
        ref_alleles=samples[1].ref_alleles[:10],
        alt_alleles=samples[1].alt_alleles[:10],
        hap0=samples[1].hap0[:10],
        hap1=samples[1].hap1[:10],
        lai_hap0=samples[1].lai_hap0[:10],
        lai_hap1=samples[1].lai_hap1[:10],
        global_ancestry=samples[1].global_ancestry,
        chip_masks={},
    )
    with pytest.raises(ValueError, match="share locus count"):
        collator([samples[0], mismatched_sample])


def test_dataset_and_zarr_v3_error_boundaries(
    sample_cohort_dir: Path,
    tmp_path: Path,
) -> None:
    from genoformer.data.zarr_v3 import ZarrV3Array, ZarrV3Group, verify_cohort_manifest

    with pytest.raises(ValueError, match="window_size"):
        ZarrCohortDataset(sample_cohort_dir, window_size=0)
    with pytest.raises(ValueError, match="window_stride"):
        ZarrCohortDataset(sample_cohort_dir, window_size=8, window_stride=0)

    dataset = ZarrCohortDataset(sample_cohort_dir)
    with pytest.raises(ValueError, match="epoch"):
        dataset.set_epoch(-1)
    with pytest.raises(ValueError, match="num_workers"):
        list(dataset.iter_worker(worker_id=0, num_workers=0))
    with pytest.raises(ValueError, match="worker_id"):
        list(dataset.iter_worker(worker_id=2, num_workers=2))

    # Corrupt a gzip chunk and verify ZarrV3Array raises ValueError cleanly
    hap_arr = ZarrV3Group.open(sample_cohort_dir / "shard_0000.zarr").open_array("haplotypes")
    with pytest.raises(IndexError):
        hap_arr.read_axis0_slice(0, 9999)
    chunk_file = sample_cohort_dir / "shard_0000.zarr" / "haplotypes" / "c" / "0" / "0" / "0"
    chunk_file.write_bytes(b"not-gzip")
    with pytest.raises(ValueError, match="Corrupt gzip"):
        hap_arr.read_axis0_slice(0, 1)

    # Corrupt JSON metadata
    bad_group = tmp_path / "bad_group"
    bad_group.mkdir()
    (bad_group / "zarr.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed Zarr v3 group"):
        ZarrV3Group.open(bad_group)
    with pytest.raises(ValueError, match="Malformed Zarr v3 array"):
        ZarrV3Array.open(bad_group)

    # Path traversal in manifest.json must be rejected
    bad_manifest = sample_cohort_dir / "manifest.json"
    manifest_payload = json.loads(bad_manifest.read_text(encoding="utf-8"))
    manifest_payload["shards"]["shard_0000.zarr"]["files"] = {
        "../outside.txt": {"sha256": "0" * 64, "size_bytes": 1}
    }
    bad_manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="path traversal"):
        verify_cohort_manifest(sample_cohort_dir)
