"""Tests for ZarrCohortDataset and ChipMaskCollator (T-006)."""

from __future__ import annotations

import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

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
    verify_cohort_manifest,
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


def test_dataset_reads_native_zarr_v3_written_shard(tmp_path: Path) -> None:
    shard_dir = tmp_path / "native_shard.zarr"
    root = zarr.open_group(shard_dir, mode="w", zarr_format=3)
    root.attrs["genoformer_zarr_schema"] = "1.0"
    root.attrs["shard_id"] = "native_0000"

    n_samples, n_loci, n_pops = 6, 20, 3
    rng = np.random.default_rng(123)
    haps = rng.integers(0, 2, size=(n_samples, n_loci, 2), dtype=np.uint8)
    lais = rng.integers(0, n_pops, size=(n_samples, n_loci, 2), dtype=np.uint8)
    ga = np.full((n_samples, n_pops), 1.0 / n_pops, dtype=np.float32)

    root.create_array("haplotypes", data=haps, chunks=(3, 10, 2))
    root.create_array("lai_tracts", data=lais, chunks=(3, 10, 2))
    root.create_array("global_ancestry", data=ga, chunks=(3, n_pops))
    root.create_array("chromosomes", data=np.full(n_loci, 22, dtype=np.uint8), chunks=(10,))
    root.create_array(
        "positions_bp",
        data=np.arange(16_000_000, 16_000_000 + n_loci * 1000, 1000, dtype=np.int64),
        chunks=(10,),
    )
    root.create_array(
        "positions_cm", data=np.linspace(0.0, 2.0, n_loci, dtype=np.float32), chunks=(10,)
    )
    root.create_array("ref_alleles", data=np.full(n_loci, ord("A"), dtype=np.uint8), chunks=(10,))
    root.create_array("alt_alleles", data=np.full(n_loci, ord("G"), dtype=np.uint8), chunks=(10,))

    dataset = ZarrCohortDataset(shard_dir)
    assert len(dataset) == n_samples
    loaded = list(dataset)
    assert len(loaded) == n_samples
    assert np.array_equal(loaded[0].hap0, haps[0, :, 0])
    assert np.array_equal(loaded[0].hap1, haps[0, :, 1])

    collator = ChipMaskCollator(seed=7)
    batch = collator(loaded)
    assert batch.view_b is not None
    assert batch.target_dosage.shape == (n_samples, n_loci)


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
    with pytest.raises(ValueError, match="Failed to open Zarr v3 group"):
        ZarrCohortDataset("s3://genoformer-bucket/does-not-exist")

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

            n_probed = int(np.sum(probed))
            n_masked = int(np.sum(mlm))
            assert n_probed > 0
            ratio = n_masked / n_probed
            assert 0.45 <= ratio <= 0.96

            for j in range(len(sample.hap0)):
                if not probed[j]:
                    assert states[j] == STATE_UNPROBED
                    assert not mlm[j]
                elif mlm[j]:
                    assert states[j] == STATE_MASK
                else:
                    expected_dosage = int(sample.hap0[j]) + int(sample.hap1[j])
                    if expected_dosage == 0:
                        assert states[j] == STATE_HOM_REF
                    elif expected_dosage == 1:
                        assert states[j] == STATE_HET_UNPHASED
                    else:
                        assert states[j] == STATE_HOM_ALT

                assert batch.target_dosage[b_idx, j] == int(sample.hap0[j]) + int(sample.hap1[j])
                if sample.hap0[j] == sample.hap1[j]:
                    assert batch.target_phase[b_idx, j] == PHASE_IGNORE_INDEX
                elif sample.hap0[j] == 0:
                    assert batch.target_phase[b_idx, j] == 0
                    assert batch.target_states[b_idx, j] == STATE_HET_01
                else:
                    assert batch.target_phase[b_idx, j] == 1
                    assert batch.target_states[b_idx, j] == STATE_HET_10

        assert not np.array_equal(batch.view_a.probe_mask[b_idx], batch.view_b.probe_mask[b_idx])


def test_collator_phased_mode_and_fallback_chip_masks(sample_cohort_dir: Path) -> None:
    dataset = ZarrCohortDataset(sample_cohort_dir)
    sample = next(iter(dataset))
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
    assert not bool(np.any(batch.view_a.mlm_mask[0]))
    assert bool(np.any(batch.view_a.probe_mask[0]))

    for j, is_probed in enumerate(batch.view_a.probe_mask[0]):
        if is_probed and sample.hap0[j] != sample.hap1[j]:
            expected = STATE_HET_01 if sample.hap0[j] == 0 else STATE_HET_10
            assert batch.view_a.input_states[0, j] == expected


def test_collator_and_manifest_error_boundaries(
    sample_cohort_dir: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="mlm_mask_ratio_range"):
        ChipMaskCollator(mlm_mask_ratio_range=(0.8, 0.5))
    with pytest.raises(ValueError, match="at least one vendor chip"):
        ChipMaskCollator(chips=())

    collator = ChipMaskCollator()
    with pytest.raises(ValueError, match="empty batch"):
        collator([])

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

    # Shard-level traversal in manifest.json must be rejected
    bad_manifest = sample_cohort_dir / "manifest.json"
    payload = json.loads(bad_manifest.read_text(encoding="utf-8"))
    payload["shards"] = {"../outside_shard": {"files": {}}}
    bad_manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="shard path traversal"):
        verify_cohort_manifest(sample_cohort_dir)

    # File-level traversal in manifest.json must also be rejected
    payload["shards"] = {
        "shard_0000.zarr": {"files": {"../outside.txt": {"sha256": "0" * 64, "size_bytes": 1}}}
    }
    bad_manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="path traversal"):
        verify_cohort_manifest(sample_cohort_dir)

    # Corrupt JSON metadata
    bad_group = tmp_path / "bad_group"
    bad_group.mkdir()
    (bad_group / "zarr.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to open Zarr v3 group"):
        ZarrCohortDataset(bad_group)
