"""Zarr v3 streaming cohort dataset and dynamic chip-dropout collator."""

from __future__ import annotations

import hashlib
import random
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr
from numpy.typing import NDArray

from genoformer.data.tokens import (
    PHASE_IGNORE_INDEX,
    STATE_HET_01,
    STATE_HET_10,
    STATE_HET_UNPHASED,
    STATE_HOM_ALT,
    STATE_HOM_REF,
    STATE_MASK,
    STATE_UNPROBED,
    VENDOR_CHIPS,
    VendorChip,
)
from genoformer.data.zarr_v3 import (
    is_remote_uri,
    open_cohort_shard,
    open_zarr_array,
    read_group_subarray,
    verify_cohort_manifest,
)
from genoformer.logger import StructuredLogger


def _validate_source_entry(raw_path: Path | str) -> Path | str:
    """Validate a local path or remote URI at the dataset boundary."""
    text = str(raw_path)
    if not text.strip() or "\x00" in text:
        raise ValueError("Dataset path must be non-empty and free of null bytes")
    if is_remote_uri(raw_path):
        return text
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Cohort or shard path does not exist: {path}")
    return path


def _torch_worker_info() -> tuple[int, int]:
    """Return (worker_id, num_workers) when running inside PyTorch DataLoader workers."""
    torch_data = sys.modules.get("torch.utils.data")
    if torch_data is not None:
        get_info = getattr(torch_data, "get_worker_info", None)
        if callable(get_info):
            info = get_info()
            if info is not None:
                return int(info.id), int(info.num_workers)
    return 0, 1


@dataclass(frozen=True, slots=True)
class CohortSample:
    """Single diploid individual (or genomic window) streamed from a Zarr v3 shard."""

    sample_id: str
    shard_id: str
    chromosomes: NDArray[np.uint8]
    positions_bp: NDArray[np.int64]
    positions_cm: NDArray[np.float32]
    ref_alleles: NDArray[np.uint8]
    alt_alleles: NDArray[np.uint8]
    hap0: NDArray[np.uint8]
    hap1: NDArray[np.uint8]
    lai_hap0: NDArray[np.uint8]
    lai_hap1: NDArray[np.uint8]
    global_ancestry: NDArray[np.float32]
    chip_masks: dict[str, NDArray[np.bool_]]


@dataclass(frozen=True, slots=True)
class MaskedView:
    """One masked vendor-chip view emitted by ChipMaskCollator."""

    chip_name: str
    input_states: NDArray[np.int64]
    probe_mask: NDArray[np.bool_]
    mlm_mask: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class CollatedBatch:
    """Training batch containing paired cross-chip views and exact ground-truth targets."""

    sample_ids: list[str]
    view_a: MaskedView
    view_b: MaskedView | None
    chromosomes: NDArray[np.uint8]
    positions_bp: NDArray[np.int64]
    positions_cm: NDArray[np.float32]
    ref_alleles: NDArray[np.uint8]
    alt_alleles: NDArray[np.uint8]
    target_dosage: NDArray[np.int64]
    target_phase: NDArray[np.int64]
    target_states: NDArray[np.int64]
    lai_tracts: NDArray[np.int64]
    global_ancestry: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class _ShardMeta:
    """Validated metadata for one Zarr v3 cohort shard."""

    location: Path | str
    shard_id: str
    n_samples: int
    n_loci: int
    n_pops: int


class ZarrCohortDataset:
    """Multi-worker streaming dataset over `genoformer_zarr_schema = "1.0"` Zarr v3 shards."""

    def __init__(
        self,
        source: Path | str | Sequence[Path | str],
        *,
        verify_manifest: bool = True,
        storage_options: Mapping[str, object] | None = None,
        window_size: int | None = None,
        window_stride: int | None = None,
        shuffle_shards: bool = False,
        seed: int = 42,
        logger: StructuredLogger | None = None,
    ) -> None:
        if window_size is not None and window_size < 1:
            raise ValueError("window_size must be >= 1 when set")
        if window_stride is not None and window_stride < 1:
            raise ValueError("window_stride must be >= 1 when set")

        self.window_size = window_size
        self.window_stride = window_size if window_stride is None else window_stride
        self.shuffle_shards = shuffle_shards
        self.seed = seed
        self._storage_options = None if storage_options is None else dict(storage_options)
        self._epoch = 0
        self._logger = StructuredLogger("genoformer.data") if logger is None else logger

        self._shards = self._discover_shards(source, verify_manifest=verify_manifest)
        if not self._shards:
            raise ValueError("No valid Zarr v3 cohort shards found")
        self._logger.info(
            "Initialized ZarrCohortDataset",
            shard_count=len(self._shards),
            total_samples=sum(s.n_samples for s in self._shards),
        )

    def _discover_shards(
        self,
        source: Path | str | Sequence[Path | str],
        *,
        verify_manifest: bool,
    ) -> list[_ShardMeta]:
        raw_sources = [source] if isinstance(source, (Path, str)) else list(source)
        if not raw_sources:
            raise ValueError("Dataset source list must not be empty")

        shard_locations: list[Path | str] = []
        for entry in raw_sources:
            validated = _validate_source_entry(entry)
            if isinstance(validated, str) or (validated / "zarr.json").is_file():
                shard_locations.append(validated)
            elif validated.is_dir():
                if verify_manifest and (validated / "manifest.json").is_file():
                    verify_cohort_manifest(validated)
                found = sorted(
                    p for p in validated.iterdir() if p.is_dir() and p.name.endswith(".zarr")
                )
                shard_locations.extend(found)
            else:
                raise ValueError(
                    f"Path is neither a Zarr shard nor a cohort directory: {validated}"
                )

        shards: list[_ShardMeta] = []
        for location in shard_locations:
            group = open_cohort_shard(location, storage_options=self._storage_options)
            hap_arr = open_zarr_array(group, "haplotypes")
            if hap_arr.ndim != 3 or hap_arr.shape[2] != 2:
                raise ValueError(
                    f"Shard {location} haplotypes must have shape (N, L, 2), got {hap_arr.shape}"
                )
            n_samples, n_loci, _ = hap_arr.shape
            lai_arr = open_zarr_array(group, "lai_tracts")
            if lai_arr.shape != (n_samples, n_loci, 2):
                raise ValueError(
                    f"Shard {location} lai_tracts shape {lai_arr.shape} != {(n_samples, n_loci, 2)}"
                )
            for vec_name in (
                "chromosomes",
                "positions_bp",
                "positions_cm",
                "ref_alleles",
                "alt_alleles",
            ):
                vec_arr = open_zarr_array(group, vec_name)
                if vec_arr.shape != (n_loci,):
                    raise ValueError(
                        f"Shard {location} {vec_name} shape {vec_arr.shape} != {(n_loci,)}"
                    )
            ga_arr = open_zarr_array(group, "global_ancestry")
            if ga_arr.ndim != 2 or ga_arr.shape[0] != n_samples:
                raise ValueError(
                    f"Shard {location} global_ancestry must have shape ({n_samples}, K), got {ga_arr.shape}"
                )
            n_pops = ga_arr.shape[1]
            default_id = (
                location.rsplit("/", 1)[-1].removesuffix(".zarr")
                if isinstance(location, str)
                else location.stem
            )
            shard_id = str(group.attrs.get("shard_id", default_id))
            shards.append(
                _ShardMeta(
                    location=location,
                    shard_id=shard_id,
                    n_samples=int(n_samples),
                    n_loci=int(n_loci),
                    n_pops=int(n_pops),
                )
            )
        return shards

    def set_epoch(self, epoch: int) -> None:
        """Update the epoch counter for deterministic shard shuffling."""
        if epoch < 0:
            raise ValueError("epoch must be >= 0")
        self._epoch = epoch

    def _window_slices(self, n_loci: int) -> list[tuple[int, int]]:
        """Compute [start, end) locus slices for a shard."""
        if self.window_size is None or self.window_size >= n_loci:
            return [(0, n_loci)]
        stride = self.window_size if self.window_stride is None else self.window_stride
        slices: list[tuple[int, int]] = []
        pos = 0
        while pos < n_loci:
            end = min(n_loci, pos + self.window_size)
            slices.append((pos, end))
            if end == n_loci:
                break
            pos += stride
        return slices

    def __len__(self) -> int:
        """Return total number of yielded sample windows across all shards."""
        total = 0
        for shard in self._shards:
            total += shard.n_samples * len(self._window_slices(shard.n_loci))
        return total

    def iter_worker(
        self,
        worker_id: int = 0,
        num_workers: int = 1,
        *,
        row_chunk_size: int = 32,
    ) -> Iterator[CohortSample]:
        """Stream samples partitioned deterministically for a single worker."""
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        if worker_id < 0 or worker_id >= num_workers:
            raise ValueError(f"worker_id {worker_id} out of range [0, {num_workers})")
        if row_chunk_size < 1:
            raise ValueError("row_chunk_size must be >= 1")

        ordered_shards = list(self._shards)
        if self.shuffle_shards:
            rng = random.Random(self.seed + self._epoch)  # noqa: S311 - deterministic epoch shard shuffling, not cryptography
            rng.shuffle(ordered_shards)

        global_sample_idx = 0
        for shard in ordered_shards:
            group = open_cohort_shard(shard.location, storage_options=self._storage_options)
            chroms = np.asarray(open_zarr_array(group, "chromosomes")[:], dtype=np.uint8)
            pos_bp = np.asarray(open_zarr_array(group, "positions_bp")[:], dtype=np.int64)
            pos_cm = np.asarray(open_zarr_array(group, "positions_cm")[:], dtype=np.float32)
            if not bool(np.all(np.isfinite(pos_cm))):
                raise ValueError(f"Shard {shard.location} contains non-finite positions_cm")
            ref_a = np.asarray(open_zarr_array(group, "ref_alleles")[:], dtype=np.uint8)
            alt_a = np.asarray(open_zarr_array(group, "alt_alleles")[:], dtype=np.uint8)

            chip_masks: dict[str, NDArray[np.bool_]] = {}
            mask_group = read_group_subarray(group, "chip_masks")
            if mask_group is not None:
                for vendor in VENDOR_CHIPS:
                    if vendor in mask_group:
                        raw_mask = np.asarray(
                            open_zarr_array(mask_group, vendor)[:], dtype=np.bool_
                        )
                        if raw_mask.shape != (shard.n_loci,):
                            raise ValueError(
                                f"Shard {shard.location} chip_masks/{vendor} shape {raw_mask.shape} != {(shard.n_loci,)}"
                            )
                        chip_masks[vendor] = raw_mask

            hap_arr = open_zarr_array(group, "haplotypes")
            lai_arr = open_zarr_array(group, "lai_tracts")
            ga_arr = open_zarr_array(group, "global_ancestry")
            windows = self._window_slices(shard.n_loci)

            for batch_start in range(0, shard.n_samples, row_chunk_size):
                batch_end = min(shard.n_samples, batch_start + row_chunk_size)
                worker_rows = [
                    row_idx
                    for row_idx in range(batch_start, batch_end)
                    if (global_sample_idx + (row_idx - batch_start)) % num_workers == worker_id
                ]
                if not worker_rows:
                    global_sample_idx += batch_end - batch_start
                    continue

                hap_block = np.asarray(hap_arr[batch_start:batch_end], dtype=np.uint8)
                lai_block = np.asarray(lai_arr[batch_start:batch_end], dtype=np.uint8)
                ga_block = np.asarray(ga_arr[batch_start:batch_end], dtype=np.float32)

                for row_idx in worker_rows:
                    local_row = row_idx - batch_start
                    ga_vals = ga_block[local_row]
                    row_hap = hap_block[local_row]
                    row_lai = lai_block[local_row]

                    for w_idx, (w_start, w_end) in enumerate(windows):
                        window_masks = {
                            vendor: mask_vals[w_start:w_end]
                            for vendor, mask_vals in chip_masks.items()
                        }
                        sample_suffix = "" if len(windows) == 1 else f":w{w_idx}"
                        yield CohortSample(
                            sample_id=f"{shard.shard_id}:{row_idx}{sample_suffix}",
                            shard_id=shard.shard_id,
                            chromosomes=chroms[w_start:w_end],
                            positions_bp=pos_bp[w_start:w_end],
                            positions_cm=pos_cm[w_start:w_end],
                            ref_alleles=ref_a[w_start:w_end],
                            alt_alleles=alt_a[w_start:w_end],
                            hap0=row_hap[w_start:w_end, 0],
                            hap1=row_hap[w_start:w_end, 1],
                            lai_hap0=row_lai[w_start:w_end, 0],
                            lai_hap1=row_lai[w_start:w_end, 1],
                            global_ancestry=ga_vals,
                            chip_masks=window_masks,
                        )
                global_sample_idx += batch_end - batch_start

    def __iter__(self) -> Iterator[CohortSample]:
        """Iterate over samples, honoring PyTorch DataLoader worker info when active."""
        worker_id, num_workers = _torch_worker_info()
        return self.iter_worker(worker_id=worker_id, num_workers=num_workers)


def _fallback_chip_mask(
    chip_name: str,
    chromosomes: NDArray[np.uint8],
    positions_bp: NDArray[np.int64],
) -> NDArray[np.bool_]:
    """Derive a deterministic synthetic vendor probe mask when absent from shard."""
    modulus = 10
    accepted: dict[str, set[int]] = {
        "23andme_v5": {0, 2, 4, 6, 8},
        "ancestrydna_v2": {1, 2, 5, 6, 9},
        "ftdna": {0, 3, 4, 7, 9},
    }
    buckets = accepted.get(chip_name, {0, 1, 2, 3, 4})
    mask = np.zeros(len(positions_bp), dtype=np.bool_)
    for idx, (chrom, bp) in enumerate(
        zip(chromosomes.tolist(), positions_bp.tolist(), strict=True)
    ):
        digest = hashlib.blake2b(
            f"{chip_name}:{chrom}:{bp}".encode("ascii"),
            digest_size=2,
        ).digest()
        mask[idx] = (int.from_bytes(digest, "little") % modulus) in buckets
    if mask.size > 0 and not bool(np.any(mask)):
        mask[0] = True
    return mask


def _encode_states_vectorized(
    hap0: NDArray[np.uint8],
    hap1: NDArray[np.uint8],
    *,
    phased: bool,
) -> NDArray[np.int64]:
    """Vectorized mapping of (hap0, hap1) alleles to canonical state IDs."""
    h0 = hap0.astype(np.int64, copy=False)
    h1 = hap1.astype(np.int64, copy=False)
    if not bool(np.all((h0 <= 1) & (h1 <= 1))):
        raise ValueError("Expected biallelic alleles in {0, 1}")
    dosage = h0 + h1
    if not phased:
        return np.where(
            dosage == 0,
            STATE_HOM_REF,
            np.where(dosage == 1, STATE_HET_UNPHASED, STATE_HOM_ALT),
        ).astype(np.int64)
    return np.where(
        dosage == 0,
        STATE_HOM_REF,
        np.where(
            dosage == 2,
            STATE_HOM_ALT,
            np.where(h0 == 0, STATE_HET_01, STATE_HET_10),
        ),
    ).astype(np.int64)


class ChipMaskCollator:
    """Apply structured vendor chip dropout + 50-95% MLM masking with contrastive pairing."""

    def __init__(
        self,
        *,
        mlm_mask_ratio_range: tuple[float, float] = (0.50, 0.95),
        chips: Sequence[VendorChip] = VENDOR_CHIPS,
        contrastive_pairing: bool = True,
        phased_inputs: bool = False,
        seed: int = 42,
    ) -> None:
        low, high = mlm_mask_ratio_range
        if not (0.0 <= low <= high <= 1.0):
            raise ValueError(
                f"mlm_mask_ratio_range must satisfy 0 <= low <= high <= 1, got {mlm_mask_ratio_range}"
            )
        if not chips:
            raise ValueError("chips must contain at least one vendor chip name")
        self.mlm_mask_ratio_range = (low, high)
        self.chips = tuple(chips)
        self.contrastive_pairing = contrastive_pairing
        self.phased_inputs = phased_inputs
        self._rng = np.random.default_rng(seed)
        self._py_rng = random.Random(seed)  # noqa: S311 - deterministic ML chip selection PRNG, not cryptography

    def _build_masked_view(
        self,
        batch: Sequence[CohortSample],
        chip_names: Sequence[str],
    ) -> MaskedView:
        """Apply chip dropout and random MLM masking for one contrastive view."""
        batch_size = len(batch)
        n_loci = len(batch[0].hap0)
        all_states = np.full((batch_size, n_loci), STATE_UNPROBED, dtype=np.int64)
        all_probe_masks = np.zeros((batch_size, n_loci), dtype=np.bool_)
        all_mlm_masks = np.zeros((batch_size, n_loci), dtype=np.bool_)
        low, high = self.mlm_mask_ratio_range

        for b_idx, (sample, chip_name) in enumerate(zip(batch, chip_names, strict=True)):
            probe_mask = sample.chip_masks.get(chip_name)
            if probe_mask is None:
                probe_mask = _fallback_chip_mask(chip_name, sample.chromosomes, sample.positions_bp)
            elif probe_mask.shape != (n_loci,):
                raise ValueError(
                    f"Chip mask {chip_name!r} length {probe_mask.shape[0]} != {n_loci}"
                )

            probed_indices = np.flatnonzero(probe_mask)
            n_probed = int(probed_indices.size)
            ratio = float(self._rng.uniform(low, high))
            n_to_mask = round(ratio * n_probed)
            n_to_mask = max(1, min(n_probed, n_to_mask)) if n_probed > 0 and high > 0.0 else 0

            mlm_mask = np.zeros(n_loci, dtype=np.bool_)
            if n_to_mask > 0:
                chosen = self._rng.choice(probed_indices, size=n_to_mask, replace=False)
                mlm_mask[chosen] = True

            raw_states = _encode_states_vectorized(
                sample.hap0, sample.hap1, phased=self.phased_inputs
            )
            view_states = np.where(
                ~probe_mask,
                STATE_UNPROBED,
                np.where(mlm_mask, STATE_MASK, raw_states),
            )
            all_states[b_idx] = view_states
            all_probe_masks[b_idx] = probe_mask
            all_mlm_masks[b_idx] = mlm_mask

        primary_label = chip_names[0] if len(set(chip_names)) == 1 else "mixed"
        return MaskedView(
            chip_name=primary_label,
            input_states=all_states,
            probe_mask=all_probe_masks,
            mlm_mask=all_mlm_masks,
        )

    def __call__(self, batch: Sequence[CohortSample]) -> CollatedBatch:
        """Collate samples into paired cross-chip masked views and ground-truth targets."""
        if not batch:
            raise ValueError("Cannot collate an empty batch")
        expected_loci = len(batch[0].hap0)
        for sample in batch:
            if len(sample.hap0) != expected_loci or len(sample.hap1) != expected_loci:
                raise ValueError(f"All samples in a batch must share locus count {expected_loci}")

        chips_a: list[str] = []
        chips_b: list[str] = []
        for _ in batch:
            chip_a = self._py_rng.choice(self.chips)
            chips_a.append(chip_a)
            if self.contrastive_pairing:
                other_chips = [c for c in self.chips if c != chip_a]
                chip_b = self._py_rng.choice(other_chips) if other_chips else chip_a
                chips_b.append(chip_b)

        view_a = self._build_masked_view(batch, chips_a)
        view_b = self._build_masked_view(batch, chips_b) if self.contrastive_pairing else None

        hap0 = np.stack([s.hap0.astype(np.int64, copy=False) for s in batch], axis=0)
        hap1 = np.stack([s.hap1.astype(np.int64, copy=False) for s in batch], axis=0)
        target_dosage = (hap0 + hap1).astype(np.int64)
        target_phase = np.where(
            hap0 == hap1,
            PHASE_IGNORE_INDEX,
            np.where(hap0 == 0, 0, 1),
        ).astype(np.int64)
        target_states = np.where(
            hap0 + hap1 == 0,
            STATE_HOM_REF,
            np.where(
                hap0 + hap1 == 2,
                STATE_HOM_ALT,
                np.where(hap0 == 0, STATE_HET_01, STATE_HET_10),
            ),
        ).astype(np.int64)
        lai_tracts = np.stack(
            [
                np.stack([s.lai_hap0, s.lai_hap1], axis=-1).astype(np.int64, copy=False)
                for s in batch
            ],
            axis=0,
        )

        return CollatedBatch(
            sample_ids=[s.sample_id for s in batch],
            view_a=view_a,
            view_b=view_b,
            chromosomes=np.stack([s.chromosomes for s in batch], axis=0),
            positions_bp=np.stack([s.positions_bp for s in batch], axis=0),
            positions_cm=np.stack([s.positions_cm for s in batch], axis=0),
            ref_alleles=np.stack([s.ref_alleles for s in batch], axis=0),
            alt_alleles=np.stack([s.alt_alleles for s in batch], axis=0),
            target_dosage=target_dosage,
            target_phase=target_phase,
            target_states=target_states,
            lai_tracts=lai_tracts,
            global_ancestry=np.stack([s.global_ancestry for s in batch], axis=0),
        )


__all__ = [
    "ChipMaskCollator",
    "CohortSample",
    "CollatedBatch",
    "MaskedView",
    "ZarrCohortDataset",
    "zarr",
]
