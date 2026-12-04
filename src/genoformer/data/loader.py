"""Zarr v3 streaming cohort dataset and dynamic chip-dropout collator."""

from __future__ import annotations

import hashlib
import math
import random
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from genoformer.data.tokens import (
    STATE_MASK,
    STATE_UNPROBED,
    VENDOR_CHIPS,
    VendorChip,
    encode_phase_orientation,
    encode_phased_state,
    encode_unphased_state,
)
from genoformer.data.zarr_v3 import (
    SUPPORTED_ZARR_SCHEMA,
    ZarrV3Group,
    verify_cohort_manifest,
)
from genoformer.logger import StructuredLogger


def _validate_source_path(raw_path: Path | str) -> Path:
    """Validate a cohort or shard path at the dataset boundary."""
    text = str(raw_path)
    if not text.strip() or "\x00" in text:
        raise ValueError("Dataset path must be non-empty and free of null bytes")
    if text.startswith("s3://"):
        raise NotImplementedError(
            "Remote s3:// Zarr streaming requires the zarr fsspec store backend"
        )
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
    chromosomes: list[int]
    positions_bp: list[int]
    positions_cm: list[float]
    ref_alleles: list[int]
    alt_alleles: list[int]
    hap0: list[int]
    hap1: list[int]
    lai_hap0: list[int]
    lai_hap1: list[int]
    global_ancestry: list[float]
    chip_masks: dict[str, list[bool]]


@dataclass(frozen=True, slots=True)
class MaskedView:
    """One masked vendor-chip view emitted by ChipMaskCollator."""

    chip_name: str
    input_states: list[list[int]]
    probe_mask: list[list[bool]]
    mlm_mask: list[list[bool]]


@dataclass(frozen=True, slots=True)
class CollatedBatch:
    """Training batch containing paired cross-chip views and exact ground-truth targets."""

    sample_ids: list[str]
    view_a: MaskedView
    view_b: MaskedView | None
    chromosomes: list[list[int]]
    positions_bp: list[list[int]]
    positions_cm: list[list[float]]
    ref_alleles: list[list[int]]
    alt_alleles: list[list[int]]
    target_dosage: list[list[int]]
    target_phase: list[list[int]]
    target_states: list[list[int]]
    lai_tracts: list[list[list[int]]]
    global_ancestry: list[list[float]]


@dataclass(frozen=True, slots=True)
class _ShardMeta:
    """Validated metadata for one Zarr v3 cohort shard."""

    path: Path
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

        shard_paths: list[Path] = []
        for entry in raw_sources:
            path = _validate_source_path(entry)
            if (path / "zarr.json").is_file():
                shard_paths.append(path)
            elif path.is_dir():
                if verify_manifest and (path / "manifest.json").is_file():
                    verify_cohort_manifest(path)
                found = sorted(p for p in path.iterdir() if p.is_dir() and p.name.endswith(".zarr"))
                shard_paths.extend(found)
            else:
                raise ValueError(f"Path is neither a Zarr shard nor a cohort directory: {path}")

        shards: list[_ShardMeta] = []
        for shard_path in shard_paths:
            group = ZarrV3Group.open(shard_path)
            schema = group.attributes.get("genoformer_zarr_schema")
            if schema != SUPPORTED_ZARR_SCHEMA:
                raise ValueError(
                    f"Shard {shard_path} has schema {schema!r}; expected {SUPPORTED_ZARR_SCHEMA!r}"
                )
            hap_arr = group.open_array("haplotypes")
            if len(hap_arr.shape) != 3 or hap_arr.shape[2] != 2:
                raise ValueError(
                    f"Shard {shard_path} haplotypes must have shape (N, L, 2), got {hap_arr.shape}"
                )
            n_samples, n_loci, _ = hap_arr.shape
            lai_arr = group.open_array("lai_tracts")
            if lai_arr.shape != (n_samples, n_loci, 2):
                raise ValueError(
                    f"Shard {shard_path} lai_tracts shape {lai_arr.shape} != {(n_samples, n_loci, 2)}"
                )
            for vec_name in (
                "chromosomes",
                "positions_bp",
                "positions_cm",
                "ref_alleles",
                "alt_alleles",
            ):
                vec_arr = group.open_array(vec_name)
                if vec_arr.shape != (n_loci,):
                    raise ValueError(
                        f"Shard {shard_path} {vec_name} shape {vec_arr.shape} != {(n_loci,)}"
                    )
            ga_arr = group.open_array("global_ancestry")
            if len(ga_arr.shape) != 2 or ga_arr.shape[0] != n_samples:
                raise ValueError(
                    f"Shard {shard_path} global_ancestry must have shape ({n_samples}, K), got {ga_arr.shape}"
                )
            n_pops = ga_arr.shape[1]
            shard_id = str(group.attributes.get("shard_id", shard_path.stem))
            shards.append(
                _ShardMeta(
                    path=shard_path,
                    shard_id=shard_id,
                    n_samples=n_samples,
                    n_loci=n_loci,
                    n_pops=n_pops,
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
            group = ZarrV3Group.open(shard.path)
            chroms = [int(v) for v in group.open_array("chromosomes").read_all()]
            pos_bp = [int(v) for v in group.open_array("positions_bp").read_all()]
            pos_cm = [float(v) for v in group.open_array("positions_cm").read_all()]
            if not all(math.isfinite(val) for val in pos_cm):
                raise ValueError(f"Shard {shard.path} contains non-finite positions_cm")
            ref_a = [int(v) for v in group.open_array("ref_alleles").read_all()]
            alt_a = [int(v) for v in group.open_array("alt_alleles").read_all()]

            chip_masks: dict[str, list[bool]] = {}
            if group.has_child("chip_masks"):
                mask_group = group.open_group("chip_masks")
                for vendor in VENDOR_CHIPS:
                    if mask_group.has_child(vendor):
                        raw_mask = mask_group.open_array(vendor).read_all()
                        chip_masks[vendor] = [bool(v) for v in raw_mask]

            hap_arr = group.open_array("haplotypes")
            lai_arr = group.open_array("lai_tracts")
            ga_arr = group.open_array("global_ancestry")
            windows = self._window_slices(shard.n_loci)

            for batch_start in range(0, shard.n_samples, row_chunk_size):
                batch_end = min(shard.n_samples, batch_start + row_chunk_size)
                # Skip reading chunk if no sample in this row batch belongs to this worker
                worker_rows = [
                    row_idx
                    for row_idx in range(batch_start, batch_end)
                    if (global_sample_idx + (row_idx - batch_start)) % num_workers == worker_id
                ]
                if not worker_rows:
                    global_sample_idx += batch_end - batch_start
                    continue

                hap_block = hap_arr.read_axis0_slice(batch_start, batch_end)
                lai_block = lai_arr.read_axis0_slice(batch_start, batch_end)
                ga_block = ga_arr.read_axis0_slice(batch_start, batch_end)
                row_stride = shard.n_loci * 2

                for row_idx in worker_rows:
                    local_row = row_idx - batch_start
                    hap_offset = local_row * row_stride
                    ga_offset = local_row * shard.n_pops
                    ga_vals = [float(v) for v in ga_block[ga_offset : ga_offset + shard.n_pops]]

                    for w_idx, (w_start, w_end) in enumerate(windows):
                        h0: list[int] = []
                        h1: list[int] = []
                        l0: list[int] = []
                        l1: list[int] = []
                        for locus in range(w_start, w_end):
                            base = hap_offset + locus * 2
                            h0.append(int(hap_block[base]))
                            h1.append(int(hap_block[base + 1]))
                            l0.append(int(lai_block[base]))
                            l1.append(int(lai_block[base + 1]))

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
                            hap0=h0,
                            hap1=h1,
                            lai_hap0=l0,
                            lai_hap1=l1,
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
    chromosomes: Sequence[int],
    positions_bp: Sequence[int],
) -> list[bool]:
    """Derive a deterministic synthetic vendor probe mask when absent from shard."""
    modulus = 10
    accepted: dict[str, set[int]] = {
        "23andme_v5": {0, 2, 4, 6, 8},
        "ancestrydna_v2": {1, 2, 5, 6, 9},
        "ftdna": {0, 3, 4, 7, 9},
    }
    buckets = accepted.get(chip_name, {0, 1, 2, 3, 4})
    mask: list[bool] = []
    for chrom, bp in zip(chromosomes, positions_bp, strict=True):
        digest = hashlib.blake2b(
            f"{chip_name}:{chrom}:{bp}".encode("ascii"),
            digest_size=2,
        ).digest()
        bucket = int.from_bytes(digest, "little") % modulus
        mask.append(bucket in buckets)
    if mask and not any(mask):
        mask[0] = True
    return mask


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
        self._rng = random.Random(seed)  # noqa: S311 - deterministic ML masking PRNG, not cryptography

    def _build_masked_view(
        self,
        batch: Sequence[CohortSample],
        chip_names: Sequence[str],
    ) -> MaskedView:
        """Apply chip dropout and random MLM masking for one contrastive view."""
        all_states: list[list[int]] = []
        all_probe_masks: list[list[bool]] = []
        all_mlm_masks: list[list[bool]] = []
        low, high = self.mlm_mask_ratio_range

        for sample, chip_name in zip(batch, chip_names, strict=True):
            n_loci = len(sample.hap0)
            probe_mask = sample.chip_masks.get(chip_name)
            if probe_mask is None:
                probe_mask = _fallback_chip_mask(chip_name, sample.chromosomes, sample.positions_bp)
            else:
                probe_mask = list(probe_mask)
                if len(probe_mask) != n_loci:
                    raise ValueError(
                        f"Chip mask {chip_name!r} length {len(probe_mask)} != {n_loci}"
                    )

            probed_indices = [idx for idx, is_probed in enumerate(probe_mask) if is_probed]
            ratio = self._rng.uniform(low, high)
            n_to_mask = round(ratio * len(probed_indices))
            if probed_indices and high > 0.0:
                n_to_mask = max(1, min(len(probed_indices), n_to_mask))
            else:
                n_to_mask = 0
            masked_set = set(self._rng.sample(probed_indices, n_to_mask))

            mlm_mask = [idx in masked_set for idx in range(n_loci)]
            states: list[int] = []
            for idx in range(n_loci):
                if not probe_mask[idx]:
                    states.append(STATE_UNPROBED)
                elif mlm_mask[idx]:
                    states.append(STATE_MASK)
                elif self.phased_inputs:
                    states.append(encode_phased_state(sample.hap0[idx], sample.hap1[idx]))
                else:
                    states.append(encode_unphased_state(sample.hap0[idx], sample.hap1[idx]))

            all_states.append(states)
            all_probe_masks.append(probe_mask)
            all_mlm_masks.append(mlm_mask)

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
            chip_a = self._rng.choice(self.chips)
            chips_a.append(chip_a)
            if self.contrastive_pairing:
                other_chips = [c for c in self.chips if c != chip_a]
                chip_b = self._rng.choice(other_chips) if other_chips else chip_a
                chips_b.append(chip_b)

        view_a = self._build_masked_view(batch, chips_a)
        view_b = self._build_masked_view(batch, chips_b) if self.contrastive_pairing else None

        target_dosage: list[list[int]] = []
        target_phase: list[list[int]] = []
        target_states: list[list[int]] = []
        lai_tracts: list[list[list[int]]] = []
        for sample in batch:
            target_dosage.append([h0 + h1 for h0, h1 in zip(sample.hap0, sample.hap1, strict=True)])
            target_phase.append(
                [
                    encode_phase_orientation(h0, h1)
                    for h0, h1 in zip(sample.hap0, sample.hap1, strict=True)
                ]
            )
            target_states.append(
                [
                    encode_phased_state(h0, h1)
                    for h0, h1 in zip(sample.hap0, sample.hap1, strict=True)
                ]
            )
            lai_tracts.append(
                [[l0, l1] for l0, l1 in zip(sample.lai_hap0, sample.lai_hap1, strict=True)]
            )

        return CollatedBatch(
            sample_ids=[s.sample_id for s in batch],
            view_a=view_a,
            view_b=view_b,
            chromosomes=[list(s.chromosomes) for s in batch],
            positions_bp=[list(s.positions_bp) for s in batch],
            positions_cm=[list(s.positions_cm) for s in batch],
            ref_alleles=[list(s.ref_alleles) for s in batch],
            alt_alleles=[list(s.alt_alleles) for s in batch],
            target_dosage=target_dosage,
            target_phase=target_phase,
            target_states=target_states,
            lai_tracts=lai_tracts,
            global_ancestry=[list(s.global_ancestry) for s in batch],
        )
