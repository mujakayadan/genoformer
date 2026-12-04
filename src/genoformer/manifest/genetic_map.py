"""GRCh38 genetic map loader and monotonic piecewise-linear cM interpolator."""

from __future__ import annotations

import re
from array import array
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from genoformer.logger import StructuredLogger
from genoformer.manifest.schema import (
    CHROMOSOME_TO_INDEX,
    MAX_INPUT_FILE_BYTES,
    MAX_INPUT_ROWS,
    ManifestValidationError,
    normalize_chromosome,
    validate_bp,
    validate_cm,
    validate_input_file,
    validate_nonempty_path,
)

ExtrapolationMode = Literal["clamp", "linear"]
MissingChromPolicy = Literal["error", "zero_mt_y", "zero_all"]

_FILENAME_CHROM_RE = re.compile(r"chr(1\d|2[0-2]|[1-9]|x|y|mt|m)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class GeneticMapPoint:
    """Single genetic map knot linking a GRCh38 physical position to a cM coordinate."""

    chrom: str
    bp_grch38: int
    cm: float


class GeneticMap:
    """Per-chromosome genetic map with monotonic piecewise-linear cM interpolation."""

    def __init__(self, chrom_tracks: dict[str, tuple[array[int], array[float]]]) -> None:
        self._tracks: dict[str, tuple[array[int], array[float]]] = {}
        for raw_chrom, (bps, cms) in chrom_tracks.items():
            chrom = normalize_chromosome(raw_chrom)
            if len(bps) != len(cms) or len(bps) == 0:
                raise ManifestValidationError(
                    f"Genetic map track for chrom {chrom} must be non-empty with equal lengths"
                )
            self._validate_sorted_monotonic(chrom, bps, cms)
            self._tracks[chrom] = (bps, cms)

    @staticmethod
    def _validate_sorted_monotonic(chrom: str, bps: array[int], cms: array[float]) -> None:
        for idx in range(len(bps)):
            validate_bp(bps[idx])
            validate_cm(cms[idx])
            if idx > 0:
                if bps[idx] <= bps[idx - 1]:
                    raise ManifestValidationError(
                        f"Genetic map bp must be strictly increasing on chrom {chrom}: "
                        f"{bps[idx - 1]} -> {bps[idx]}"
                    )
                if cms[idx] < cms[idx - 1]:
                    raise ManifestValidationError(
                        f"Genetic map cM must be monotonically non-decreasing on chrom {chrom} "
                        f"at bp={bps[idx]}: {cms[idx]} < {cms[idx - 1]}"
                    )

    @classmethod
    def from_points(cls, points: Iterable[GeneticMapPoint]) -> GeneticMap:
        """Build a validated GeneticMap from unordered GeneticMapPoint records."""
        grouped: dict[str, list[tuple[int, float]]] = {}
        for pt in points:
            chrom = normalize_chromosome(pt.chrom)
            bp = validate_bp(pt.bp_grch38)
            cm = validate_cm(pt.cm)
            grouped.setdefault(chrom, []).append((bp, cm))

        if not grouped:
            raise ManifestValidationError("Genetic map contains no valid points")

        tracks: dict[str, tuple[array[int], array[float]]] = {}
        for chrom, pairs in grouped.items():
            pairs.sort(key=lambda item: item[0])
            dedup_bps: array[int] = array("I")
            dedup_cms: array[float] = array("d")
            for bp, cm in pairs:
                if dedup_bps and dedup_bps[-1] == bp:
                    if abs(dedup_cms[-1] - cm) > 1e-12:
                        raise ManifestValidationError(
                            f"Conflicting cM values at {chrom}:{bp}: {dedup_cms[-1]} vs {cm}"
                        )
                    continue
                if dedup_cms and cm < dedup_cms[-1]:
                    raise ManifestValidationError(
                        f"Non-monotonic cM on chrom {chrom} at bp={bp}: {cm} < {dedup_cms[-1]}"
                    )
                dedup_bps.append(bp)
                dedup_cms.append(cm)
            tracks[chrom] = (dedup_bps, dedup_cms)

        return cls(tracks)

    def chromosomes(self) -> tuple[str, ...]:
        """Return chromosomes present in the map in canonical order."""
        return tuple(sorted(self._tracks, key=lambda c: CHROMOSOME_TO_INDEX[c]))

    def __len__(self) -> int:
        return sum(len(bps) for bps, _ in self._tracks.values())

    def interpolate(
        self,
        chrom: str,
        bp_grch38: int,
        *,
        extrapolation: ExtrapolationMode = "clamp",
        missing_chrom_policy: MissingChromPolicy = "zero_mt_y",
    ) -> float:
        """Interpolate a monotonic cM value at (chrom, bp_grch38) via piecewise-linear fit."""
        norm_chrom = normalize_chromosome(chrom)
        bp = validate_bp(bp_grch38)

        track = self._tracks.get(norm_chrom)
        if track is None:
            if missing_chrom_policy == "zero_all":
                return 0.0
            if missing_chrom_policy == "zero_mt_y" and norm_chrom in ("MT", "Y"):
                return 0.0
            raise ManifestValidationError(f"No genetic map track for chromosome {norm_chrom!r}")

        bps, cms = track
        n = len(bps)
        idx = bisect_left(bps, bp)

        if idx < n and bps[idx] == bp:
            return float(cms[idx])

        if idx == 0:
            if extrapolation == "clamp":
                return float(cms[0])
            # Linear scaling from origin (0 bp, 0.0 cM) keeps values in [0.0, cms[0]].
            if bps[0] == 0:
                return float(cms[0])
            return float(cms[0]) * (bp / bps[0])

        if idx == n:
            if extrapolation == "clamp" or n == 1:
                return float(cms[-1])
            span = bps[-1] - bps[-2]
            rate = (cms[-1] - cms[-2]) / span if span > 0 else 0.0
            return float(cms[-1] + rate * (bp - bps[-1]))

        bp_lo = bps[idx - 1]
        bp_hi = bps[idx]
        cm_lo = cms[idx - 1]
        cm_hi = cms[idx]
        fraction = (bp - bp_lo) / (bp_hi - bp_lo)
        interpolated = cm_lo + fraction * (cm_hi - cm_lo)
        # Clamp to [cm_lo, cm_hi] to prevent IEEE-754 rounding from breaking monotonicity.
        return float(max(cm_lo, min(cm_hi, interpolated)))

    def interpolate_batch(
        self,
        chrom: str,
        bps: Sequence[int],
        *,
        extrapolation: ExtrapolationMode = "clamp",
        missing_chrom_policy: MissingChromPolicy = "zero_mt_y",
    ) -> list[float]:
        """Interpolate cM coordinates for a sequence of physical positions on one chromosome."""
        return [
            self.interpolate(
                chrom,
                bp,
                extrapolation=extrapolation,
                missing_chrom_policy=missing_chrom_policy,
            )
            for bp in bps
        ]


def _infer_chrom_from_filename(path: Path) -> str | None:
    match = _FILENAME_CHROM_RE.search(path.name)
    if match is None:
        return None
    return normalize_chromosome(match.group(1))


def _split_line(raw_line: str) -> list[str]:
    if "\t" in raw_line:
        return [part.strip() for part in raw_line.split("\t")]
    if "," in raw_line:
        return [part.strip() for part in raw_line.split(",")]
    return raw_line.split()


def _parse_header_indices(columns: list[str]) -> tuple[int | None, int, int]:
    lowered = [col.strip().lower() for col in columns]
    chrom_idx: int | None = None
    bp_idx: int | None = None
    cm_idx: int | None = None

    for idx, name in enumerate(lowered):
        if chrom_idx is None and name in ("chrom", "chr", "chromosome"):
            chrom_idx = idx
        elif bp_idx is None and name in (
            "bp",
            "pos",
            "position",
            "position(bp)",
            "bp_grch38",
        ):
            bp_idx = idx
        elif cm_idx is None and name in ("cm", "genetic_map(cm)", "genetic_map", "map"):
            cm_idx = idx

    if bp_idx is None or cm_idx is None:
        raise ManifestValidationError(
            f"Unable to detect bp and cM columns in genetic map header: {columns!r}"
        )
    return chrom_idx, bp_idx, cm_idx


def _looks_like_header(tokens: list[str]) -> bool:
    lowered = {tok.strip().lower() for tok in tokens}
    header_markers = {
        "chrom",
        "chr",
        "chromosome",
        "bp",
        "pos",
        "position",
        "position(bp)",
        "bp_grch38",
        "cm",
        "genetic_map(cm)",
        "genetic_map",
    }
    return bool(lowered & header_markers)


def _read_map_file_points(
    file_path: Path,
    *,
    default_chrom: str | None,
    max_bytes: int,
    max_rows: int,
    points: list[GeneticMapPoint],
) -> None:
    validated = validate_input_file(file_path, max_bytes=max_bytes)
    inferred_chrom = default_chrom or _infer_chrom_from_filename(validated)

    header_indices: tuple[int | None, int, int] | None = None
    saw_data = False

    with validated.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            tokens = _split_line(stripped)
            if not saw_data and _looks_like_header(tokens):
                header_indices = _parse_header_indices(tokens)
                continue

            saw_data = True
            if len(points) >= max_rows:
                raise ManifestValidationError(f"Genetic map exceeds maximum row limit ({max_rows})")

            if header_indices is not None:
                c_idx, b_idx, m_idx = header_indices
                required = max(b_idx, m_idx, c_idx if c_idx is not None else 0)
                if len(tokens) <= required:
                    raise ManifestValidationError(
                        f"Malformed row {line_num} in {validated}: expected >={required + 1} cols"
                    )
                raw_chrom = tokens[c_idx] if c_idx is not None else inferred_chrom
                raw_bp = tokens[b_idx]
                raw_cm = tokens[m_idx]
            elif len(tokens) == 4:
                # Standard PLINK .map: chrom, id, cM, bp
                raw_chrom, _snp_id, raw_cm, raw_bp = tokens
            elif len(tokens) == 3:
                # Standard HapMap/SHAPEIT per-chromosome map: bp, rate, cM
                raw_bp, _rate, raw_cm = tokens
                raw_chrom = inferred_chrom
            else:
                raise ManifestValidationError(
                    f"Unsupported genetic map row format at {validated}:{line_num}: {tokens!r}"
                )

            if raw_chrom is None:
                raise ManifestValidationError(
                    f"Missing chromosome column at {validated}:{line_num} and no default_chrom"
                )

            try:
                bp = int(raw_bp)
                cm = float(raw_cm)
            except ValueError as exc:
                raise ManifestValidationError(
                    f"Non-numeric coordinate at {validated}:{line_num}: {tokens!r}"
                ) from exc

            points.append(
                GeneticMapPoint(
                    chrom=normalize_chromosome(raw_chrom),
                    bp_grch38=validate_bp(bp),
                    cm=validate_cm(cm),
                )
            )


def load_genetic_map(
    path: Path,
    *,
    default_chrom: str | None = None,
    max_bytes: int = MAX_INPUT_FILE_BYTES,
    max_rows: int = MAX_INPUT_ROWS,
    logger: StructuredLogger | None = None,
) -> GeneticMap:
    """Load a GRCh38 cM genetic map from a file or directory of chromosome map files."""
    checked_path = validate_nonempty_path(path)
    norm_default = normalize_chromosome(default_chrom) if default_chrom is not None else None
    points: list[GeneticMapPoint] = []

    if checked_path.is_dir():
        candidates = sorted(
            child
            for child in checked_path.iterdir()
            if child.is_file() and child.suffix.lower() in {".map", ".gmap", ".tsv", ".csv", ".txt"}
        )
        if not candidates:
            raise ManifestValidationError(
                f"No genetic map files found in directory: {checked_path}"
            )
        for child in candidates:
            _read_map_file_points(
                child,
                default_chrom=norm_default,
                max_bytes=max_bytes,
                max_rows=max_rows,
                points=points,
            )
    else:
        _read_map_file_points(
            checked_path,
            default_chrom=norm_default,
            max_bytes=max_bytes,
            max_rows=max_rows,
            points=points,
        )

    genetic_map = GeneticMap.from_points(points)
    if logger is not None:
        logger.info(
            "Loaded GRCh38 genetic map",
            path=str(checked_path),
            chromosomes=len(genetic_map.chromosomes()),
            knots=len(genetic_map),
        )
    return genetic_map
