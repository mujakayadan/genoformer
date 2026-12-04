"""Deterministic GRCh38 biallelic union manifest assembly and variant table parsing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from genoformer.logger import StructuredLogger
from genoformer.manifest.genetic_map import ExtrapolationMode, GeneticMap, MissingChromPolicy
from genoformer.manifest.schema import (
    CHROMOSOME_TO_INDEX,
    DEFAULT_CHIP_NAMES,
    MAX_INPUT_FILE_BYTES,
    MAX_INPUT_ROWS,
    CanonicalLocus,
    ManifestValidationError,
    RawVariant,
    normalize_allele,
    normalize_chip_name,
    normalize_chromosome,
    normalize_rsid,
    validate_af,
    validate_bp,
    validate_input_file,
    validate_raw_variant,
)
from genoformer.manifest.store import CanonicalManifest


@dataclass(frozen=True, slots=True)
class VariantSource:
    """Named variant input panel optionally associated with a vendor chip mask."""

    name: str
    variants: Iterable[RawVariant]
    chip_name: str | None = None


@dataclass(slots=True)
class _MergedEntry:
    chrom: str
    chrom_idx: int
    bp_grch38: int
    ref: str
    alt: str
    rsids: list[str]
    afs: list[tuple[str, float]]
    chip_mask_bits: int


class ManifestBuilder:
    """Assemble deterministic GRCh38 biallelic union manifests with cM interpolation."""

    def __init__(
        self,
        genetic_map: GeneticMap,
        *,
        chip_names: Sequence[str] = DEFAULT_CHIP_NAMES,
        extrapolation: ExtrapolationMode = "clamp",
        missing_chrom_policy: MissingChromPolicy = "zero_mt_y",
        logger: StructuredLogger | None = None,
    ) -> None:
        self.genetic_map = genetic_map
        norm_chips = tuple(normalize_chip_name(name) for name in chip_names)
        if len(set(norm_chips)) != len(norm_chips):
            raise ManifestValidationError(f"Duplicate chip names in {chip_names!r}")
        self.chip_names: tuple[str, ...] = norm_chips
        self._chip_to_idx: dict[str, int] = {name: idx for idx, name in enumerate(self.chip_names)}
        self.extrapolation: ExtrapolationMode = extrapolation
        self.missing_chrom_policy: MissingChromPolicy = missing_chrom_policy
        self._logger = logger or StructuredLogger("genoformer.manifest.builder")

    def build(self, sources: Sequence[VariantSource]) -> CanonicalManifest:
        """Merge variant sources into a sorted, SHA-256-verified CanonicalManifest."""
        if not sources:
            raise ManifestValidationError("At least one VariantSource is required")

        merged: dict[tuple[int, int, str, str], _MergedEntry] = {}

        # Process sources in sorted order by name for deterministic conflict resolution.
        for source in sorted(sources, key=lambda src: (src.name, src.chip_name or "")):
            chip_bit = 0
            if source.chip_name is not None:
                norm_chip = normalize_chip_name(source.chip_name)
                chip_idx = self._chip_to_idx.get(norm_chip)
                if chip_idx is None:
                    raise ManifestValidationError(
                        f"Source {source.name!r} references unregistered chip {source.chip_name!r}; "
                        f"registered chips: {self.chip_names}"
                    )
                chip_bit = 1 << chip_idx

            for raw_variant in source.variants:
                variant = validate_raw_variant(raw_variant)
                chrom_idx = CHROMOSOME_TO_INDEX[variant.chrom]
                key = (chrom_idx, variant.bp_grch38, variant.ref, variant.alt)
                entry = merged.get(key)
                if entry is None:
                    entry = _MergedEntry(
                        chrom=variant.chrom,
                        chrom_idx=chrom_idx,
                        bp_grch38=variant.bp_grch38,
                        ref=variant.ref,
                        alt=variant.alt,
                        rsids=[],
                        afs=[],
                        chip_mask_bits=chip_bit,
                    )
                    merged[key] = entry
                else:
                    entry.chip_mask_bits |= chip_bit

                if variant.rsid is not None:
                    entry.rsids.append(variant.rsid)
                if variant.af is not None:
                    entry.afs.append((source.name, variant.af))

        sorted_keys = sorted(merged.keys())
        num_chips = len(self.chip_names)
        loci: list[CanonicalLocus] = []

        for locus_id, key in enumerate(sorted_keys):
            entry = merged[key]
            cm = self.genetic_map.interpolate(
                entry.chrom,
                entry.bp_grch38,
                extrapolation=self.extrapolation,
                missing_chrom_policy=self.missing_chrom_policy,
            )
            rsid = min(entry.rsids) if entry.rsids else None
            af = min(entry.afs)[1] if entry.afs else None
            masks = tuple(bool(entry.chip_mask_bits & (1 << idx)) for idx in range(num_chips))
            loci.append(
                CanonicalLocus(
                    locus_id=locus_id,
                    chrom=entry.chrom,
                    chrom_idx=entry.chrom_idx,
                    bp_grch38=entry.bp_grch38,
                    cm=cm,
                    ref=entry.ref,
                    alt=entry.alt,
                    rsid=rsid,
                    af=af,
                    chip_masks=masks,
                )
            )

        manifest = CanonicalManifest.from_loci(
            loci,
            chip_names=self.chip_names,
            logger=self._logger,
        )
        chip_counts = {name: manifest.chip_probe_count(name) for name in self.chip_names}
        self._logger.info(
            "Built canonical GRCh38 union manifest",
            num_loci=manifest.num_loci,
            sources=len(sources),
            chip_counts=chip_counts,
            content_sha256=manifest.content_sha256,
        )
        return manifest


def load_variants_tsv(
    path: Path,
    *,
    max_bytes: int = MAX_INPUT_FILE_BYTES,
    max_rows: int = MAX_INPUT_ROWS,
) -> list[RawVariant]:
    """Parse and validate a delimited variant table (chrom, bp/pos, ref, alt, [rsid], [af])."""
    validated = validate_input_file(path, max_bytes=max_bytes)
    variants: list[RawVariant] = []

    col_map: dict[str, int] | None = None
    with validated.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split("\t") if "\t" in stripped else stripped.split(",")
            parts = [part.strip() for part in parts]

            if col_map is None:
                lowered = [part.lower() for part in parts]
                if any(name in lowered for name in ("chrom", "chr", "bp", "bp_grch38", "pos")):
                    col_map = _resolve_variant_columns(lowered, validated)
                    continue
                col_map = {"chrom": 0, "bp": 1, "ref": 2, "alt": 3}
                if len(parts) >= 5:
                    col_map["rsid"] = 4
                if len(parts) >= 6:
                    col_map["af"] = 5

            if len(variants) >= max_rows:
                raise ManifestValidationError(
                    f"Variant input {validated} exceeds maximum row limit ({max_rows})"
                )

            required_cols = max(col_map.values()) + 1
            if len(parts) < required_cols:
                raise ManifestValidationError(
                    f"Malformed variant row {validated}:{line_num}: expected >={required_cols} cols"
                )

            try:
                bp = validate_bp(int(parts[col_map["bp"]]))
            except ValueError as exc:
                raise ManifestValidationError(
                    f"Invalid bp integer at {validated}:{line_num}: {parts[col_map['bp']]!r}"
                ) from exc

            rsid_idx = col_map.get("rsid")
            rsid = normalize_rsid(parts[rsid_idx]) if rsid_idx is not None else None

            af_idx = col_map.get("af")
            af: float | None = None
            if af_idx is not None and parts[af_idx] not in ("", ".", "NA", "na"):
                try:
                    af = validate_af(float(parts[af_idx]))
                except ValueError as exc:
                    raise ManifestValidationError(
                        f"Invalid af float at {validated}:{line_num}: {parts[af_idx]!r}"
                    ) from exc

            variants.append(
                RawVariant(
                    chrom=normalize_chromosome(parts[col_map["chrom"]]),
                    bp_grch38=bp,
                    ref=normalize_allele(parts[col_map["ref"]], field_name="ref"),
                    alt=normalize_allele(parts[col_map["alt"]], field_name="alt"),
                    rsid=rsid,
                    af=af,
                )
            )

    return variants


def _resolve_variant_columns(headers: list[str], path: Path) -> dict[str, int]:
    aliases: dict[str, tuple[str, ...]] = {
        "chrom": ("chrom", "chr", "chromosome"),
        "bp": ("bp_grch38", "bp", "pos", "position"),
        "ref": ("ref", "ref_allele"),
        "alt": ("alt", "alt_allele"),
        "rsid": ("rsid", "id", "snp"),
        "af": ("af", "alt_freq", "maf"),
    }
    resolved: dict[str, int] = {}
    for canonical, candidates in aliases.items():
        for idx, header in enumerate(headers):
            if header in candidates and canonical not in resolved:
                resolved[canonical] = idx
                break

    for required in ("chrom", "bp", "ref", "alt"):
        if required not in resolved:
            raise ManifestValidationError(
                f"Missing required column {required!r} in variant header of {path}"
            )
    return resolved
