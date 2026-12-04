"""GRCh38 coordinate liftover, strand normalization, and factorized tokenization."""

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from genoformer.logger import StructuredLogger
from genoformer.tokenizer.parsers import ParsedInput
from genoformer.tokenizer.validation import normalize_chromosome
from genoformer.tokenizer.vocab import (
    CHROM_TO_ID,
    CanonicalLocus,
    PalindromicPolicy,
    RawVariantCall,
    StateToken,
    Strand,
    TokenizationStats,
    TokenizedGenome,
    complement_allele,
    encode_allele,
    is_palindromic,
    normalize_bp,
)


@runtime_checkable
class ManifestProtocol(Protocol):
    """Structural interface required from a canonical GRCh38 union manifest."""

    def __len__(self) -> int: ...

    def get_by_coord(self, chrom: str, bp: int) -> CanonicalLocus | None: ...

    def get_all_by_coord(self, chrom: str, bp: int) -> Sequence[CanonicalLocus]: ...

    def get_by_rsid(self, rsid: str) -> CanonicalLocus | None: ...

    def loci(self) -> Sequence[CanonicalLocus]: ...


class ExternalManifestLocusProtocol(Protocol):
    """Structural interface for loci emitted by `genoformer.manifest`."""

    @property
    def locus_id(self) -> int: ...

    @property
    def chrom(self) -> str: ...

    @property
    def bp_grch38(self) -> int: ...

    @property
    def cm(self) -> float: ...

    @property
    def ref(self) -> str: ...

    @property
    def alt(self) -> str: ...

    @property
    def rsid(self) -> str | None: ...

    @property
    def af(self) -> float | None: ...


class ExternalManifestProtocol(Protocol):
    """Structural interface matching `genoformer.manifest.CanonicalManifest`."""

    @property
    def num_loci(self) -> int: ...

    @property
    def chip_names(self) -> Sequence[str]: ...

    def lookup_by_index(self, locus_id: int) -> ExternalManifestLocusProtocol: ...

    def lookup_by_position(
        self, chrom: str, bp_grch38: int
    ) -> ExternalManifestLocusProtocol | Sequence[ExternalManifestLocusProtocol] | None: ...

    def lookup_by_rsid(
        self, rsid: str
    ) -> ExternalManifestLocusProtocol | Sequence[ExternalManifestLocusProtocol] | None: ...

    def has_chip_probe(self, locus_id: int, chip_name: str) -> bool: ...


def _convert_external_locus(
    ext: ExternalManifestLocusProtocol,
    manifest: ExternalManifestProtocol,
) -> CanonicalLocus:
    chip_masks = {
        chip: bool(manifest.has_chip_probe(ext.locus_id, chip)) for chip in manifest.chip_names
    }
    return CanonicalLocus(
        locus_index=int(ext.locus_id),
        chrom=ext.chrom,
        bp=int(ext.bp_grch38),
        cm=float(ext.cm),
        ref=ext.ref.upper(),
        alt=ext.alt.upper(),
        rsid=ext.rsid if ext.rsid else ".",
        # CanonicalLocus.af stores alternate allele frequency; ref_af is 1 - af.
        ref_af=0.5 if ext.af is None else 1.0 - float(ext.af),
        chip_masks=chip_masks,
    )


class CanonicalManifestAdapter:
    """Adapt `genoformer.manifest.CanonicalManifest` to `ManifestProtocol`."""

    def __init__(self, external: ExternalManifestProtocol) -> None:
        self._external = external
        self._cached_loci: tuple[CanonicalLocus, ...] | None = None

    def __len__(self) -> int:
        return int(self._external.num_loci)

    def get_all_by_coord(self, chrom: str, bp: int) -> Sequence[CanonicalLocus]:
        """Return all canonical loci at (chrom, GRCh38 bp), including multi-allelic splits."""
        found = self._external.lookup_by_position(chrom, bp)
        if found is None:
            return ()
        if isinstance(found, Sequence):
            return tuple(_convert_external_locus(item, self._external) for item in found)
        return (_convert_external_locus(found, self._external),)

    def get_by_coord(self, chrom: str, bp: int) -> CanonicalLocus | None:
        """Look up the first canonical locus by normalized chromosome and GRCh38 bp."""
        candidates = self.get_all_by_coord(chrom, bp)
        return candidates[0] if candidates else None

    def get_by_rsid(self, rsid: str) -> CanonicalLocus | None:
        """Look up a canonical locus by rsID."""
        found = self._external.lookup_by_rsid(rsid)
        if found is None:
            return None
        if isinstance(found, Sequence):
            if not found:
                return None
            return _convert_external_locus(found[0], self._external)
        return _convert_external_locus(found, self._external)

    def loci(self) -> Sequence[CanonicalLocus]:
        """Return ordered canonical loci."""
        if self._cached_loci is None:
            self._cached_loci = tuple(
                _convert_external_locus(self._external.lookup_by_index(idx), self._external)
                for idx in range(int(self._external.num_loci))
            )
        return self._cached_loci


def adapt_manifest(
    manifest: ManifestProtocol | ExternalManifestProtocol,
) -> ManifestProtocol:
    """Return a `ManifestProtocol` view from either InMemoryManifest or CanonicalManifest."""
    if isinstance(manifest, ManifestProtocol):
        return manifest
    return CanonicalManifestAdapter(manifest)


class InMemoryManifest:
    """Deterministic in-memory canonical GRCh38 union manifest."""

    def __init__(self, loci: Sequence[CanonicalLocus]) -> None:
        sorted_raw = sorted(
            loci,
            key=lambda item: (CHROM_TO_ID[item.chrom], item.bp, item.ref, item.alt),
        )
        reindexed: list[CanonicalLocus] = []
        self._by_coord: dict[tuple[str, int], list[CanonicalLocus]] = {}
        self._by_rsid: dict[str, CanonicalLocus] = {}

        for idx, item in enumerate(sorted_raw):
            canonical = CanonicalLocus(
                locus_index=idx,
                chrom=item.chrom,
                bp=item.bp,
                cm=item.cm,
                ref=item.ref.upper(),
                alt=item.alt.upper(),
                rsid=item.rsid,
                ref_af=item.ref_af,
                chip_masks=dict(item.chip_masks),
            )
            reindexed.append(canonical)
            self._by_coord.setdefault((canonical.chrom, canonical.bp), []).append(canonical)
            if canonical.rsid and canonical.rsid != ".":
                self._by_rsid[canonical.rsid] = canonical

        self._loci: tuple[CanonicalLocus, ...] = tuple(reindexed)

    def __len__(self) -> int:
        return len(self._loci)

    def get_all_by_coord(self, chrom: str, bp: int) -> Sequence[CanonicalLocus]:
        """Return all canonical loci at (chrom, GRCh38 bp)."""
        return tuple(self._by_coord.get((chrom, bp), ()))

    def get_by_coord(self, chrom: str, bp: int) -> CanonicalLocus | None:
        """Look up a canonical locus by normalized chromosome and GRCh38 bp."""
        matches = self._by_coord.get((chrom, bp))
        return matches[0] if matches else None

    def get_by_rsid(self, rsid: str) -> CanonicalLocus | None:
        """Look up a canonical locus by rsID."""
        return self._by_rsid.get(rsid)

    def loci(self) -> Sequence[CanonicalLocus]:
        """Return ordered canonical loci."""
        return self._loci

    def chip_mask(self, chip_name: str) -> tuple[bool, ...]:
        """Return boolean vendor probe mask aligned to canonical locus order."""
        return tuple(locus.chip_masks.get(chip_name, False) for locus in self._loci)


@dataclass(frozen=True, slots=True)
class LiftoverMap:
    """Deterministic coordinate translation table (e.g., GRCh37 -> GRCh38)."""

    coord_map: Mapping[tuple[str, int], tuple[str, int]]

    @classmethod
    def from_pairs(
        cls,
        pairs: Mapping[tuple[str, int], tuple[str, int]],
    ) -> "LiftoverMap":
        """Construct a LiftoverMap while normalizing chromosome identifiers."""
        normalized: dict[tuple[str, int], tuple[str, int]] = {}
        for (src_chrom, src_bp), (dst_chrom, dst_bp) in pairs.items():
            normalized[(normalize_chromosome(src_chrom), src_bp)] = (
                normalize_chromosome(dst_chrom),
                dst_bp,
            )
        return cls(coord_map=normalized)

    def lift(self, chrom: str, pos: int) -> tuple[str, int] | None:
        """Translate a source (chrom, bp) coordinate to GRCh38 if present."""
        return self.coord_map.get((chrom, pos))


def _select_candidate_locus(
    call: RawVariantCall,
    candidates: Sequence[CanonicalLocus],
) -> CanonicalLocus | None:
    """Pick the matching biallelic locus when multiple variants share a coordinate."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    if call.rsid != ".":
        for cand in candidates:
            if cand.rsid == call.rsid:
                return cand

    # Match by alleles (direct or reverse-complement) for VCF or DTC observations.
    obs_bases = {a for a in call.alleles if a not in {"-", "0", "*"}}
    if obs_bases:
        for cand in candidates:
            canon_pair = {cand.ref, cand.alt}
            comp_pair = {complement_allele(cand.ref), complement_allele(cand.alt)}
            if obs_bases <= canon_pair or obs_bases <= comp_pair:
                return cand
    return candidates[0]


def _resolve_canonical_locus(
    call: RawVariantCall,
    source_build: str,
    manifest: ManifestProtocol,
    liftover: LiftoverMap | None,
) -> tuple[CanonicalLocus | None, bool]:
    """Map a parsed variant call onto a canonical GRCh38 locus."""
    if source_build == "GRCh37":
        if liftover is not None:
            lifted = liftover.lift(call.chrom, call.pos)
            if lifted is not None:
                candidates = manifest.get_all_by_coord(lifted[0], lifted[1])
                matched = _select_candidate_locus(call, candidates)
                if matched is not None:
                    return matched, True
        if call.rsid != ".":
            by_rsid = manifest.get_by_rsid(call.rsid)
            if by_rsid is not None:
                return by_rsid, True
        return None, False

    candidates = manifest.get_all_by_coord(call.chrom, call.pos)
    matched = _select_candidate_locus(call, candidates)
    if matched is not None:
        return matched, False
    if call.rsid != ".":
        return manifest.get_by_rsid(call.rsid), False
    return None, False


def _resolve_vcf_call(
    call: RawVariantCall,
    locus: CanonicalLocus,
) -> tuple[StateToken, bool]:
    """Harmonize a phased or unphased VCF GT call to canonical ref/alt orientation."""
    if call.gt_indices is None:
        return StateToken.MASK, False
    if call.is_indel or len(locus.ref) != 1 or len(locus.alt) != 1:
        return StateToken.INDEL, False

    gt = call.gt_indices
    vcf_ref = call.alleles[0]
    a0 = call.alleles[gt[0]]
    a1 = call.alleles[gt[1]] if len(gt) == 2 else a0

    # Verify alleles against canonical forward or reverse-complement alleles.
    canon_pair = {locus.ref, locus.alt}
    comp_ref = complement_allele(locus.ref)
    comp_alt = complement_allele(locus.alt)
    comp_pair = {comp_ref, comp_alt}

    if len(call.alleles) >= 2 and vcf_ref in canon_pair and {a0, a1} <= canon_pair:
        norm_a0, norm_a1 = a0, a1
        flipped = False
    elif len(call.alleles) >= 2 and vcf_ref in comp_pair and {a0, a1} <= comp_pair:
        norm_a0, norm_a1 = complement_allele(a0), complement_allele(a1)
        flipped = True
    else:
        return StateToken.MASK, False

    if norm_a0 == locus.ref and norm_a1 == locus.ref:
        return StateToken.HOM_REF, flipped
    if norm_a0 == locus.alt and norm_a1 == locus.alt:
        return StateToken.HOM_ALT, flipped
    if call.phased and len(gt) == 2:
        if norm_a0 == locus.ref and norm_a1 == locus.alt:
            return StateToken.HET_01, flipped
        if norm_a0 == locus.alt and norm_a1 == locus.ref:
            return StateToken.HET_10, flipped
    if {norm_a0, norm_a1} == canon_pair:
        return StateToken.HET_UNPHASED, flipped
    return StateToken.MASK, flipped


def _resolve_palindromic_flip(
    *,
    explicit_strand: Strand | None,
    observed_ref_af: float | None,
    canonical_ref_af: float,
    pal_policy: PalindromicPolicy,
    af_margin: float,
) -> bool | None:
    """Decide whether a palindromic homozygote needs complement flipping, or None if ambiguous."""
    if explicit_strand == "?":
        return None
    if explicit_strand == "+":
        return False
    if explicit_strand == "-":
        return True

    if observed_ref_af is not None:
        if abs(canonical_ref_af - 0.5) < af_margin:
            return None
        dist_forward = abs(observed_ref_af - canonical_ref_af)
        dist_flipped = abs(observed_ref_af - (1.0 - canonical_ref_af))
        return dist_flipped < dist_forward

    if pal_policy == "assume_forward" and abs(canonical_ref_af - 0.5) >= af_margin:
        return False
    return None


def _resolve_dtc_call(
    call: RawVariantCall,
    locus: CanonicalLocus,
    *,
    explicit_strand: Strand | None,
    observed_ref_af: float | None,
    pal_policy: PalindromicPolicy,
    af_margin: float,
) -> tuple[StateToken, bool, bool, bool]:
    """Harmonize a DTC call returning (token, flipped, pal_resolved, pal_masked)."""
    if "-" in call.alleles or "0" in call.alleles:
        return StateToken.MASK, False, False, False
    if call.is_indel or len(locus.ref) != 1 or len(locus.alt) != 1:
        return StateToken.INDEL, False, False, False

    a1 = call.alleles[0]
    a2 = call.alleles[1] if len(call.alleles) == 2 else a1
    obs_set = {a1, a2}
    canon_set = {locus.ref, locus.alt}

    if is_palindromic(locus.ref, locus.alt):
        if obs_set != canon_set and not obs_set <= canon_set:
            return StateToken.MASK, False, False, False
        if a1 != a2:
            # Palindromic heterozygotes carry dosage 1 identically on both strands.
            return StateToken.HET_UNPHASED, False, True, False

        flip_decision = _resolve_palindromic_flip(
            explicit_strand=explicit_strand,
            observed_ref_af=observed_ref_af,
            canonical_ref_af=locus.ref_af,
            pal_policy=pal_policy,
            af_margin=af_margin,
        )
        if flip_decision is None:
            return StateToken.MASK, False, False, True
        norm_a1 = complement_allele(a1) if flip_decision else a1
        token = StateToken.HOM_REF if norm_a1 == locus.ref else StateToken.HOM_ALT
        return token, flip_decision, True, False

    comp_set = {complement_allele(locus.ref), complement_allele(locus.alt)}
    if obs_set <= canon_set:
        norm_a1, norm_a2 = a1, a2
        flipped = False
    elif obs_set <= comp_set:
        norm_a1 = complement_allele(a1)
        norm_a2 = complement_allele(a2)
        flipped = True
    else:
        return StateToken.MASK, False, False, False

    if norm_a1 == locus.ref and norm_a2 == locus.ref:
        return StateToken.HOM_REF, flipped, False, False
    if norm_a1 == locus.alt and norm_a2 == locus.alt:
        return StateToken.HOM_ALT, flipped, False, False
    return StateToken.HET_UNPHASED, flipped, False, False


def harmonize_and_tokenize(
    parsed: ParsedInput,
    manifest: ManifestProtocol,
    *,
    liftover: LiftoverMap | None = None,
    pal_policy: PalindromicPolicy = "af_concordance",
    af_margin: float = 0.08,
    assumed_chip_mask: str | None = None,
    probe_strands: Mapping[str, Strand] | None = None,
    observed_ref_afs: Mapping[str, float] | None = None,
    masked_loci_indices: AbstractSet[int] | None = None,
    logger: StructuredLogger | None = None,
) -> TokenizedGenome:
    """Project validated variant calls onto canonical GRCh38 loci and factorized tokens."""
    ordered_loci = manifest.loci()
    total_loci = len(ordered_loci)

    states = [int(StateToken.UNPROBED)] * total_loci
    probed_mask = [False] * total_loci

    strand_flipped_loci = 0
    palindromic_resolved = 0
    palindromic_masked = 0
    lifted_loci = 0
    off_panel_rows = 0

    for call in parsed.calls:
        locus, was_lifted = _resolve_canonical_locus(call, parsed.source_build, manifest, liftover)
        if locus is None:
            off_panel_rows += 1
            continue

        if was_lifted:
            lifted_loci += 1

        idx = locus.locus_index
        probed_mask[idx] = True

        if call.gt_indices is not None or parsed.vendor == "vcf":
            token, flipped = _resolve_vcf_call(call, locus)
            if flipped:
                strand_flipped_loci += 1
        else:
            explicit_strand = call.strand
            if explicit_strand is None and probe_strands is not None:
                explicit_strand = probe_strands.get(locus.rsid) or probe_strands.get(call.rsid)
            obs_af = call.observed_ref_af
            if obs_af is None and observed_ref_afs is not None:
                obs_af = observed_ref_afs.get(locus.rsid)
                if obs_af is None:
                    obs_af = observed_ref_afs.get(call.rsid)
            token, flipped, pal_ok, pal_ambig = _resolve_dtc_call(
                call,
                locus,
                explicit_strand=explicit_strand,
                observed_ref_af=obs_af,
                pal_policy=pal_policy,
                af_margin=af_margin,
            )
            if flipped:
                strand_flipped_loci += 1
            if pal_ok:
                palindromic_resolved += 1
            if pal_ambig:
                palindromic_masked += 1

        states[idx] = int(token)

    # Distinguish [UNPROBED] array gaps from probed-but-missing [MASK] loci.
    if assumed_chip_mask is not None:
        for locus in ordered_loci:
            idx = locus.locus_index
            if not probed_mask[idx] and locus.chip_masks.get(assumed_chip_mask, False):
                probed_mask[idx] = True
                states[idx] = int(StateToken.MASK)

    if masked_loci_indices:
        for idx in masked_loci_indices:
            if 0 <= idx < total_loci and probed_mask[idx]:
                states[idx] = int(StateToken.MASK)

    probed_count = sum(1 for flag in probed_mask if flag)
    unprobed_count = total_loci - probed_count
    masked_count = sum(1 for state in states if state == int(StateToken.MASK))
    indel_count = sum(1 for state in states if state == int(StateToken.INDEL))

    stats = TokenizationStats(
        vendor=parsed.vendor,
        source_build=parsed.source_build,
        input_sha256=parsed.input_sha256,
        total_input_rows=parsed.total_rows,
        total_manifest_loci=total_loci,
        probed_loci=probed_count,
        unprobed_loci=unprobed_count,
        masked_loci=masked_count,
        indel_loci=indel_count,
        strand_flipped_loci=strand_flipped_loci,
        palindromic_resolved=palindromic_resolved,
        palindromic_masked=palindromic_masked,
        lifted_loci=lifted_loci,
        off_panel_rows=off_panel_rows,
    )

    if logger is not None:
        logger.info(
            "Harmonized and tokenized genome",
            vendor=stats.vendor,
            probed=stats.probed_loci,
            unprobed=stats.unprobed_loci,
            masked=stats.masked_loci,
            flipped=stats.strand_flipped_loci,
            lifted=stats.lifted_loci,
        )

    return TokenizedGenome(
        locus_indices=tuple(locus.locus_index for locus in ordered_loci),
        chrom_ids=tuple(CHROM_TO_ID[locus.chrom] for locus in ordered_loci),
        bp=tuple(locus.bp for locus in ordered_loci),
        norm_bp=tuple(normalize_bp(locus.chrom, locus.bp) for locus in ordered_loci),
        cm=tuple(locus.cm for locus in ordered_loci),
        ref_alleles=tuple(int(encode_allele(locus.ref)) for locus in ordered_loci),
        alt_alleles=tuple(int(encode_allele(locus.alt)) for locus in ordered_loci),
        states=tuple(states),
        probed_mask=tuple(probed_mask),
        stats=stats,
    )
