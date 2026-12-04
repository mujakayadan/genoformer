"""Factorized SNP token vocabulary, GRCh38 coordinates, and domain types."""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

VendorChip = Literal[
    "23andme_v3",
    "23andme_v4",
    "23andme_v5",
    "ancestrydna_v1",
    "ancestrydna_v2",
    "ftdna",
    "vcf",
]
GenomeBuild = Literal["GRCh37", "GRCh38"]
Strand = Literal["+", "-", "?"]
PalindromicPolicy = Literal["af_concordance", "assume_forward", "strict"]

# Primary GRCh38.p14 assembly chromosome lengths (in base pairs).
GRCh38_CHROM_LENGTHS: dict[str, int] = {
    "1": 248_956_422,
    "2": 242_193_529,
    "3": 198_295_559,
    "4": 190_214_555,
    "5": 181_538_259,
    "6": 170_805_979,
    "7": 159_345_973,
    "8": 145_138_636,
    "9": 138_394_717,
    "10": 133_797_422,
    "11": 135_086_622,
    "12": 133_275_309,
    "13": 114_364_328,
    "14": 107_043_718,
    "15": 101_991_189,
    "16": 90_338_345,
    "17": 83_257_441,
    "18": 80_373_285,
    "19": 58_617_616,
    "20": 64_444_167,
    "21": 46_709_983,
    "22": 50_818_468,
    "X": 156_040_895,
    "Y": 57_227_415,
    "MT": 16_569,
}

CANONICAL_CHROMS: tuple[str, ...] = tuple(GRCh38_CHROM_LENGTHS.keys())
CHROM_TO_ID: dict[str, int] = {chrom: idx + 1 for idx, chrom in enumerate(CANONICAL_CHROMS)}
ID_TO_CHROM: dict[int, str] = {idx + 1: chrom for idx, chrom in enumerate(CANONICAL_CHROMS)}


class StateToken(IntEnum):
    """Discrete genotype, phase, indel, mask, and unprobed token IDs."""

    HOM_REF = 0
    HET_UNPHASED = 1
    HOM_ALT = 2
    HET_01 = 3
    HET_10 = 4
    INDEL = 5
    MASK = 6
    UNPROBED = 7


STATE_VOCAB: tuple[str, ...] = (
    "0/0",
    "0/1",
    "1/1",
    "0|1",
    "1|0",
    "INDEL",
    "[MASK]",
    "[UNPROBED]",
)

STATE_TOKEN_TO_STR: dict[StateToken, str] = {
    StateToken(idx): label for idx, label in enumerate(STATE_VOCAB)
}


class AlleleCode(IntEnum):
    """Discrete allele vocabulary for factorized ref/alt locus embeddings."""

    A = 0
    C = 1
    G = 2
    T = 3
    INDEL = 4


_ALLELE_STR_TO_CODE: dict[str, AlleleCode] = {
    "A": AlleleCode.A,
    "C": AlleleCode.C,
    "G": AlleleCode.G,
    "T": AlleleCode.T,
}

BASE_COMPLEMENT: dict[str, str] = {
    "A": "T",
    "T": "A",
    "C": "G",
    "G": "C",
}


def complement_allele(allele: str) -> str:
    """Return the reverse-complement sequence for a DNA allele string."""
    upper = allele.upper()
    if len(upper) == 1:
        return BASE_COMPLEMENT.get(upper, upper)
    return "".join(BASE_COMPLEMENT.get(base, base) for base in reversed(upper))


def is_palindromic(ref: str, alt: str) -> bool:
    """Return True when biallelic alleles are self-complementary (A/T or C/G)."""
    pair = {ref.upper(), alt.upper()}
    return pair in ({"A", "T"}, {"C", "G"})


def encode_allele(allele: str) -> AlleleCode:
    """Map an allele string to its discrete AlleleCode."""
    return _ALLELE_STR_TO_CODE.get(allele.upper(), AlleleCode.INDEL)


def normalize_bp(chrom: str, bp: int) -> float:
    """Normalize a 1-based GRCh38 physical coordinate into [0.0, 1.0]."""
    chrom_len = GRCh38_CHROM_LENGTHS[chrom]
    return bp / float(chrom_len)


@dataclass(frozen=True, slots=True)
class RawVariantCall:
    """Normalized variant observation parsed from a DTC export or VCF record."""

    rsid: str
    chrom: str
    pos: int
    alleles: tuple[str, ...]
    phased: bool = False
    gt_indices: tuple[int, ...] | None = None
    is_indel: bool = False
    strand: Strand | None = None
    observed_ref_af: float | None = None
    line_number: int = 0


@dataclass(frozen=True, slots=True)
class CanonicalLocus:
    """One canonical GRCh38 biallelic locus in the union manifest."""

    locus_index: int
    chrom: str
    bp: int
    cm: float
    ref: str
    alt: str
    rsid: str = "."
    ref_af: float = 0.5
    chip_masks: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TokenizationStats:
    """Summary counters emitted alongside a tokenized genome."""

    vendor: str
    source_build: GenomeBuild
    input_sha256: str
    total_input_rows: int
    total_manifest_loci: int
    probed_loci: int
    unprobed_loci: int
    masked_loci: int
    indel_loci: int
    strand_flipped_loci: int
    palindromic_resolved: int
    palindromic_masked: int
    lifted_loci: int
    off_panel_rows: int


@dataclass(frozen=True, slots=True)
class TokenizedGenome:
    """Factorized SNP token representation decoupling coordinates from state IDs."""

    locus_indices: tuple[int, ...]
    chrom_ids: tuple[int, ...]
    bp: tuple[int, ...]
    norm_bp: tuple[float, ...]
    cm: tuple[float, ...]
    ref_alleles: tuple[int, ...]
    alt_alleles: tuple[int, ...]
    states: tuple[int, ...]
    probed_mask: tuple[bool, ...]
    stats: TokenizationStats

    def __len__(self) -> int:
        return len(self.states)

    def state_labels(self) -> tuple[str, ...]:
        """Return human-readable vocabulary strings for each token position."""
        return tuple(STATE_VOCAB[state_id] for state_id in self.states)

    def to_factorized_dict(self) -> dict[str, object]:
        """Return a serializable factorized dictionary decoupling loci and states."""
        return {
            "locus_indices": list(self.locus_indices),
            "chrom_ids": list(self.chrom_ids),
            "bp": list(self.bp),
            "norm_bp": list(self.norm_bp),
            "cm": list(self.cm),
            "ref_alleles": list(self.ref_alleles),
            "alt_alleles": list(self.alt_alleles),
            "states": list(self.states),
            "probed_mask": list(self.probed_mask),
            "stats": {
                "vendor": self.stats.vendor,
                "source_build": self.stats.source_build,
                "input_sha256": self.stats.input_sha256,
                "total_input_rows": self.stats.total_input_rows,
                "total_manifest_loci": self.stats.total_manifest_loci,
                "probed_loci": self.stats.probed_loci,
                "unprobed_loci": self.stats.unprobed_loci,
                "masked_loci": self.stats.masked_loci,
                "indel_loci": self.stats.indel_loci,
                "strand_flipped_loci": self.stats.strand_flipped_loci,
                "palindromic_resolved": self.stats.palindromic_resolved,
                "palindromic_masked": self.stats.palindromic_masked,
                "lifted_loci": self.stats.lifted_loci,
                "off_panel_rows": self.stats.off_panel_rows,
            },
        }
