"""High-level SNPTokenizer interface for cross-chip DTC and VCF encoding."""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from genoformer.logger import StructuredLogger
from genoformer.tokenizer.harmonize import (
    ExternalManifestProtocol,
    LiftoverMap,
    ManifestProtocol,
    adapt_manifest,
    harmonize_and_tokenize,
)
from genoformer.tokenizer.parsers import (
    VendorArg,
    detect_vendor_format,
    parse_dtc_file,
    parse_vcf_file,
)
from genoformer.tokenizer.validation import BoundaryLimits
from genoformer.tokenizer.vocab import GenomeBuild, PalindromicPolicy, Strand, TokenizedGenome


class TokenizerConfig(BaseModel):
    """Configuration and boundary limits for SNPTokenizer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    palindromic_policy: PalindromicPolicy = "af_concordance"
    af_ambiguity_margin: float = Field(default=0.08, ge=0.0, lt=0.5)
    max_file_bytes: int = Field(default=256 * 1024 * 1024, gt=0)
    max_decompressed_bytes: int = Field(default=512 * 1024 * 1024, gt=0)
    max_rows: int = Field(default=10_000_000, gt=0)
    max_line_length: int = Field(default=65_536, gt=0)
    max_allele_length: int = Field(default=256, gt=0)
    max_rsid_length: int = Field(default=64, gt=0)
    allowed_root: Path | None = None

    def to_limits(self) -> BoundaryLimits:
        """Convert Pydantic configuration into immutable parser BoundaryLimits."""
        return BoundaryLimits(
            max_file_bytes=self.max_file_bytes,
            max_decompressed_bytes=self.max_decompressed_bytes,
            max_rows=self.max_rows,
            max_line_length=self.max_line_length,
            max_allele_length=self.max_allele_length,
            max_rsid_length=self.max_rsid_length,
        )


class SNPTokenizer:
    """Cross-chip DTC and VCF tokenizer emitting factorized GRCh38 SNP tensors."""

    def __init__(
        self,
        manifest: ManifestProtocol | ExternalManifestProtocol,
        *,
        config: TokenizerConfig | None = None,
        liftover: LiftoverMap | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        self.manifest: ManifestProtocol = adapt_manifest(manifest)
        self.config = config or TokenizerConfig()
        self.liftover = liftover
        self.logger = logger or StructuredLogger("genoformer.tokenizer")

    def encode_dtc(
        self,
        path: Path,
        *,
        vendor: VendorArg = "auto",
        source_build: GenomeBuild | None = None,
        assumed_chip_mask: str | None = None,
        probe_strands: Mapping[str, Strand] | None = None,
        observed_ref_afs: Mapping[str, float] | None = None,
        masked_loci_indices: AbstractSet[int] | None = None,
    ) -> TokenizedGenome:
        """Parse, validate, harmonize, and tokenize a DTC microarray raw file."""
        parsed = parse_dtc_file(
            path,
            vendor=vendor,
            source_build=source_build,
            limits=self.config.to_limits(),
            allowed_root=self.config.allowed_root,
            logger=self.logger,
        )
        return harmonize_and_tokenize(
            parsed,
            self.manifest,
            liftover=self.liftover,
            pal_policy=self.config.palindromic_policy,
            af_margin=self.config.af_ambiguity_margin,
            assumed_chip_mask=assumed_chip_mask,
            probe_strands=probe_strands,
            observed_ref_afs=observed_ref_afs,
            masked_loci_indices=masked_loci_indices,
            logger=self.logger,
        )

    def encode_vcf(
        self,
        path: Path,
        *,
        sample_id: str | None = None,
        source_build: GenomeBuild | None = None,
        assumed_chip_mask: str | None = None,
        masked_loci_indices: AbstractSet[int] | None = None,
    ) -> TokenizedGenome:
        """Parse, validate, harmonize, and tokenize a VCF or VCF.GZ sample."""
        parsed = parse_vcf_file(
            path,
            sample_id=sample_id,
            source_build=source_build,
            limits=self.config.to_limits(),
            allowed_root=self.config.allowed_root,
            logger=self.logger,
        )
        return harmonize_and_tokenize(
            parsed,
            self.manifest,
            liftover=self.liftover,
            pal_policy=self.config.palindromic_policy,
            af_margin=self.config.af_ambiguity_margin,
            assumed_chip_mask=assumed_chip_mask,
            masked_loci_indices=masked_loci_indices,
            logger=self.logger,
        )

    def encode(
        self,
        path: Path,
        *,
        vendor: VendorArg | None = None,
        sample_id: str | None = None,
        source_build: GenomeBuild | None = None,
        assumed_chip_mask: str | None = None,
        probe_strands: Mapping[str, Strand] | None = None,
        observed_ref_afs: Mapping[str, float] | None = None,
        masked_loci_indices: AbstractSet[int] | None = None,
    ) -> TokenizedGenome:
        """Auto-detect DTC or VCF format and return a factorized TokenizedGenome."""
        detected_vendor, _ = detect_vendor_format(
            path,
            limits=self.config.to_limits(),
            allowed_root=self.config.allowed_root,
        )
        if detected_vendor == "vcf" and (vendor is None or vendor == "auto"):
            return self.encode_vcf(
                path,
                sample_id=sample_id,
                source_build=source_build,
                assumed_chip_mask=assumed_chip_mask,
                masked_loci_indices=masked_loci_indices,
            )
        return self.encode_dtc(
            path,
            vendor=vendor or "auto",
            source_build=source_build,
            assumed_chip_mask=assumed_chip_mask,
            probe_strands=probe_strands,
            observed_ref_afs=observed_ref_afs,
            masked_loci_indices=masked_loci_indices,
        )


Tokenizer = SNPTokenizer
