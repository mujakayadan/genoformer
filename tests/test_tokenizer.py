"""Comprehensive tests for cross-chip DTC/VCF parsing, boundary validation, and parity."""

import gzip
import json
from io import StringIO
from pathlib import Path

import pytest

from genoformer.logger import StructuredLogger
from genoformer.manifest import (
    CanonicalManifest,
    GeneticMap,
    GeneticMapPoint,
    ManifestBuilder,
    RawVariant,
    VariantSource,
)
from genoformer.tokenizer import (
    CHROM_TO_ID,
    STATE_VOCAB,
    AlleleCode,
    CanonicalLocus,
    GRCh38_CHROM_LENGTHS,
    InMemoryManifest,
    LiftoverMap,
    SNPTokenizer,
    StateToken,
    TokenizerConfig,
    TokenizerValidationError,
    complement_allele,
    detect_vendor_format,
)


def _sample_manifest() -> InMemoryManifest:
    """Build a compact deterministic GRCh38 canonical union manifest."""
    loci = [
        # chr1: non-palindromic A/G (shared across 23andMe v5 & AncestryDNA v2)
        CanonicalLocus(
            locus_index=0,
            chrom="1",
            bp=1_000_100,
            cm=1.05,
            ref="A",
            alt="G",
            rsid="rs1001",
            ref_af=0.75,
            chip_masks={"23andme_v5": True, "ancestrydna_v2": True, "ftdna": True},
        ),
        # chr1: non-palindromic C/T (23andMe v5 only)
        CanonicalLocus(
            locus_index=1,
            chrom="1",
            bp=1_050_200,
            cm=1.12,
            ref="C",
            alt="T",
            rsid="rs1002",
            ref_af=0.60,
            chip_masks={"23andme_v5": True, "ancestrydna_v2": False, "ftdna": True},
        ),
        # chr1: palindromic A/T with asymmetric 1000G ref_af=0.85 (shared)
        CanonicalLocus(
            locus_index=2,
            chrom="1",
            bp=1_200_300,
            cm=1.30,
            ref="A",
            alt="T",
            rsid="rs1003",
            ref_af=0.85,
            chip_masks={"23andme_v5": True, "ancestrydna_v2": True, "ftdna": False},
        ),
        # chr2: palindromic C/G near 50/50 MAF ref_af=0.50 (AncestryDNA v2 only)
        CanonicalLocus(
            locus_index=3,
            chrom="2",
            bp=2_500_400,
            cm=2.45,
            ref="C",
            alt="G",
            rsid="rs1004",
            ref_af=0.50,
            chip_masks={"23andme_v5": False, "ancestrydna_v2": True, "ftdna": True},
        ),
        # chr22: indel marker (shared)
        CanonicalLocus(
            locus_index=4,
            chrom="22",
            bp=16_050_000,
            cm=12.10,
            ref="AT",
            alt="A",
            rsid="rs1005",
            ref_af=0.90,
            chip_masks={"23andme_v5": True, "ancestrydna_v2": True, "ftdna": True},
        ),
        # chrX: non-palindromic G/A (shared, haploid/hemizygous capable)
        CanonicalLocus(
            locus_index=5,
            chrom="X",
            bp=10_000_500,
            cm=8.50,
            ref="G",
            alt="A",
            rsid="rs1006",
            ref_af=0.70,
            chip_masks={"23andme_v5": True, "ancestrydna_v2": True, "ftdna": True},
        ),
        # chrMT: non-palindromic T/C (shared)
        CanonicalLocus(
            locus_index=6,
            chrom="MT",
            bp=7_028,
            cm=0.0,
            ref="T",
            alt="C",
            rsid="rs1007",
            ref_af=0.80,
            chip_masks={"23andme_v5": True, "ancestrydna_v2": True, "ftdna": False},
        ),
    ]
    return InMemoryManifest(loci)


def test_state_vocabulary_and_factorized_structure(tmp_path: Path) -> None:
    assert STATE_VOCAB == (
        "0/0",
        "0/1",
        "1/1",
        "0|1",
        "1|0",
        "INDEL",
        "[MASK]",
        "[UNPROBED]",
    )
    assert StateToken.MASK != StateToken.UNPROBED

    manifest = _sample_manifest()
    vcf_path = tmp_path / "sample.vcf"
    vcf_path.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##reference=GRCh38",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878",
                "chr1\t1000100\trs1001\tA\tG\t.\tPASS\t.\tGT\t0|1",
                "chr1\t1050200\trs1002\tC\tT\t.\tPASS\t.\tGT\t1|0",
                "chr1\t1200300\trs1003\tA\tT\t.\tPASS\t.\tGT\t0|0",
                "chr2\t2500400\trs1004\tC\tG\t.\tPASS\t.\tGT\t./.",
                "chr22\t16050000\trs1005\tAT\tA\t.\tPASS\t.\tGT\t0/1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    log_stream = StringIO()
    logger = StructuredLogger("genoformer.tokenizer.test", stream=log_stream)
    tokenizer = SNPTokenizer(manifest, logger=logger)
    tokens = tokenizer.encode_vcf(vcf_path)

    assert len(tokens) == len(manifest)
    assert tokens.states == (
        int(StateToken.HET_01),
        int(StateToken.HET_10),
        int(StateToken.HOM_REF),
        int(StateToken.MASK),
        int(StateToken.INDEL),
        int(StateToken.UNPROBED),
        int(StateToken.UNPROBED),
    )
    assert tokens.state_labels() == (
        "0|1",
        "1|0",
        "0/0",
        "[MASK]",
        "INDEL",
        "[UNPROBED]",
        "[UNPROBED]",
    )
    assert tokens.probed_mask == (True, True, True, True, True, False, False)
    assert tokens.chrom_ids[0] == CHROM_TO_ID["1"]
    assert tokens.chrom_ids[5] == CHROM_TO_ID["X"]
    assert tokens.chrom_ids[6] == CHROM_TO_ID["MT"]
    assert tokens.norm_bp[0] == pytest.approx(1_000_100 / GRCh38_CHROM_LENGTHS["1"])
    assert tokens.ref_alleles[0] == int(AlleleCode.A)
    assert tokens.alt_alleles[0] == int(AlleleCode.G)
    assert tokens.ref_alleles[4] == int(AlleleCode.INDEL)

    as_dict = tokens.to_factorized_dict()
    assert as_dict["states"] == list(tokens.states)

    # Diagnostics went to logger stream (stderr equivalent) as structured JSON.
    records = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
    assert len(records) == 2
    assert all(rec["level"] == "INFO" for rec in records)


def test_cross_chip_parity_23andme_v5_ancestry_v2_ftdna_and_vcf(tmp_path: Path) -> None:
    """Same 1000G-style sample masked to 23andMe v5 vs AncestryDNA v2 emits identical tokens."""
    manifest = _sample_manifest()

    # GRCh37 coordinates shifted by +500 bp for liftover verification.
    liftover = LiftoverMap.from_pairs(
        {
            ("1", 999_600): ("1", 1_000_100),
            ("1", 1_049_700): ("1", 1_050_200),
            ("1", 1_199_800): ("1", 1_200_300),
            ("2", 2_499_900): ("2", 2_500_400),
            ("22", 16_049_500): ("22", 16_050_000),
            ("X", 9_999_500): ("X", 10_000_500),
            ("MT", 7_028): ("MT", 7_028),
        }
    )

    # 23andMe v5 (GRCh37): rs1001 is on minus strand (TC -> AG), rs1003 palindromic (TT -> AA via AF),
    # rs1005 indel (DI), rs1006 hemizygous X (G), rs1007 MT (C -> 1/1).
    p_23 = tmp_path / "sample_23andme_v5.txt"
    p_23.write_text(
        "\n".join(
            [
                "# This data file generated by 23andMe (Illumina GSA v5)",
                "# Reference human assembly build 37",
                "# rsid\tchromosome\tposition\tgenotype",
                "rs1001\t1\t999600\tTC",
                "rs1002\t1\t1049700\tCC",
                "rs1003\t1\t1199800\tTT",
                "rs1005\t22\t16049500\tDI",
                "rs1006\tX\t9999500\tG",
                "rs1007\tMT\t7028\tC",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # AncestryDNA v2 (GRCh38): rs1001 on plus strand (AG), rs1003 on plus strand (AA),
    # rs1004 palindromic 50/50 -> [MASK], rs1005 indel (D/I), chr23=X, chr26=MT.
    p_anc = tmp_path / "sample_ancestry_v2.txt"
    p_anc.write_text(
        "\n".join(
            [
                "#AncestryDNA raw data download",
                "#array_version: V2.0 GRCh38",
                "rsid\tchromosome\tposition\tallele1\tallele2",
                "rs1001\t1\t1000100\tA\tG",
                "rs1003\t1\t1200300\tA\tA",
                "rs1004\t2\t2500400\tC\tC",
                "rs1005\t22\t16050000\tD\tI",
                "rs1006\t23\t10000500\tG\tG",
                "rs1007\t26\t7028\tC\tC",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # FamilyTreeDNA CSV (GRCh38)
    p_ftdna = tmp_path / "sample_ftdna.csv"
    p_ftdna.write_text(
        "\n".join(
            [
                "# FamilyTreeDNA raw export GRCh38",
                "RSID,CHROMOSOME,POSITION,RESULT",
                '"rs1001","1","1000100","AG"',
                '"rs1002","1","1050200","CC"',
                '"rs1004","2","2500400","CG"',  # palindromic het is always unambiguous 0/1!
                '"rs1005","22","16050000","II"',
                '"rs1006","X","10000500","GG"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tokenizer = SNPTokenizer(manifest, liftover=liftover)

    # Supply observed cohort ref_af for rs1003: 23andMe probe is minus-strand (observed_ref_af=0.14
    # matches 1 - 0.85 = 0.15), AncestryDNA probe is plus-strand (observed_ref_af=0.84 matches 0.85).
    tok_23 = tokenizer.encode_dtc(p_23, observed_ref_afs={"rs1003": 0.14})
    tok_anc = tokenizer.encode_dtc(p_anc, observed_ref_afs={"rs1003": 0.84, "rs1004": 0.50})
    tok_ftdna = tokenizer.encode_dtc(p_ftdna)

    assert tok_23.stats.vendor == "23andme_v5"
    assert tok_anc.stats.vendor == "ancestrydna_v2"
    assert tok_ftdna.stats.vendor == "ftdna"
    assert tok_23.stats.lifted_loci == 6
    assert tok_23.stats.strand_flipped_loci == 2  # rs1001 (non-pal) + rs1003 (palindromic flipped)

    # Exact parity at ALL overlapping probed loci between 23andMe v5 and AncestryDNA v2:
    overlap_indices = [
        idx for idx in range(len(manifest)) if tok_23.probed_mask[idx] and tok_anc.probed_mask[idx]
    ]
    assert overlap_indices == [0, 2, 4, 5, 6]
    for idx in overlap_indices:
        assert tok_23.states[idx] == tok_anc.states[idx]

    # Non-overlapping loci properly distinguish [UNPROBED] vs [MASK]:
    assert tok_23.states[3] == int(StateToken.UNPROBED)  # rs1004 not on 23andMe v5
    assert tok_anc.states[1] == int(StateToken.UNPROBED)  # rs1002 not on AncestryDNA v2
    assert tok_anc.states[3] == int(StateToken.MASK)  # rs1004 50/50 palindromic homozygote masked
    assert tok_ftdna.states[3] == int(StateToken.HET_UNPHASED)  # rs1004 het C/G is unambiguous

    # Bit-identical determinism across repeated runs:
    tok_23_repeat = tokenizer.encode_dtc(p_23, observed_ref_afs={"rs1003": 0.14})
    assert tok_23 == tok_23_repeat


def test_dtc_v3_v4_ancestry_v1_and_vcf_gz_and_chip_gap_masking(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    tokenizer = SNPTokenizer(manifest)

    p_23_v3 = tmp_path / "v3.txt"
    p_23_v3.write_text(
        "# 23andMe v3 GRCh38\nrs1001\t1\t1000100\t--\nrs1002\t1\t1050200\tCT\n",
        encoding="utf-8",
    )
    v3_vendor, v3_build = detect_vendor_format(p_23_v3)
    assert v3_vendor == "23andme_v3"
    assert v3_build == "GRCh38"

    # With assumed_chip_mask="23andme_v5", unsubmitted on-chip loci become [MASK], off-chip stay [UNPROBED].
    tok_v3 = tokenizer.encode(p_23_v3, assumed_chip_mask="23andme_v5", masked_loci_indices={1})
    assert tok_v3.states[0] == int(StateToken.MASK)  # explicit '--' no-call
    assert tok_v3.states[1] == int(StateToken.MASK)  # MLM masked
    assert tok_v3.states[2] == int(StateToken.MASK)  # on 23andme_v5 mask, omitted -> [MASK]
    assert tok_v3.states[3] == int(StateToken.UNPROBED)  # off 23andme_v5 mask -> [UNPROBED]

    p_anc_v1 = tmp_path / "anc_v1.txt"
    p_anc_v1.write_text(
        "#AncestryDNA raw data download V1.0 GRCh38\n"
        "rsid\tchromosome\tposition\tallele1\tallele2\n"
        "rs1001\t1\t1000100\t0\t0\n"
        "rs1002\t1\t1050200\tT\tT\n",
        encoding="utf-8",
    )
    anc1_vendor, _ = detect_vendor_format(p_anc_v1)
    assert anc1_vendor == "ancestrydna_v1"
    tok_anc1 = tokenizer.encode(p_anc_v1)
    assert tok_anc1.states[0] == int(StateToken.MASK)
    assert tok_anc1.states[1] == int(StateToken.HOM_ALT)

    # Gzipped multi-sample VCF with swapped REF/ALT and reverse-strand contig.
    vcf_gz = tmp_path / "cohort.vcf.gz"
    vcf_text = (
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
        "1\t1000100\trs1001\tG\tA\t.\tPASS\t.\tGT\t0|1\t1/1\n"
        "1\t1050200\trs1002\tG\tA\t.\tPASS\t.\tGT\t0/0\t0|1\n"
    )
    with gzip.open(vcf_gz, "wt", encoding="utf-8") as handle:
        handle.write(vcf_text)

    tok_s1 = tokenizer.encode(vcf_gz, sample_id="S1")
    tok_s2 = tokenizer.encode_vcf(vcf_gz, sample_id="S2")
    # S1: rs1001 has swapped REF=G, ALT=A with GT=0|1 (G|A) -> canonical (ref=A, alt=G) 1|0!
    assert tok_s1.states[0] == int(StateToken.HET_10)
    # S1: rs1002 is reverse strand (G/A -> comp C/T) GT=0/0 -> 0/0!
    assert tok_s1.states[1] == int(StateToken.HOM_REF)
    # S2: rs1001 swapped 1/1 -> A/A -> canonical 0/0!
    assert tok_s2.states[0] == int(StateToken.HOM_REF)
    assert tok_s2.states[1] == int(StateToken.HET_01)


def test_boundary_validation_rejects_traversal_oversized_and_gzip_bomb(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("# 23andMe GRCh38\nrs1001\t1\t1000100\tAA\n", encoding="utf-8")

    tokenizer = SNPTokenizer(
        manifest,
        config=TokenizerConfig(
            allowed_root=allowed_dir,
            max_file_bytes=200,
            max_decompressed_bytes=256,
            max_rows=5,
            max_line_length=128,
        ),
    )

    # Path traversal outside allowed_root
    traversal = allowed_dir / ".." / "outside.txt"
    with pytest.raises(TokenizerValidationError, match="escapes allowed root"):
        tokenizer.encode_dtc(traversal)

    # Null byte in path
    with pytest.raises(TokenizerValidationError, match="null bytes"):
        tokenizer.encode_dtc(allowed_dir / "bad\x00.txt")

    # Directory instead of file
    with pytest.raises(TokenizerValidationError, match="not a regular file"):
        tokenizer.encode_dtc(allowed_dir)

    # Empty file
    empty_file = allowed_dir / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(TokenizerValidationError, match="empty"):
        tokenizer.encode_dtc(empty_file)

    # File size limit exceeded
    oversized = allowed_dir / "oversized.txt"
    oversized.write_text("A" * 300, encoding="utf-8")
    with pytest.raises(TokenizerValidationError, match="exceeds limit"):
        tokenizer.encode_dtc(oversized)

    # Gzip bomb / decompressed byte cap
    bomb = allowed_dir / "bomb.vcf.gz"
    with gzip.open(bomb, "wt", encoding="utf-8") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        handle.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n")
        for idx in range(20):
            handle.write(f"1\t{1000 + idx}\trs{idx}\tA\tG\t.\tPASS\t.\tGT\t0/0\n")
    with pytest.raises(TokenizerValidationError, match="exceeds"):
        tokenizer.encode_vcf(bomb)

    # Row limit exceeded (<= 256 bytes, > 5 rows)
    many_rows = allowed_dir / "many.txt"
    many_rows.write_text(
        "\n".join(f"rs{i}\t1\t{100 + i}\tAA" for i in range(10)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TokenizerValidationError, match="row count exceeds"):
        tokenizer.encode_dtc(many_rows)

    # Corrupt gzip stream
    bad_gz = allowed_dir / "corrupt.vcf.gz"
    bad_gz.write_bytes(b"\x1f\x8b\x08\x00not-valid-gzip-data")
    with pytest.raises(TokenizerValidationError, match="corrupt gzip"):
        tokenizer.encode_vcf(bad_gz)

    # Oversized single line without newline
    long_line = allowed_dir / "long_line.txt"
    long_line.write_text("rs1001\t1\t1000100\t" + ("A" * 180), encoding="utf-8")
    with pytest.raises(TokenizerValidationError, match="maximum length"):
        tokenizer.encode_dtc(long_line)

    # Invalid UTF-8 bytes
    binary_file = allowed_dir / "binary.txt"
    binary_file.write_bytes(b"\xff\xfe\xfd\x00\x80")
    with pytest.raises(TokenizerValidationError, match="UTF-8"):
        tokenizer.encode_dtc(binary_file)


@pytest.mark.parametrize(
    "bad_row",
    [
        "rs1001\tchrUn\t1000100\tAA",
        "rs1001\t1\t0\tAA",
        "rs1001\t1\t-5\tAA",
        "rs1001\t1\t999999999\tAA",
        "rs1001\t1\t1000100\tAX",
        "rs1001\t1\t1000100\tA;DROP",
        "rs1001\t1\t1000100\tACG",
        "bad rsid\t1\t1000100\tAA",
        "rs1001\t1\t1000100",
        "rs1001\t1\t1000100\tAA\textra",
    ],
)
def test_fuzz_malformed_dtc_rows_rejected_cleanly(tmp_path: Path, bad_row: str) -> None:
    manifest = _sample_manifest()
    tokenizer = SNPTokenizer(manifest)
    bad_file = tmp_path / "malformed.txt"
    bad_file.write_text(f"# 23andMe GRCh38\n{bad_row}\n", encoding="utf-8")

    with pytest.raises(TokenizerValidationError):
        tokenizer.encode_dtc(bad_file)


def test_palindromic_policies_and_vcf_error_cases(tmp_path: Path) -> None:
    manifest = _sample_manifest()

    p_pal = tmp_path / "pal.txt"
    p_pal.write_text(
        "# 23andMe GRCh38\nrs1003\t1\t1200300\tAA\nrs1004\t2\t2500400\tCC\n",
        encoding="utf-8",
    )

    # Strict/default without AF or strand masks both palindromic homozygotes.
    tok_strict = SNPTokenizer(manifest, config=TokenizerConfig(palindromic_policy="strict"))
    res_strict = tok_strict.encode_dtc(p_pal)
    assert res_strict.states[2] == int(StateToken.MASK)
    assert res_strict.states[3] == int(StateToken.MASK)
    assert res_strict.stats.palindromic_masked == 2

    # assume_forward resolves rs1003 (ref_af=0.85) but masks rs1004 (ref_af=0.50).
    tok_fwd = SNPTokenizer(manifest, config=TokenizerConfig(palindromic_policy="assume_forward"))
    res_fwd = tok_fwd.encode_dtc(p_pal)
    assert res_fwd.states[2] == int(StateToken.HOM_REF)
    assert res_fwd.states[3] == int(StateToken.MASK)

    # Explicit unknown strand '?' forces [MASK] even with assume_forward.
    res_unknown_strand = tok_fwd.encode_dtc(p_pal, probe_strands={"rs1003": "?"})
    assert res_unknown_strand.states[2] == int(StateToken.MASK)

    # Missing sample_id in VCF raises TokenizerValidationError.
    vcf_path = tmp_path / "bad_sample.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
        "1\t1000100\trs1001\tA\tG\t.\tPASS\t.\tGT\t0/0\n",
        encoding="utf-8",
    )
    with pytest.raises(TokenizerValidationError, match="not found"):
        tok_strict.encode_vcf(vcf_path, sample_id="MISSING")

    # Invalid VCF GT index raises TokenizerValidationError.
    bad_gt_vcf = tmp_path / "bad_gt.vcf"
    bad_gt_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
        "1\t1000100\trs1001\tA\tG\t.\tPASS\t.\tGT\t0/5\n",
        encoding="utf-8",
    )
    with pytest.raises(TokenizerValidationError, match="out of bounds"):
        tok_strict.encode_vcf(bad_gt_vcf)


def test_complement_helper() -> None:
    assert complement_allele("A") == "T"
    assert complement_allele("ACG") == "CGT"


def test_grch37_rsid_fallback_and_multiallelic_vcf_and_vendor_errors(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    assert manifest.chip_mask("23andme_v5") == (True, True, True, False, True, True, True)
    tokenizer = SNPTokenizer(manifest)

    # GRCh37 file without LiftoverMap resolves via rsID fallback.
    p_37 = tmp_path / "grch37_fallback.txt"
    p_37.write_text(
        "# 23andMe v4 build 37\nrs1001\t1\t999000\tGG\nrs999999\t1\t500000\tAA\n",
        encoding="utf-8",
    )
    tok_37 = tokenizer.encode_dtc(p_37)
    assert tok_37.stats.vendor == "23andme_v4"
    assert tok_37.stats.lifted_loci == 1
    assert tok_37.stats.off_panel_rows == 1
    assert tok_37.states[0] == int(StateToken.HOM_ALT)

    # Multiallelic VCF: 0/2 picking off-panel ALT allele masks cleanly; 0/0 resolves HOM_REF.
    multi_vcf = tmp_path / "multi.vcf"
    multi_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
        "1\t1000100\trs1001\tA\tG,T\t.\tPASS\t.\tGT\t0/2\t0/0\n",
        encoding="utf-8",
    )
    tok_m1 = tokenizer.encode_vcf(multi_vcf, sample_id="S1")
    tok_m2 = tokenizer.encode_vcf(multi_vcf, sample_id="S2")
    assert tok_m1.states[0] == int(StateToken.MASK)
    assert tok_m2.states[0] == int(StateToken.HOM_REF)

    # AncestryDNA & FTDNA malformed rows
    bad_anc = tmp_path / "bad_anc.txt"
    bad_anc.write_text(
        "#AncestryDNA raw data download\nrsid\tchromosome\tposition\tallele1\tallele2\nrs1\t1\t100\tA\tI\n",
        encoding="utf-8",
    )
    with pytest.raises(TokenizerValidationError, match="mixed indel/SNP"):
        tokenizer.encode_dtc(bad_anc)

    bad_ftdna = tmp_path / "bad_ftdna.csv"
    bad_ftdna.write_text(
        "RSID,CHROMOSOME,POSITION,RESULT\nrs1,1,100\n",
        encoding="utf-8",
    )
    with pytest.raises(TokenizerValidationError, match="expected 4 FTDNA CSV columns"):
        tokenizer.encode_dtc(bad_ftdna)


def test_external_canonical_manifest_adapter(tmp_path: Path) -> None:
    """SNPTokenizer consumes @manifest CanonicalManifest interface via CanonicalManifestAdapter."""

    class _ExtLocus:
        def __init__(
            self,
            locus_id: int,
            chrom: str,
            bp_grch38: int,
            cm: float,
            ref: str,
            alt: str,
            rsid: str | None,
            af: float | None,
        ) -> None:
            self.locus_id = locus_id
            self.chrom = chrom
            self.bp_grch38 = bp_grch38
            self.cm = cm
            self.ref = ref
            self.alt = alt
            self.rsid = rsid
            self.af = af

    class _ExtManifest:
        num_loci = 3
        chip_names = ("23andme_v5", "ancestrydna_v2")

        def __init__(self) -> None:
            self._loci = [
                _ExtLocus(0, "1", 1_000_100, 1.05, "A", "G", "rs1001a", 0.25),
                # Multi-allelic second split at same (1, 1_000_100)
                _ExtLocus(1, "1", 1_000_100, 1.05, "A", "C", "rs1001b", 0.30),
                # Palindromic A/T with alt_af = 0.15 => ref_af = 0.85
                _ExtLocus(2, "1", 1_200_300, 1.30, "A", "T", "rs1003", 0.15),
            ]

        def lookup_by_index(self, locus_id: int) -> _ExtLocus:
            return self._loci[locus_id]

        def lookup_by_position(self, chrom: str, bp_grch38: int) -> list[_ExtLocus]:
            return [loc for loc in self._loci if (loc.chrom, loc.bp_grch38) == (chrom, bp_grch38)]

        def lookup_by_rsid(self, rsid: str) -> _ExtLocus | None:
            for loc in self._loci:
                if loc.rsid == rsid:
                    return loc
            return None

        def has_chip_probe(self, locus_id: int, chip_name: str) -> bool:
            return chip_name == "23andme_v5" and locus_id in {0, 1, 2}

    dtc_path = tmp_path / "ext_23.txt"
    dtc_path.write_text(
        "# 23andMe GRCh38\n"
        "rs1001b\t1\t1000100\tAC\n"
        # Minus-strand TT with observed_ref_af=0.14 matches 1 - ref_af (1 - 0.85 = 0.15) -> flips to AA (0/0)
        "rs1003\t1\t1200300\tTT\n",
        encoding="utf-8",
    )
    tokenizer = SNPTokenizer(_ExtManifest())
    tokens = tokenizer.encode_dtc(dtc_path, observed_ref_afs={"rs1003": 0.14})
    assert len(tokens) == 3
    assert tokens.states == (
        int(StateToken.UNPROBED),
        int(StateToken.HET_UNPHASED),
        int(StateToken.HOM_REF),
    )
    assert tokens.stats.strand_flipped_loci == 1
    assert tokens.bp == (1_000_100, 1_000_100, 1_200_300)
    assert tokens.cm == (1.05, 1.05, 1.30)


def test_integration_with_real_canonical_manifest(tmp_path: Path) -> None:
    """End-to-end integration with genoformer.manifest.CanonicalManifest (Parquet + mmap)."""
    gmap = GeneticMap.from_points(
        [
            GeneticMapPoint("1", 500_000, 0.5),
            GeneticMapPoint("1", 2_000_000, 2.0),
            GeneticMapPoint("2", 1_000_000, 1.0),
            GeneticMapPoint("2", 3_000_000, 3.0),
            GeneticMapPoint("X", 5_000_000, 4.0),
            GeneticMapPoint("X", 15_000_000, 12.0),
        ]
    )

    # Multi-allelic splits at chr1:1_000_100 (A/G and A/C), palindromic A/T with alt_af=0.15
    # (so ref_af = 0.85), palindromic C/G with alt_af=0.50, and chrX SNP.
    v_shared_1 = RawVariant("1", 1_000_100, "A", "G", rsid="rs1001a", af=0.25)
    v_shared_2 = RawVariant("1", 1_000_100, "A", "C", rsid="rs1001b", af=0.30)
    v_pal_at = RawVariant("1", 1_200_300, "A", "T", rsid="rs1003", af=0.15)
    v_anc_only = RawVariant("2", 2_500_400, "C", "G", rsid="rs1004", af=0.50)
    v_chrx = RawVariant("X", 10_000_500, "G", "A", rsid="rs1006", af=0.30)

    builder = ManifestBuilder(gmap)
    built = builder.build(
        [
            VariantSource("1000g", [v_shared_1, v_shared_2, v_pal_at, v_anc_only, v_chrx]),
            VariantSource(
                "23andme_v5", [v_shared_1, v_shared_2, v_pal_at, v_chrx], chip_name="23andme_v5"
            ),
            VariantSource(
                "ancestrydna_v2",
                [v_shared_1, v_shared_2, v_pal_at, v_anc_only, v_chrx],
                chip_name="ancestrydna_v2",
            ),
            VariantSource("ftdna", [v_shared_1, v_anc_only], chip_name="ftdna"),
        ]
    )
    parquet_path = tmp_path / "canonical.parquet"
    built.save_parquet(parquet_path)
    built.close()

    with CanonicalManifest.load_parquet(parquet_path) as manifest:
        liftover = LiftoverMap.from_pairs(
            {
                ("1", 999_600): ("1", 1_000_100),
                ("1", 1_199_800): ("1", 1_200_300),
                ("X", 9_999_500): ("X", 10_000_500),
            }
        )
        tokenizer = SNPTokenizer(manifest, liftover=liftover)

        # 23andMe v5 (GRCh37): targets second multi-allelic split rs1001b (A/C -> TG on minus strand),
        # palindromic rs1003 (TT on minus strand -> flips to AA 0/0 via 1 - af = 0.85), and chrX.
        p_23 = tmp_path / "23v5.txt"
        p_23.write_text(
            "# 23andMe v5 build 37\n"
            "rs1001b\t1\t999600\tTG\n"
            "rs1003\t1\t1199800\tTT\n"
            "rs1006\tX\t9999500\tG\n",
            encoding="utf-8",
        )

        # AncestryDNA v2 (GRCh38): same sample on plus strand, omits rs1001a (on chip -> [MASK] if
        # assumed_chip_mask set, or [UNPROBED] otherwise), includes 50/50 palindromic rs1004 -> [MASK].
        p_anc = tmp_path / "ancv2.txt"
        p_anc.write_text(
            "#AncestryDNA raw data download V2.0 GRCh38\n"
            "rsid\tchromosome\tposition\tallele1\tallele2\n"
            "rs1001b\t1\t1000100\tA\tC\n"
            "rs1003\t1\t1200300\tA\tA\n"
            "rs1004\t2\t2500400\tC\tC\n"
            "rs1006\t23\t10000500\tG\tG\n",
            encoding="utf-8",
        )

        tok_23 = tokenizer.encode_dtc(
            p_23,
            observed_ref_afs={"rs1003": 0.14},
            assumed_chip_mask="23andme_v5",
        )
        tok_anc = tokenizer.encode_dtc(
            p_anc,
            observed_ref_afs={"rs1003": 0.84, "rs1004": 0.50},
        )

        assert len(tok_23) == 5
        # Locus order in CanonicalManifest: [chr1:1000100 A/C, chr1:1000100 A/G, chr1:1200300 A/T, chr2:2500400 C/G, chrX:10000500 G/A]
        idx_ac = manifest.lookup_variant("1", 1_000_100, "A", "C")
        idx_ag = manifest.lookup_variant("1", 1_000_100, "A", "G")
        idx_at = manifest.lookup_variant("1", 1_200_300, "A", "T")
        idx_cg = manifest.lookup_variant("2", 2_500_400, "C", "G")
        idx_x = manifest.lookup_variant("X", 10_000_500, "G", "A")
        assert idx_ac is not None and idx_ag is not None and idx_at is not None
        assert idx_cg is not None and idx_x is not None

        # Multi-allelic A/C selected accurately and parity holds with AncestryDNA v2:
        assert tok_23.states[idx_ac.locus_id] == int(StateToken.HET_UNPHASED)
        assert tok_anc.states[idx_ac.locus_id] == int(StateToken.HET_UNPHASED)

        # Palindromic A/T (alt_af=0.15 -> ref_af=0.85) parity holds across strands:
        assert tok_23.states[idx_at.locus_id] == int(StateToken.HOM_REF)
        assert tok_anc.states[idx_at.locus_id] == int(StateToken.HOM_REF)

        # chrX hemizygous vs diploid parity:
        assert tok_23.states[idx_x.locus_id] == int(StateToken.HOM_REF)
        assert tok_anc.states[idx_x.locus_id] == int(StateToken.HOM_REF)

        # Unsubmitted on-chip probe rs1001a becomes [MASK]; off-chip rs1004 stays [UNPROBED] on 23andMe v5:
        assert tok_23.states[idx_ag.locus_id] == int(StateToken.MASK)
        assert tok_23.states[idx_cg.locus_id] == int(StateToken.UNPROBED)
        assert tok_anc.states[idx_cg.locus_id] == int(StateToken.MASK)
        assert tok_23.cm[idx_at.locus_id] == pytest.approx(1.2003)
