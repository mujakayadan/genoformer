"""Unit and integration tests for the canonical GRCh38 manifest and genetic map."""

from __future__ import annotations

import json
import struct
from io import StringIO
from pathlib import Path

import polars as pl
import pytest

from genoformer.logger import StructuredLogger
from genoformer.manifest import (
    ASSEMBLY,
    CANONICAL_CHROMOSOMES,
    DEFAULT_CHIP_NAMES,
    CanonicalLocus,
    CanonicalManifest,
    GeneticMap,
    GeneticMapPoint,
    ManifestBuilder,
    ManifestIntegrityError,
    ManifestValidationError,
    RawVariant,
    VariantSource,
    chip_mask_column,
    load_genetic_map,
    load_variants_tsv,
    normalize_allele,
    normalize_chromosome,
)


def _sample_genetic_map() -> GeneticMap:
    return GeneticMap.from_points(
        [
            GeneticMapPoint("1", 100_000, 0.0),
            GeneticMapPoint("1", 200_000, 0.05),
            # Recombination hotspot: +1.50 cM across only 5 kb.
            GeneticMapPoint("1", 205_000, 1.55),
            GeneticMapPoint("1", 300_000, 1.60),
            GeneticMapPoint("22", 16_000_000, 0.0),
            GeneticMapPoint("22", 17_000_000, 1.25),
            GeneticMapPoint("X", 500_000, 0.5),
            GeneticMapPoint("X", 1_500_000, 2.0),
        ]
    )


def test_chromosome_and_allele_normalization_and_validation() -> None:
    expected_chroms = (
        *(str(i) for i in range(1, 23)),
        "X",
        "Y",
        "MT",
    )
    assert expected_chroms == CANONICAL_CHROMOSOMES
    assert normalize_chromosome("chr1") == "1"
    assert normalize_chromosome("CHR22") == "22"
    assert normalize_chromosome("chrx") == "X"
    assert normalize_chromosome("chrM") == "MT"
    assert normalize_chromosome("m") == "MT"
    assert normalize_allele("a") == "A"
    assert normalize_allele("ctg") == "CTG"
    assert chip_mask_column("23andMe_v5") == "mask_23andme_v5"

    for bad_chrom in ("", "0", "23", "chr25", "chrUn"):
        with pytest.raises(ManifestValidationError):
            normalize_chromosome(bad_chrom)

    for bad_allele in ("", "N", "A,G", "-", "A T"):
        with pytest.raises(ManifestValidationError):
            normalize_allele(bad_allele)


def test_monotonic_piecewise_linear_cm_interpolation_across_hotspot() -> None:
    gmap = _sample_genetic_map()

    # Exact knots
    assert gmap.interpolate("1", 100_000) == pytest.approx(0.0)
    assert gmap.interpolate("1", 200_000) == pytest.approx(0.05)
    assert gmap.interpolate("1", 205_000) == pytest.approx(1.55)

    # Interior midpoint in hotspot (202_500 is halfway between 0.05 and 1.55)
    assert gmap.interpolate("1", 202_500) == pytest.approx(0.80)

    # Dense sweep across coldspot -> hotspot -> coldspot must stay monotonically non-decreasing.
    positions = list(range(90_000, 315_001, 500))
    cms = gmap.interpolate_batch("1", positions, extrapolation="clamp")
    assert all(cms[i] >= cms[i - 1] for i in range(1, len(cms)))
    assert cms[0] == pytest.approx(0.0)
    assert cms[-1] == pytest.approx(1.60)

    # Linear extrapolation remains monotonic beyond endpoints.
    ext_positions = [50_000, 100_000, 300_000, 400_000]
    ext_cms = gmap.interpolate_batch("1", ext_positions, extrapolation="linear")
    assert all(ext_cms[i] >= ext_cms[i - 1] for i in range(1, len(ext_cms)))
    assert ext_cms[-1] > 1.60

    # MT and Y default to 0.0 cM when absent under zero_mt_y; missing autosome errors.
    assert gmap.interpolate("MT", 16569) == 0.0
    assert gmap.interpolate("Y", 500_000) == 0.0
    with pytest.raises(ManifestValidationError):
        gmap.interpolate("2", 100_000, missing_chrom_policy="zero_mt_y")


def test_genetic_map_rejects_non_monotonic_or_malformed_inputs(tmp_path: Path) -> None:
    with pytest.raises(ManifestValidationError):
        GeneticMap.from_points(
            [
                GeneticMapPoint("1", 100, 0.5),
                GeneticMapPoint("1", 200, 0.4),
            ]
        )

    with pytest.raises(ManifestValidationError):
        GeneticMap.from_points(
            [
                GeneticMapPoint("1", 100, 0.5),
                GeneticMapPoint("1", 100, 0.6),
            ]
        )

    map_dir = tmp_path / "gmaps"
    map_dir.mkdir()
    # 3-column HapMap/SHAPEIT file inferring chrom from filename
    (map_dir / "chr22.b38.gmap").write_text(
        "# pos rate cM\n16000000 0.5 0.0\n17000000 1.2 1.25\n",
        encoding="utf-8",
    )
    # 4-column PLINK .map file
    (map_dir / "autosome1.map").write_text(
        "1\trs1\t0.0\t100000\n1\trs2\t0.5\t200000\n",
        encoding="utf-8",
    )

    log_buf = StringIO()
    logger = StructuredLogger("genoformer.test", stream=log_buf)
    loaded = load_genetic_map(map_dir, logger=logger)
    assert loaded.chromosomes() == ("1", "22")
    assert loaded.interpolate("22", 16_500_000) == pytest.approx(0.625)

    log_record = json.loads(log_buf.getvalue().strip())
    assert log_record["level"] == "INFO"
    assert log_record["fields"]["chromosomes"] == 2

    # Enforce file size limit at untrusted boundary
    with pytest.raises(ManifestValidationError):
        load_genetic_map(map_dir / "autosome1.map", max_bytes=4)


def test_manifest_builder_is_deterministic_and_supports_fast_lookup(tmp_path: Path) -> None:
    gmap = _sample_genetic_map()
    panel_1kg = [
        RawVariant("chr22", 16_500_000, "A", "G", rsid="rs220", af=0.25),
        RawVariant("1", 202_500, "C", "T", rsid="rs102", af=0.125),
        RawVariant("1", 202_500, "C", "A", rsid="rs102b", af=0.05),
        RawVariant("MT", 73, "A", "G", rsid="rsMT1", af=0.5),
    ]
    chip_23andme = [
        RawVariant("1", 202_500, "C", "T", rsid="rs102"),
        RawVariant("1", 100_000, "G", "A", rsid="rs100"),
    ]
    chip_ancestry = [
        RawVariant("1", 202_500, "C", "T", rsid="rs102"),
        RawVariant("chrX", 1_000_000, "T", "C", rsid="rsX1"),
    ]
    chip_ftdna = [
        RawVariant("22", 16_500_000, "A", "G", rsid="rs220"),
    ]

    log_buf = StringIO()
    logger = StructuredLogger("genoformer.manifest.test", stream=log_buf)
    builder = ManifestBuilder(gmap, chip_names=DEFAULT_CHIP_NAMES, logger=logger)

    manifest_a = builder.build(
        [
            VariantSource("1000g", panel_1kg, chip_name=None),
            VariantSource("23andme_v5", chip_23andme, chip_name="23andme_v5"),
            VariantSource("ancestrydna_v2", chip_ancestry, chip_name="ancestrydna_v2"),
            VariantSource("ftdna", chip_ftdna, chip_name="ftdna"),
        ]
    )

    # Reverse source and variant ordering: output must be bit-identical.
    manifest_b = builder.build(
        [
            VariantSource("ftdna", list(reversed(chip_ftdna)), chip_name="ftdna"),
            VariantSource(
                "ancestrydna_v2", list(reversed(chip_ancestry)), chip_name="ancestrydna_v2"
            ),
            VariantSource("23andme_v5", list(reversed(chip_23andme)), chip_name="23andme_v5"),
            VariantSource("1000g", list(reversed(panel_1kg)), chip_name=None),
        ]
    )

    assert manifest_a.assembly == ASSEMBLY
    assert manifest_a.num_loci == 6
    assert manifest_a.content_sha256 == manifest_b.content_sha256
    assert [manifest_a.lookup_by_index(i) for i in range(len(manifest_a))] == [
        manifest_b.lookup_by_index(i) for i in range(len(manifest_b))
    ]

    # Canonical chromosome ordering: 1, 22, X, MT
    ordered = [manifest_a.lookup_by_index(i) for i in range(len(manifest_a))]
    assert [(loc.chrom, loc.bp_grch38, loc.ref, loc.alt) for loc in ordered] == [
        ("1", 100_000, "G", "A"),
        ("1", 202_500, "C", "A"),
        ("1", 202_500, "C", "T"),
        ("22", 16_500_000, "A", "G"),
        ("X", 1_000_000, "T", "C"),
        ("MT", 73, "A", "G"),
    ]
    assert manifest_a.chrom_slice("1") == (0, 3)
    assert manifest_a.chrom_slice("22") == (3, 4)
    assert manifest_a.chrom_slice("2") == (0, 0)

    # Multi-allelic position lookup returns both biallelic records at chr1:202500.
    pos_hits = manifest_a.lookup_by_position("chr1", 202_500)
    assert len(pos_hits) == 2
    assert {hit.alt for hit in pos_hits} == {"A", "T"}

    # Exact variant binary-search lookup & chip mask verification.
    exact = manifest_a.lookup_variant("1", 202_500, "c", "t")
    assert isinstance(exact, CanonicalLocus)
    assert exact.cm == pytest.approx(0.80)
    assert exact.af == pytest.approx(0.125)
    assert exact.chip_masks == (True, True, False)
    assert manifest_a.has_chip_probe(exact.locus_id, "23andme_v5") is True
    assert manifest_a.has_chip_probe(exact.locus_id, "ancestrydna_v2") is True
    assert manifest_a.has_chip_probe(exact.locus_id, "ftdna") is False

    assert manifest_a.chip_mask("23andme_v5") == [True, False, True, False, False, False]
    assert manifest_a.chip_probe_count("ancestrydna_v2") == 2
    assert manifest_a.lookup_variant("1", 999_999, "A", "G") is None

    # Range lookup & rsID lookup
    chr1_range = manifest_a.lookup_range("1", 150_000, 250_000)
    assert len(chr1_range) == 2
    assert [loc.locus_id for loc in manifest_a.lookup_by_rsid("rs220")] == [3]
    assert manifest_a.lookup_by_rsid("rs_missing") == []

    # Binary mmap save/load roundtrip + SHA-256 verification
    gmf_path = tmp_path / "canonical.gmf"
    meta = manifest_a.save_binary(gmf_path)
    assert meta.num_loci == 6
    assert meta.content_sha256 == manifest_a.content_sha256

    with CanonicalManifest.load_mmap(gmf_path, logger=logger) as mmapped:
        assert mmapped.content_sha256 == manifest_a.content_sha256
        assert mmapped.verify_integrity(meta.content_sha256) == meta.content_sha256
        assert mmapped.lookup_variant("22", 16_500_000, "A", "G") == manifest_a.lookup_variant(
            "22", 16_500_000, "A", "G"
        )
        assert mmapped.chip_mask("ftdna") == manifest_a.chip_mask("ftdna")


def test_sha256_verification_detects_tampering_and_missing_digest(tmp_path: Path) -> None:
    gmap = _sample_genetic_map()
    builder = ManifestBuilder(gmap)
    manifest = builder.build(
        [
            VariantSource(
                "23andme", [RawVariant("1", 100_000, "A", "G", rsid="rs1")], chip_name="23andme_v5"
            )
        ]
    )

    gmf_path = tmp_path / "manifest.gmf"
    meta = manifest.save_binary(gmf_path)

    with pytest.raises(ManifestIntegrityError):
        manifest.verify_integrity(expected_sha256="0" * 64)

    # Tamper one byte in the persisted binary file.
    raw = bytearray(gmf_path.read_bytes())
    raw[-1] ^= 0xFF
    gmf_path.write_bytes(bytes(raw))

    err_buf = StringIO()
    err_logger = StructuredLogger("genoformer.test", stream=err_buf)
    with pytest.raises(ManifestIntegrityError):
        CanonicalManifest.load_mmap(gmf_path, logger=err_logger)

    err_record = json.loads(err_buf.getvalue().strip())
    assert err_record["level"] == "ERROR"

    # Deleting sidecar without providing expected_sha256 also fails verification.
    Path(f"{gmf_path}.manifest.json").unlink()
    with pytest.raises(ManifestIntegrityError):
        CanonicalManifest.load_mmap(gmf_path, verify_sha256=True)

    # Wrong expected_sha256 fails explicitly.
    with pytest.raises(ManifestIntegrityError):
        CanonicalManifest.load_mmap(gmf_path, expected_sha256=meta.file_sha256)


def test_load_variants_tsv_and_boundary_errors(tmp_path: Path) -> None:
    tsv_path = tmp_path / "variants.tsv"
    tsv_path.write_text(
        "# comment\n"
        "chrom\tbp_grch38\tref\talt\trsid\taf\n"
        "chr1\t100000\tA\tG\trs1\t0.15\n"
        "chr22\t16500000\tC\tT\t.\t.\n",
        encoding="utf-8",
    )
    variants = load_variants_tsv(tsv_path)
    assert len(variants) == 2
    assert variants[0] == RawVariant("1", 100_000, "A", "G", rsid="rs1", af=0.15)
    assert variants[1] == RawVariant("22", 16_500_000, "C", "T", rsid=None, af=None)

    with pytest.raises(ManifestValidationError):
        load_variants_tsv(Path("\x00bad"))

    with pytest.raises(ManifestValidationError):
        load_variants_tsv(tsv_path, max_rows=1)

    bad_variant_file = tmp_path / "bad.tsv"
    bad_variant_file.write_text("1\t100\tA\tA\n", encoding="utf-8")
    builder = ManifestBuilder(_sample_genetic_map())
    with pytest.raises(ManifestValidationError):
        builder.build([VariantSource("bad", load_variants_tsv(bad_variant_file))])

    with pytest.raises(ManifestValidationError):
        builder.build([VariantSource("unknown", variants, chip_name="unknown_chip")])


def test_headered_genetic_map_and_store_edge_cases(tmp_path: Path) -> None:
    csv_map = tmp_path / "gmap.csv"
    csv_map.write_text(
        "chrom,position(bp),rate,genetic_map(cm)\n"
        "chr1,1000,0.0,0.0\n"
        "chr1,2000,1.0,1.0\n"
        "chr1,2000,1.0,1.0\n",
        encoding="utf-8",
    )
    gmap = load_genetic_map(csv_map)
    assert gmap.interpolate("1", 500, extrapolation="linear") == pytest.approx(0.0)
    assert gmap.interpolate("1", 1500) == pytest.approx(0.5)
    assert gmap.interpolate("chr2", 1000, missing_chrom_policy="zero_all") == 0.0

    # Bad headered map without required columns
    bad_header = tmp_path / "bad_header.tsv"
    bad_header.write_text("chrom\tpos\tother\n1\t100\t0.1\n", encoding="utf-8")
    with pytest.raises(ManifestValidationError):
        load_genetic_map(bad_header)

    builder = ManifestBuilder(gmap)
    manifest = builder.build(
        [
            VariantSource(
                "23andme_v5",
                [RawVariant("1", 1000, "A", "G", rsid="rs1", af=0.25)],
                chip_name="23andme_v5",
            )
        ]
    )
    with pytest.raises(IndexError):
        manifest.lookup_by_index(99)
    with pytest.raises(IndexError):
        manifest.has_chip_probe(99, "23andme_v5")
    with pytest.raises(ManifestValidationError):
        manifest.has_chip_probe(0, "bad_chip")
    with pytest.raises(ManifestValidationError):
        manifest.chip_mask("bad_chip")
    with pytest.raises(ManifestValidationError):
        manifest.lookup_range("1", 2000, 1000)

    gmf_path = tmp_path / "m.gmf"
    manifest.save_binary(gmf_path)
    Path(f"{gmf_path}.manifest.json").unlink()
    with CanonicalManifest.load_mmap(gmf_path, verify_sha256=False) as unverified:
        assert unverified.num_loci == 1
    with pytest.raises(ManifestValidationError):
        unverified.lookup_by_index(0)

    # Corrupt magic bytes -> ManifestValidationError even when verify_sha256=False
    bad_gmf = tmp_path / "bad.gmf"
    bad_gmf.write_bytes(b"BADMAGIC" + b"\x00" * 64)
    with pytest.raises(ManifestValidationError):
        CanonicalManifest.load_mmap(bad_gmf, verify_sha256=False)

    # Corrupt JSON metadata header -> ManifestValidationError (closes handle cleanly)
    corrupt_meta = bytearray(gmf_path.read_bytes())
    corrupt_meta[64:70] = b"{{{bad"
    corrupt_meta_path = tmp_path / "corrupt_meta.gmf"
    corrupt_meta_path.write_bytes(bytes(corrupt_meta))
    with pytest.raises(ManifestValidationError):
        CanonicalManifest.load_mmap(corrupt_meta_path, verify_sha256=False)

    # NaN cM inside binary section -> ManifestValidationError
    nan_cm_buf = bytearray(gmf_path.read_bytes())
    # Metadata starts at 64, padded to 8 bytes; for 1 locus, chrom_idx=1 byte -> padded 8 bytes,
    # bp=4 bytes -> padded 8 bytes, then cm (float64) at aligned offset.
    meta_len = struct.unpack_from("<I", nan_cm_buf, 40)[0]
    cm_offset = ((64 + meta_len + 7) & ~7) + 8 + 8
    struct.pack_into("<d", nan_cm_buf, cm_offset, float("nan"))
    nan_cm_path = tmp_path / "nan_cm.gmf"
    nan_cm_path.write_bytes(bytes(nan_cm_buf))
    with pytest.raises(ManifestValidationError):
        CanonicalManifest.load_mmap(nan_cm_path, verify_sha256=False)


def test_parquet_roundtrip_polars_schema_and_tamper_detection(tmp_path: Path) -> None:
    builder = ManifestBuilder(_sample_genetic_map())
    manifest = builder.build(
        [
            VariantSource(
                "1000g",
                [
                    RawVariant("1", 202_500, "C", "T", rsid="rs102", af=0.125),
                    RawVariant("22", 16_500_000, "A", "G"),
                ],
            ),
            VariantSource(
                "23andme_v5",
                [RawVariant("1", 202_500, "C", "T", rsid="rs102")],
                chip_name="23andme_v5",
            ),
        ]
    )

    frame = manifest.to_polars()
    assert frame.columns == [
        "locus_id",
        "chrom",
        "chrom_idx",
        "bp_grch38",
        "cm",
        "ref",
        "alt",
        "rsid",
        "af",
        "mask_23andme_v5",
        "mask_ancestrydna_v2",
        "mask_ftdna",
    ]
    assert frame.schema["bp_grch38"] == pl.UInt32
    assert frame.schema["mask_ftdna"] == pl.Boolean

    parquet_path = tmp_path / "canonical.parquet"
    meta = manifest.save_parquet(parquet_path)
    loaded = CanonicalManifest.load_parquet(parquet_path)
    assert loaded.content_sha256 == manifest.content_sha256 == meta.content_sha256
    assert loaded.chip_mask("23andme_v5") == [True, False]
    assert loaded.lookup_variant("1", 202_500, "C", "T") == manifest.lookup_variant(
        "1", 202_500, "C", "T"
    )

    with pytest.raises(ManifestIntegrityError):
        CanonicalManifest.load_parquet(parquet_path, expected_sha256="0" * 64)

    tampered = bytearray(parquet_path.read_bytes())
    tampered[len(tampered) // 2] ^= 0xFF
    parquet_path.write_bytes(bytes(tampered))
    with pytest.raises(ManifestIntegrityError):
        CanonicalManifest.load_parquet(parquet_path)


def test_load_parquet_rejects_untrusted_row_values(tmp_path: Path) -> None:
    def write_frame(name: str, **overrides: object) -> Path:
        row: dict[str, object] = {
            "chrom": "1",
            "bp_grch38": 100,
            "cm": 0.1,
            "ref": "A",
            "alt": "G",
            "rsid": "rs1",
            "af": 0.2,
            "mask_ftdna": True,
        }
        row.update(overrides)
        target = tmp_path / name
        pl.DataFrame({key: [value] for key, value in row.items()}).write_parquet(target)
        return target

    assert (
        CanonicalManifest.load_parquet(write_frame("ok.parquet"), verify_sha256=False).num_loci == 1
    )

    bad_rows: dict[str, dict[str, object]] = {
        "nan_cm": {"cm": float("nan")},
        "negative_cm": {"cm": -1.0},
        "af_out_of_range": {"af": 1.5},
        "same_alleles": {"alt": "A"},
        "bad_chrom": {"chrom": "99"},
        "bad_allele": {"ref": "N"},
    }
    for name, overrides in bad_rows.items():
        with pytest.raises(ManifestValidationError):
            CanonicalManifest.load_parquet(
                write_frame(f"{name}.parquet", **overrides), verify_sha256=False
            )
