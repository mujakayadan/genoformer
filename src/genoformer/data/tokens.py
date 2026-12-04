"""Canonical factorized SNP discrete state vocabulary and encoding helpers."""

from __future__ import annotations

from typing import Literal

STATE_HOM_REF = 0
STATE_HET_UNPHASED = 1
STATE_HOM_ALT = 2
STATE_HET_01 = 3
STATE_HET_10 = 4
STATE_INDEL = 5
STATE_MASK = 6
STATE_UNPROBED = 7
STATE_VOCAB_SIZE = 8

PHASE_IGNORE_INDEX = 255

VendorChip = Literal["23andme_v5", "ancestrydna_v2", "ftdna"]
VENDOR_CHIPS: tuple[VendorChip, ...] = ("23andme_v5", "ancestrydna_v2", "ftdna")


def encode_phased_state(hap0: int, hap1: int) -> int:
    """Map phased biallelic alleles (0/1, 0/1) to canonical phased state IDs."""
    if hap0 == 0 and hap1 == 0:
        return STATE_HOM_REF
    if hap0 == 0 and hap1 == 1:
        return STATE_HET_01
    if hap0 == 1 and hap1 == 0:
        return STATE_HET_10
    if hap0 == 1 and hap1 == 1:
        return STATE_HOM_ALT
    raise ValueError(f"Expected biallelic alleles in {{0, 1}}, got ({hap0}, {hap1})")


def encode_unphased_state(hap0: int, hap1: int) -> int:
    """Map biallelic alleles (0/1, 0/1) to unphased genotype state IDs."""
    dosage = hap0 + hap1
    if dosage == 0:
        return STATE_HOM_REF
    if dosage == 1:
        return STATE_HET_UNPHASED
    if dosage == 2:
        return STATE_HOM_ALT
    raise ValueError(f"Expected biallelic alleles in {{0, 1}}, got ({hap0}, {hap1})")


def encode_phase_orientation(hap0: int, hap1: int) -> int:
    """Return 0 for 0|1, 1 for 1|0, or PHASE_IGNORE_INDEX for homozygous sites."""
    if hap0 == 0 and hap1 == 1:
        return 0
    if hap0 == 1 and hap1 == 0:
        return 1
    if hap0 in (0, 1) and hap1 in (0, 1):
        return PHASE_IGNORE_INDEX
    raise ValueError(f"Expected biallelic alleles in {{0, 1}}, got ({hap0}, {hap1})")
