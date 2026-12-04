"""Canonical factorized SNP discrete state vocabulary constants."""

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
