# 0002. Adopt factorized cross-chip SNP tokenization over nucleotide BPE

## Status

Accepted

## Context

Direct-to-consumer (DTC) microarray exports (23andMe v5 ~630k–650k SNPs on Illumina GSA, AncestryDNA ~400k–700k SNPs, FamilyTreeDNA ~700k SNPs) cover ~0.02% of the 3.1B bp human genome with irregular inter-SNP spacing and only ~100k–160k direct intersecting markers between 23andMe v5 and AncestryDNA. Nucleotide DNA language models rely on contiguous `A/C/G/T` sequence, and BPE merges compress repetitive sequence while losing single-variant resolution.

## Decision

Represent each genomic locus on a canonical GRCh38 biallelic union panel via a factorized token embedding:
1. **Locus identity & coordinates:** chromosome ID (`1..22, X, Y, MT`), normalized physical coordinate, centiMorgan genetic-map position (`cM`), and `ref/alt` allele embedding (plus learned canonical locus ID for core union sites).
2. **Genotype/phase/mask state token:** discrete vocabulary covering unphased genotypes (`0/0`, `0/1`, `1/1`), phased haplotypes (`0|1`, `1|0`), structural/indel markers, and explicit `[UNPROBED]` vs `[MASK]` tokens.
3. **Harmonization layer:** parse vendor exports (`snps` 2.12.1), lift coordinates to GRCh38, normalize strand orientation against the reference allele, and project onto canonical chromosome shards.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Nucleotide k-mer / BPE (DNABERT-2 style) | Reuses pretrained DNA-LM tokenizers | Breaks on sparse 4–5 kb gaps; BPE blurs single-SNP edits; no `[UNPROBED]` array semantics | Incompatible with microarray inputs and LD modeling |
| Dense raw `rsID` string tokens | Simple 1:1 mapping to array files | Vocabulary explodes across chips/WGS; fails on novel/unseen SNPs; OOV across vendors | Does not generalize across 23andMe, AncestryDNA, FTDNA, and WGS |
| Mandatory HMM imputation before tokenization | Produces uniform dense matrix | Hard-depends on external Beagle/SHAPEIT5 pipeline and inherits reference-panel ancestry bias | Prevents end-to-end reference-free inference and hides array uncertainty |

## Consequences

- Cross-chip inputs map into a single unified tensor representation (`L` canonical loci per window/chromosome).
- Requires maintaining a pinned canonical union manifest (GRCh38 + T2T-CHM13 genetic map alignment) and deterministic strand-flipping tests (`E-02`).
