"""Single-genome multi-task inference pipeline emitting JSON, VCF, and LAI intervals."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn

from genoformer.logger import StructuredLogger
from genoformer.model.backbone import GenoformerBackbone
from genoformer.model.checkpoints import load_checkpoint
from genoformer.model.config import GenoformerModelConfig
from genoformer.model.heads import (
    MultiTaskHeads,
    MultiTaskOutputs,
    ancestry_labels_for_count,
)
from genoformer.tokenizer.vocab import ID_TO_CHROM, AlleleCode, StateToken, TokenizedGenome

_SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_ALLELE_CODE_TO_REF: dict[int, str] = {
    int(AlleleCode.A): "A",
    int(AlleleCode.C): "C",
    int(AlleleCode.G): "G",
    int(AlleleCode.T): "T",
    int(AlleleCode.INDEL): "N",
}
_ALLELE_CODE_TO_ALT: dict[int, str] = {
    int(AlleleCode.A): "A",
    int(AlleleCode.C): "C",
    int(AlleleCode.G): "G",
    int(AlleleCode.T): "T",
    int(AlleleCode.INDEL): "<INDEL>",
}


class _StrictResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ImputedVariantCall(_StrictResultModel):
    """Imputed and phased call for a single canonical locus."""

    locus_index: int
    chrom: str
    bp: int
    cm: float
    ref: str
    alt: str
    imputed: bool
    dosage_hard: int = Field(ge=0, le=2)
    dosage_expected: float = Field(ge=0.0, le=2.0)
    dosage_probs: tuple[float, float, float]
    phased_gt: Literal["0|0", "0|1", "1|0", "1|1"]
    phase_prob_01: float = Field(ge=0.0, le=1.0)


class GlobalAncestryResult(_StrictResultModel):
    """Global ancestry simplex proportions and Dirichlet concentration parameters."""

    proportions: dict[str, float]
    concentrations: dict[str, float]


class LAIInterval(_StrictResultModel):
    """Contiguous chromosome painting segment emitted by the local ancestry head."""

    chrom: str
    start_bp: int
    end_bp: int
    start_cm: float
    end_cm: float
    ancestry_id: int
    ancestry_label: str
    n_loci: int = Field(ge=1)
    mean_posterior: float = Field(ge=0.0, le=1.0)


class PRSResult(_StrictResultModel):
    """Polygenic risk score / phenotype output with covariate conditioning indicator."""

    scores: list[float]
    genotype_only_scores: list[float]
    used_covariates: bool


class PredictionResult(_StrictResultModel):
    """Structured multi-task single-genome prediction payload."""

    sample_id: str
    vendor: str
    n_loci: int = Field(ge=1)
    variants: list[ImputedVariantCall]
    global_ancestry: GlobalAncestryResult
    lai_intervals: list[LAIInterval]
    prs: PRSResult

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize the prediction payload as deterministic JSON."""
        return self.model_dump_json(indent=indent)

    def to_vcf(self) -> str:
        """Format imputed and phased variant calls as a valid VCFv4.2 text document."""
        lines = [
            "##fileformat=VCFv4.2",
            "##source=genoformer",
            '##INFO=<ID=CM,Number=1,Type=Float,Description="Genetic map position in cM">',
            '##INFO=<ID=IMPUTED,Number=0,Type=Flag,Description="Site was unprobed or masked in input">',
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Phased imputed genotype">',
            '##FORMAT=<ID=DS,Number=1,Type=Float,Description="Expected alternate allele dosage">',
            '##FORMAT=<ID=GP,Number=3,Type=Float,Description="Genotype posterior probabilities (0/0, 0/1, 1/1)">',
            f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{self.sample_id}",
        ]
        for call in self.variants:
            info = f"CM={call.cm:.4f};IMPUTED" if call.imputed else f"CM={call.cm:.4f}"
            gp = ",".join(f"{prob:.4f}" for prob in call.dosage_probs)
            sample_col = f"{call.phased_gt}:{call.dosage_expected:.4f}:{gp}"
            lines.append(
                f"{call.chrom}\t{call.bp}\tloc_{call.locus_index}\t{call.ref}\t{call.alt}\t.\tPASS\t{info}\tGT:DS:GP\t{sample_col}"
            )
        return "\n".join(lines) + "\n"

    def to_lai_tsv(self) -> str:
        """Format local ancestry painting intervals as a tab-separated BED-like table."""
        lines = ["#chrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tancestry\tmean_posterior\tn_loci"]
        for seg in self.lai_intervals:
            lines.append(
                f"{seg.chrom}\t{seg.start_bp}\t{seg.end_bp}\t{seg.start_cm:.4f}\t{seg.end_cm:.4f}\t{seg.ancestry_label}\t{seg.mean_posterior:.4f}\t{seg.n_loci}"
            )
        return "\n".join(lines) + "\n"


def _validate_sample_id(sample_id: str) -> str:
    """Validate that sample_id is safe for VCF headers and output filenames."""
    if not _SAMPLE_ID_RE.match(sample_id):
        raise ValueError(
            "sample_id must match ^[A-Za-z0-9_.-]{1,128}$ to remain safe for VCF and file paths"
        )
    return sample_id


def _validate_tokenized_genome(genome: TokenizedGenome) -> int:
    """Validate structural alignment and non-emptiness of a TokenizedGenome."""
    n_loci = len(genome)
    if n_loci < 1:
        raise ValueError("TokenizedGenome must contain at least 1 locus")
    fields = (
        genome.locus_indices,
        genome.chrom_ids,
        genome.bp,
        genome.norm_bp,
        genome.cm,
        genome.ref_alleles,
        genome.alt_alleles,
        genome.states,
        genome.probed_mask,
    )
    if any(len(seq) != n_loci for seq in fields):
        raise ValueError("All TokenizedGenome sequences must share the same length")
    return n_loci


def _build_lai_intervals(
    chrom_ids: Sequence[int],
    positions_bp: Sequence[int],
    positions_cm: Sequence[float],
    ancestry_ids: Sequence[int],
    max_posteriors: Sequence[float],
    labels: tuple[str, ...],
) -> list[LAIInterval]:
    """Merge contiguous same-chromosome loci sharing an ancestry state into painting intervals."""
    if not ancestry_ids:
        return []

    intervals: list[LAIInterval] = []
    seg_start = 0
    current_chrom = chrom_ids[0]
    current_anc = ancestry_ids[0]
    post_sum = float(max_posteriors[0])

    for idx in range(1, len(ancestry_ids)):
        if chrom_ids[idx] != current_chrom or ancestry_ids[idx] != current_anc:
            seg_len = idx - seg_start
            intervals.append(
                LAIInterval(
                    chrom=ID_TO_CHROM.get(current_chrom, str(current_chrom)),
                    start_bp=int(positions_bp[seg_start]),
                    end_bp=int(positions_bp[idx - 1]),
                    start_cm=float(positions_cm[seg_start]),
                    end_cm=float(positions_cm[idx - 1]),
                    ancestry_id=int(current_anc),
                    ancestry_label=labels[current_anc],
                    n_loci=seg_len,
                    mean_posterior=min(1.0, max(0.0, post_sum / seg_len)),
                )
            )
            seg_start = idx
            current_chrom = chrom_ids[idx]
            current_anc = ancestry_ids[idx]
            post_sum = float(max_posteriors[idx])
        else:
            post_sum += float(max_posteriors[idx])

    seg_len = len(ancestry_ids) - seg_start
    intervals.append(
        LAIInterval(
            chrom=ID_TO_CHROM.get(current_chrom, str(current_chrom)),
            start_bp=int(positions_bp[seg_start]),
            end_bp=int(positions_bp[-1]),
            start_cm=float(positions_cm[seg_start]),
            end_cm=float(positions_cm[-1]),
            ancestry_id=int(current_anc),
            ancestry_label=labels[current_anc],
            n_loci=seg_len,
            mean_posterior=min(1.0, max(0.0, post_sum / seg_len)),
        )
    )
    return intervals


class _CombinedInferenceModule(nn.Module):
    """Helper module pairing backbone and multi-task heads for unified state loading."""

    def __init__(self, backbone: GenoformerBackbone, heads: MultiTaskHeads) -> None:
        super().__init__()
        self.backbone = backbone
        self.heads = heads


class Predictor:
    """End-to-end single-genome multi-task inference engine over tokenized SNP arrays."""

    def __init__(
        self,
        backbone: GenoformerBackbone,
        heads: MultiTaskHeads,
        *,
        device: str | torch.device = "cpu",
        ancestry_labels: Sequence[str] | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.backbone = backbone.to(self.device)
        self.heads = heads.to(self.device)
        self.backbone.eval()
        self.heads.eval()
        self.logger = StructuredLogger("genoformer.predict") if logger is None else logger

        n_pops = self.heads.global_ancestry.n_pops
        if ancestry_labels is None:
            self.ancestry_labels = ancestry_labels_for_count(n_pops)
        else:
            labels = tuple(ancestry_labels)
            if len(labels) != n_pops:
                raise ValueError(
                    f"ancestry_labels length {len(labels)} != n_ancestry_pops {n_pops}"
                )
            self.ancestry_labels = labels

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Path | str,
        *,
        config: GenoformerModelConfig | None = None,
        n_prs_traits: int = 1,
        lai_window_size: int = 64,
        device: str | torch.device = "cpu",
        verify_sha256: bool = True,
        strict: bool = True,
        ancestry_labels: Sequence[str] | None = None,
        logger: StructuredLogger | None = None,
    ) -> Predictor:
        """Construct a Predictor from a SHA-256 verified safetensors checkpoint directory."""
        log = StructuredLogger("genoformer.predict") if logger is None else logger
        loaded = load_checkpoint(
            checkpoint_dir,
            device="cpu",
            strict=False,
            verify_sha256=verify_sha256,
            logger=log,
        )
        resolved_config = config
        if resolved_config is None:
            raw_cfg = loaded.metadata.get("config")
            if not isinstance(raw_cfg, dict):
                raise ValueError(
                    "Checkpoint metadata missing 'config'; pass explicit GenoformerModelConfig"
                )
            resolved_config = GenoformerModelConfig.model_validate(raw_cfg)

        backbone = GenoformerBackbone(resolved_config, logger=log)
        heads = MultiTaskHeads(
            resolved_config,
            n_prs_traits=n_prs_traits,
            lai_window_size=lai_window_size,
            logger=log,
        )
        combined = _CombinedInferenceModule(backbone, heads)
        combined.load_state_dict(loaded.tensors, strict=strict)
        return cls(
            backbone,
            heads,
            device=device,
            ancestry_labels=ancestry_labels,
            logger=log,
        )

    def _prepare_covariates(self, covariates: Sequence[float] | Tensor | None) -> Tensor | None:
        """Convert optional 1D or 2D covariate input into a validated (1, C) tensor."""
        if covariates is None:
            return None
        if isinstance(covariates, Tensor):
            tensor = covariates.to(device=self.device, dtype=torch.float32)
        else:
            tensor = torch.tensor(list(covariates), device=self.device, dtype=torch.float32)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim != 2 or tensor.shape[0] != 1:
            raise ValueError(
                f"Single-genome inference expects covariates shape (C,) or (1, C), got {tuple(tensor.shape)}"
            )
        return tensor

    def _decode_outputs(
        self,
        genome: TokenizedGenome,
        outputs: MultiTaskOutputs,
        *,
        sample_id: str,
    ) -> PredictionResult:
        """Convert raw head tensors into structured variant calls, GA, LAI, and PRS outputs."""
        dosage_probs = torch.softmax(outputs.imputation_logits[0].float(), dim=-1).cpu()
        phase_probs = torch.softmax(outputs.phasing_logits[0].float(), dim=-1).cpu()
        dosage_hard = dosage_probs.argmax(dim=-1).tolist()
        dosage_expected = (dosage_probs[:, 1] + 2.0 * dosage_probs[:, 2]).clamp(0.0, 2.0).tolist()
        dosage_prob_rows = dosage_probs.tolist()
        phase_01_probs = phase_probs[:, 0].tolist()

        variants: list[ImputedVariantCall] = []
        n_loci = len(genome)
        for idx in range(n_loci):
            chrom = ID_TO_CHROM.get(genome.chrom_ids[idx], str(genome.chrom_ids[idx]))
            ref_str = _ALLELE_CODE_TO_REF.get(genome.ref_alleles[idx], "N")
            alt_str = _ALLELE_CODE_TO_ALT.get(genome.alt_alleles[idx], "<INDEL>")
            state_val = genome.states[idx]
            was_imputed = (not genome.probed_mask[idx]) or state_val in (
                int(StateToken.MASK),
                int(StateToken.UNPROBED),
            )
            hard_dose = int(dosage_hard[idx])
            p01 = float(phase_01_probs[idx])
            if hard_dose == 0:
                phased_gt: Literal["0|0", "0|1", "1|0", "1|1"] = "0|0"
            elif hard_dose == 2:
                phased_gt = "1|1"
            else:
                phased_gt = "0|1" if p01 >= 0.5 else "1|0"

            row_probs = dosage_prob_rows[idx]
            variants.append(
                ImputedVariantCall(
                    locus_index=int(genome.locus_indices[idx]),
                    chrom=chrom,
                    bp=int(genome.bp[idx]),
                    cm=float(genome.cm[idx]),
                    ref=ref_str,
                    alt=alt_str,
                    imputed=was_imputed,
                    dosage_hard=hard_dose,
                    dosage_expected=float(dosage_expected[idx]),
                    dosage_probs=(float(row_probs[0]), float(row_probs[1]), float(row_probs[2])),
                    phased_gt=phased_gt,
                    phase_prob_01=p01,
                )
            )

        ga_props = outputs.global_ancestry.proportions[0].float().cpu().tolist()
        ga_concs = outputs.global_ancestry.concentrations[0].float().cpu().tolist()
        global_ancestry = GlobalAncestryResult(
            proportions={
                label: float(val) for label, val in zip(self.ancestry_labels, ga_props, strict=True)
            },
            concentrations={
                label: float(val) for label, val in zip(self.ancestry_labels, ga_concs, strict=True)
            },
        )

        lai_posteriors = outputs.local_ancestry.posteriors[0].float().cpu()
        max_post, anc_ids = lai_posteriors.max(dim=-1)
        lai_intervals = _build_lai_intervals(
            genome.chrom_ids,
            genome.bp,
            genome.cm,
            anc_ids.tolist(),
            max_post.tolist(),
            self.ancestry_labels,
        )

        prs = PRSResult(
            scores=[float(x) for x in outputs.prs.prediction[0].float().cpu().tolist()],
            genotype_only_scores=[
                float(x) for x in outputs.prs.genotype_only_prediction[0].float().cpu().tolist()
            ],
            used_covariates=outputs.prs.used_covariates,
        )

        return PredictionResult(
            sample_id=sample_id,
            vendor=genome.stats.vendor,
            n_loci=n_loci,
            variants=variants,
            global_ancestry=global_ancestry,
            lai_intervals=lai_intervals,
            prs=prs,
        )

    @torch.inference_mode()
    def predict(
        self,
        genome: TokenizedGenome,
        *,
        covariates: Sequence[float] | Tensor | None = None,
        sample_id: str = "SAMPLE_0",
        use_lai_smoother: bool = True,
    ) -> PredictionResult:
        """Run single-genome multi-task inference on a TokenizedGenome."""
        checked_sample = _validate_sample_id(sample_id)
        n_loci = _validate_tokenized_genome(genome)
        cov_tensor = self._prepare_covariates(covariates)

        states = torch.tensor(genome.states, device=self.device, dtype=torch.long).unsqueeze(0)
        chrom_ids = torch.tensor(genome.chrom_ids, device=self.device, dtype=torch.long).unsqueeze(
            0
        )
        positions_bp = torch.tensor(genome.bp, device=self.device, dtype=torch.long).unsqueeze(0)
        norm_bp = torch.tensor(genome.norm_bp, device=self.device, dtype=torch.float32).unsqueeze(0)
        positions_cm = torch.tensor(genome.cm, device=self.device, dtype=torch.float32).unsqueeze(0)
        ref_alleles = torch.tensor(
            genome.ref_alleles, device=self.device, dtype=torch.long
        ).unsqueeze(0)
        alt_alleles = torch.tensor(
            genome.alt_alleles, device=self.device, dtype=torch.long
        ).unsqueeze(0)

        backbone_out = self.backbone(
            states,
            chrom_ids,
            positions_bp,
            positions_cm,
            ref_alleles,
            alt_alleles,
            norm_bp=norm_bp,
        )
        outputs = self.heads(
            backbone_out,
            covariates=cov_tensor,
            positions_cm=positions_cm,
            chrom_ids=chrom_ids,
            use_lai_smoother=use_lai_smoother,
        )
        result = self._decode_outputs(genome, outputs, sample_id=checked_sample)
        self.logger.info(
            "Completed single-genome prediction",
            sample_id=checked_sample,
            n_loci=n_loci,
            n_lai_intervals=len(result.lai_intervals),
            used_covariates=result.prs.used_covariates,
        )
        return result

    def write_outputs(
        self,
        result: PredictionResult,
        output_dir: Path | str,
        *,
        prefix: str | None = None,
    ) -> dict[str, Path]:
        """Write JSON, VCF, and LAI interval TSV outputs into `output_dir`."""
        raw_dir = str(output_dir)
        if not raw_dir.strip() or "\x00" in raw_dir:
            raise ValueError("output_dir must be non-empty and free of null bytes")
        target_dir = Path(raw_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved_root = target_dir.resolve()

        stem = _validate_sample_id(result.sample_id if prefix is None else prefix)
        paths = {
            "json": target_dir / f"{stem}.json",
            "vcf": target_dir / f"{stem}.vcf",
            "lai_tsv": target_dir / f"{stem}.lai.tsv",
        }
        for path in paths.values():
            if not path.resolve().is_relative_to(resolved_root):
                raise ValueError(f"Output path escaped target directory: {path}")

        paths["json"].write_text(result.to_json() + "\n", encoding="utf-8")
        paths["vcf"].write_text(result.to_vcf(), encoding="utf-8")
        paths["lai_tsv"].write_text(result.to_lai_tsv(), encoding="utf-8")
        return paths


__all__ = [
    "GlobalAncestryResult",
    "ImputedVariantCall",
    "LAIInterval",
    "PRSResult",
    "PredictionResult",
    "Predictor",
]
