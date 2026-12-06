"""Tests for Genoformer multi-task heads, uncertainty loss, and Predictor."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as nnf

from genoformer.data.tokens import PHASE_IGNORE_INDEX, STATE_VOCAB_SIZE
from genoformer.logger import StructuredLogger
from genoformer.model.backbone import GenoformerBackbone
from genoformer.model.checkpoints import save_checkpoint
from genoformer.model.config import GenoformerModelConfig
from genoformer.model.heads import (
    GlobalAncestryHead,
    ImputationHead,
    LocalAncestryHead,
    MultiTaskHeads,
    MultiTaskTargets,
    PhasingHead,
    PRSHead,
    UncertaintyWeightedMultiTaskLoss,
    ancestry_labels_for_count,
)
from genoformer.predict import Predictor, _CombinedInferenceModule
from genoformer.tokenizer.vocab import AlleleCode, StateToken, TokenizationStats, TokenizedGenome


def _small_config(*, n_covariates: int = 3, n_ancestry_pops: int = 4) -> GenoformerModelConfig:
    return GenoformerModelConfig(
        d_model=32,
        n_heads=4,
        n_local_layers=2,
        n_global_layers=1,
        window_size=8,
        dropout=0.0,
        attention_dropout=0.0,
        n_ancestry_pops=n_ancestry_pops,
        n_covariates=n_covariates,
        use_natten=False,
    )


def _reference_sequential_forward_backward(
    emissions: torch.Tensor,
    transition_logits: torch.Tensor,
    positions_cm: torch.Tensor | None = None,
    recomb_scale: torch.Tensor | None = None,
    chrom_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference O(W * K^2) sequential forward-backward for validating parallel scan parity."""
    batch_size, n_steps, n_pops = emissions.shape
    base_trans = nnf.log_softmax(transition_logits, dim=-1)
    step_trans = (
        base_trans.unsqueeze(0).unsqueeze(0).expand(batch_size, n_steps - 1, n_pops, n_pops)
    )
    if positions_cm is not None and recomb_scale is not None:
        delta_cm = (positions_cm[:, 1:] - positions_cm[:, :-1]).clamp_min(0.0)
        stay_boost = nnf.softplus(recomb_scale) * torch.exp(-delta_cm)
        eye = torch.eye(n_pops, dtype=torch.float32)
        step_trans = nnf.log_softmax(
            base_trans.unsqueeze(0).unsqueeze(0)
            + stay_boost.unsqueeze(-1).unsqueeze(-1) * eye.unsqueeze(0).unsqueeze(0),
            dim=-1,
        )
    if chrom_ids is not None:
        same_chrom = (chrom_ids[:, 1:] == chrom_ids[:, :-1]).unsqueeze(-1).unsqueeze(-1)
        uniform = torch.full_like(step_trans, -math.log(n_pops))
        step_trans = torch.where(same_chrom, step_trans, uniform)

    alpha = [emissions[:, 0, :]]
    for t in range(1, n_steps):
        prev = alpha[-1].unsqueeze(-1) + step_trans[:, t - 1]
        next_a = torch.logsumexp(prev, dim=-2) + emissions[:, t, :]
        alpha.append(next_a - torch.logsumexp(next_a, dim=-1, keepdim=True))
    log_alpha = torch.stack(alpha, dim=1)

    beta: list[torch.Tensor] = [torch.zeros((batch_size, n_pops), dtype=torch.float32)]
    for t in range(n_steps - 2, -1, -1):
        nxt = step_trans[:, t] + (emissions[:, t + 1, :] + beta[0]).unsqueeze(-2)
        prev_b = torch.logsumexp(nxt, dim=-1)
        beta.insert(0, prev_b - torch.logsumexp(prev_b, dim=-1, keepdim=True))
    log_beta = torch.stack(beta, dim=1)
    return nnf.log_softmax(log_alpha + log_beta, dim=-1)


def _sample_tokenized_genome(n_loci: int = 24) -> TokenizedGenome:
    half = n_loci // 2
    chrom_ids = tuple([1] * half + [22] * (n_loci - half))
    bp = tuple(100_000 + (idx % half) * 1_500 for idx in range(n_loci))
    norm_bp = tuple(pos / 248_956_422.0 for pos in bp)
    cm = tuple(0.1 * (idx % half) for idx in range(n_loci))
    ref_alleles = tuple(int(AlleleCode.A if idx % 5 else AlleleCode.INDEL) for idx in range(n_loci))
    alt_alleles = tuple(int(AlleleCode.G if idx % 5 else AlleleCode.INDEL) for idx in range(n_loci))
    states = tuple(
        int(StateToken.MASK)
        if idx % 4 == 0
        else int(StateToken.UNPROBED)
        if idx % 7 == 0
        else int(StateToken.HET_UNPHASED)
        if idx % 2 == 0
        else int(StateToken.HOM_REF)
        for idx in range(n_loci)
    )
    probed_mask = tuple(state != int(StateToken.UNPROBED) for state in states)
    stats = TokenizationStats(
        vendor="23andme_v5",
        source_build="GRCh38",
        input_sha256="0" * 64,
        total_input_rows=n_loci,
        total_manifest_loci=n_loci,
        probed_loci=sum(probed_mask),
        unprobed_loci=n_loci - sum(probed_mask),
        masked_loci=sum(1 for s in states if s == int(StateToken.MASK)),
        indel_loci=sum(1 for r in ref_alleles if r == int(AlleleCode.INDEL)),
        strand_flipped_loci=0,
        palindromic_resolved=0,
        palindromic_masked=0,
        lifted_loci=0,
        off_panel_rows=0,
    )
    return TokenizedGenome(
        locus_indices=tuple(range(n_loci)),
        chrom_ids=chrom_ids,
        bp=bp,
        norm_bp=norm_bp,
        cm=cm,
        ref_alleles=ref_alleles,
        alt_alleles=alt_alleles,
        states=states,
        probed_mask=probed_mask,
        stats=stats,
    )


def test_joint_multitask_forward_backward_no_nan_or_grad_explosion() -> None:
    torch.manual_seed(7)
    cfg = _small_config(n_covariates=3, n_ancestry_pops=4)
    backbone = GenoformerBackbone(cfg)
    heads = MultiTaskHeads(cfg, lai_window_size=4)

    batch_size, seq_len = 2, 20
    states = torch.randint(0, STATE_VOCAB_SIZE, (batch_size, seq_len))
    chrom_ids = torch.ones((batch_size, seq_len), dtype=torch.long)
    chrom_ids[:, 10:] = 2
    positions_bp = (
        torch.arange(1, seq_len + 1, dtype=torch.long).unsqueeze(0).expand(batch_size, -1) * 1000
    )
    positions_cm = torch.linspace(0.0, 2.0, seq_len).unsqueeze(0).expand(batch_size, -1)
    ref_alleles = torch.zeros((batch_size, seq_len), dtype=torch.long)
    alt_alleles = torch.ones((batch_size, seq_len), dtype=torch.long)
    covariates = torch.randn(batch_size, cfg.n_covariates)

    backbone_out = backbone(states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles)
    outputs = heads(
        backbone_out,
        covariates=covariates,
        positions_cm=positions_cm,
        chrom_ids=chrom_ids,
    )

    assert outputs.imputation_logits.shape == (batch_size, seq_len, 3)
    assert outputs.phasing_logits.shape == (batch_size, seq_len, 2)
    assert outputs.global_ancestry.proportions.shape == (batch_size, cfg.n_ancestry_pops)
    assert torch.allclose(
        outputs.global_ancestry.proportions.sum(dim=-1),
        torch.ones(batch_size),
        atol=1e-5,
    )
    assert bool((outputs.global_ancestry.concentrations >= 1.0).all())
    assert outputs.local_ancestry.posteriors.shape == (batch_size, seq_len, cfg.n_ancestry_pops)
    assert torch.allclose(
        outputs.local_ancestry.posteriors.sum(dim=-1),
        torch.ones(batch_size, seq_len),
        atol=1e-5,
    )
    assert outputs.prs.prediction.shape == (batch_size, 1)
    assert outputs.prs.used_covariates is True

    imp_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    imp_mask[:, ::2] = True
    phase_targets = torch.full((batch_size, seq_len), PHASE_IGNORE_INDEX, dtype=torch.long)
    phase_targets[:, 1::3] = torch.randint(0, 2, (batch_size, len(range(1, seq_len, 3))))
    ga_targets = torch.tensor([[0.7, 0.2, 0.1, 0.0], [0.1, 0.6, 0.2, 0.1]], dtype=torch.float32)
    lai_targets = torch.randint(0, cfg.n_ancestry_pops, (batch_size, seq_len, 2))
    pheno_targets = torch.tensor([1.25, -0.5], dtype=torch.float32)

    targets = MultiTaskTargets(
        imputation_dosage=torch.randint(0, 3, (batch_size, seq_len)),
        imputation_mask=imp_mask,
        phasing_orientation=phase_targets,
        global_ancestry=ga_targets,
        local_ancestry=lai_targets,
        phenotype=pheno_targets,
    )

    optimizer = torch.optim.AdamW([*backbone.parameters(), *heads.parameters()], lr=1e-2)
    initial_loss: float | None = None
    final_loss = 0.0
    for step in range(4):
        optimizer.zero_grad()
        b_out = backbone(states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles)
        out = heads(b_out, covariates=covariates, positions_cm=positions_cm, chrom_ids=chrom_ids)
        loss_out = heads.compute_loss(out, targets)
        assert set(loss_out.task_losses.keys()) == {
            "imputation",
            "phasing",
            "global_ancestry",
            "local_ancestry",
            "prs",
        }
        assert bool(torch.isfinite(loss_out.total_loss))
        assert float(loss_out.total_loss.detach()) >= 0.0
        loss_out.total_loss.backward()

        grad_sq = 0.0
        for name, param in [*backbone.named_parameters(), *heads.named_parameters()]:
            assert param.grad is not None, f"missing gradient for {name}"
            assert bool(torch.isfinite(param.grad).all()), f"non-finite grad for {name}"
            grad_sq += float(param.grad.pow(2).sum())
        assert math.sqrt(grad_sq) < 100.0

        optimizer.step()
        step_loss = float(loss_out.total_loss.detach())
        if step == 0:
            initial_loss = step_loss
        final_loss = step_loss

    assert initial_loss is not None
    assert final_loss < initial_loss


def test_local_ancestry_parallel_smoother_matches_sequential_reference() -> None:
    torch.manual_seed(13)
    cfg = _small_config(n_ancestry_pops=4)
    head = LocalAncestryHead(cfg, lai_window_size=1)
    with torch.no_grad():
        head.raw_recomb_scale.fill_(0.8)

    batch_size, seq_len, n_pops = 2, 11, cfg.n_ancestry_pops
    emissions = torch.randn(batch_size, seq_len, n_pops, requires_grad=True)
    positions_cm = torch.linspace(0.0, 1.5, seq_len).unsqueeze(0).expand(batch_size, -1)
    chrom_ids = torch.ones((batch_size, seq_len), dtype=torch.long)
    chrom_ids[:, 6:] = 2

    parallel_log_post = head._forward_backward_log_posteriors(emissions, positions_cm, chrom_ids)
    seq_log_post = _reference_sequential_forward_backward(
        emissions,
        head.transition_logits,
        positions_cm=positions_cm,
        recomb_scale=head.raw_recomb_scale,
        chrom_ids=chrom_ids,
    )
    assert torch.allclose(parallel_log_post, seq_log_post, atol=1e-5)

    # Also check forward with block_states=None vs provided and use_smoother=False.
    token_states = torch.randn(batch_size, seq_len, cfg.d_model)
    no_smooth = head(token_states, use_smoother=False)
    with_blocks = head(
        token_states,
        block_states=torch.randn(batch_size, 2, cfg.d_model),
        positions_cm=positions_cm,
        chrom_ids=chrom_ids,
        use_smoother=True,
    )
    assert torch.allclose(
        no_smooth.posteriors.sum(dim=-1), torch.ones(batch_size, seq_len), atol=1e-5
    )
    assert torch.allclose(
        with_blocks.posteriors.sum(dim=-1), torch.ones(batch_size, seq_len), atol=1e-5
    )


def test_prs_covariate_conditioning_and_genotype_fallback() -> None:
    torch.manual_seed(21)
    cfg = _small_config(n_covariates=4)
    prs = PRSHead(cfg)
    genome_emb = torch.randn(3, cfg.d_model, requires_grad=True)
    covariates = torch.randn(3, cfg.n_covariates)

    fallback = prs(genome_emb, covariates=None)
    assert fallback.used_covariates is False
    assert torch.allclose(fallback.prediction, fallback.genotype_only_prediction)

    conditioned = prs(genome_emb, covariates=covariates)
    assert conditioned.used_covariates is True
    assert torch.allclose(conditioned.genotype_only_prediction, fallback.genotype_only_prediction)
    assert not torch.allclose(conditioned.prediction, fallback.prediction)

    loss = prs.compute_loss(conditioned, torch.randn(3))
    loss.backward()
    assert genome_emb.grad is not None
    assert bool(torch.isfinite(genome_emb.grad).all())

    with pytest.raises(ValueError, match="finite"):
        prs(genome_emb, covariates=torch.tensor([[float("nan"), 0.0, 0.0, 0.0]] * 3))

    cfg_no_cov = _small_config(n_covariates=0)
    prs_no_cov = PRSHead(cfg_no_cov)
    with pytest.raises(ValueError, match="n_covariates == 0"):
        prs_no_cov(genome_emb, covariates=covariates)


def test_prs_block_states_attention_pooling_and_masking() -> None:
    torch.manual_seed(29)
    cfg = _small_config(n_covariates=0)
    prs = PRSHead(cfg)
    genome_emb = torch.randn(2, cfg.d_model, requires_grad=True)
    block_states = torch.randn(2, 4, cfg.d_model, requires_grad=True)
    block_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])

    base = prs(genome_emb)
    with_blocks = prs(genome_emb, block_states=block_states, block_mask=block_mask)
    assert not torch.allclose(with_blocks.prediction, base.prediction)

    loss = prs.compute_loss(with_blocks, torch.randn(2))
    loss.backward()
    assert block_states.grad is not None
    assert bool(torch.isfinite(block_states.grad).all())
    assert torch.allclose(block_states.grad[0, 2:], torch.zeros_like(block_states.grad[0, 2:]))


def test_head_edge_cases_and_active_uncertainty_loss() -> None:
    cfg = _small_config(n_covariates=0, n_ancestry_pops=3)
    imp = ImputationHead(cfg)
    ph = PhasingHead(cfg)
    ga = GlobalAncestryHead(cfg)

    token_states = torch.randn(2, 6, cfg.d_model)
    imp_logits = imp(token_states)
    empty_mask = torch.zeros((2, 6), dtype=torch.bool)
    zero_imp_loss = imp.compute_loss(
        imp_logits, torch.zeros((2, 6), dtype=torch.long), mask=empty_mask
    )
    assert float(zero_imp_loss.detach()) == 0.0

    ph_logits = ph(token_states)
    all_hom = torch.full((2, 6), PHASE_IGNORE_INDEX, dtype=torch.long)
    zero_ph_loss = ph.compute_loss(ph_logits, all_hom)
    assert float(zero_ph_loss.detach()) == 0.0

    ga_out = ga(torch.randn(2, cfg.d_model))
    ce_loss = ga.compute_loss(ga_out, torch.tensor([0, 2], dtype=torch.long))
    assert float(ce_loss.detach()) > 0.0

    balancer = UncertaintyWeightedMultiTaskLoss()
    partial = balancer({"imputation": torch.tensor(1.5, requires_grad=True)})
    partial.total_loss.backward()
    assert balancer.log_vars["imputation"].grad is not None
    assert balancer.log_vars["prs"].grad is None

    with pytest.raises(ValueError, match="non-finite"):
        balancer({"imputation": torch.tensor(float("nan"))})


def test_predictor_end_to_end_outputs_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = _small_config(n_covariates=2, n_ancestry_pops=3)
    backbone = GenoformerBackbone(cfg)
    heads = MultiTaskHeads(cfg, lai_window_size=4)

    combined = _CombinedInferenceModule(backbone, heads)
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(combined, ckpt_dir, step=10, config=cfg.model_dump())

    log_stream = io.StringIO()
    logger = StructuredLogger("genoformer.predict", stream=log_stream)
    predictor = Predictor.from_checkpoint(ckpt_dir, verify_sha256=True, logger=logger)

    genome = _sample_tokenized_genome(n_loci=24)
    result_cov = predictor.predict(genome, covariates=[0.5, -1.2], sample_id="NA12878")
    result_nocov = predictor.predict(genome, covariates=None, sample_id="NA12878")

    assert result_cov.n_loci == 24
    assert len(result_cov.variants) == 24
    assert result_cov.prs.used_covariates is True
    assert result_nocov.prs.used_covariates is False
    assert result_cov.prs.genotype_only_scores == result_nocov.prs.genotype_only_scores
    assert result_cov.prs.scores != result_nocov.prs.scores

    assert math.isclose(sum(result_cov.global_ancestry.proportions.values()), 1.0, abs_tol=1e-4)
    assert sum(seg.n_loci for seg in result_cov.lai_intervals) == 24
    assert all(seg.start_bp <= seg.end_bp for seg in result_cov.lai_intervals)

    written = predictor.write_outputs(result_cov, tmp_path / "out")
    json_payload = json.loads(written["json"].read_text(encoding="utf-8"))
    assert json_payload["sample_id"] == "NA12878"
    assert len(json_payload["variants"]) == 24

    vcf_lines = written["vcf"].read_text(encoding="utf-8").splitlines()
    assert vcf_lines[0] == "##fileformat=VCFv4.2"
    header_idx = next(i for i, line in enumerate(vcf_lines) if line.startswith("#CHROM\t"))
    data_lines = vcf_lines[header_idx + 1 :]
    assert len(data_lines) == 24
    assert "IMPUTED" in data_lines[0]
    assert all(
        line.split("\t")[9].split(":")[0] in {"0|0", "0|1", "1|0", "1|1"} for line in data_lines
    )

    lai_lines = written["lai_tsv"].read_text(encoding="utf-8").splitlines()
    assert lai_lines[0].startswith("#chrom\tstart_bp\tend_bp")
    assert len(lai_lines) == 1 + len(result_cov.lai_intervals)

    records = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
    assert any(rec["message"] == "Completed single-genome prediction" for rec in records)


def test_validation_guards_and_ancestry_labels(tmp_path: Path) -> None:
    assert ancestry_labels_for_count(3) == ("AFR", "EUR", "EAS")
    assert ancestry_labels_for_count(5) == ("AFR", "EUR", "EAS", "SAS", "AMR")
    assert ancestry_labels_for_count(6) == ("AFR", "EUR", "EAS", "SAS", "AMR", "POP_5")
    with pytest.raises(ValueError, match="n_pops"):
        ancestry_labels_for_count(0)

    cfg = _small_config(n_covariates=2, n_ancestry_pops=3)
    imp = ImputationHead(cfg)
    ph = PhasingHead(cfg)
    ga = GlobalAncestryHead(cfg)
    lai = LocalAncestryHead(cfg, lai_window_size=4)
    prs = PRSHead(cfg, n_traits=2)

    toks = torch.randn(2, 6, cfg.d_model)
    with pytest.raises(ValueError, match="in \\{0, 1, 2\\}"):
        imp.compute_loss(imp(toks), torch.full((2, 6), 5, dtype=torch.long))
    with pytest.raises(ValueError, match="Phasing targets"):
        ph.compute_loss(ph(toks), torch.full((2, 6), 4, dtype=torch.long))
    with pytest.raises(ValueError, match="finite"):
        ga.compute_loss(
            ga(torch.randn(2, cfg.d_model)),
            torch.tensor([[-0.1, 0.6, 0.5], [0.2, 0.4, 0.4]], dtype=torch.float32),
        )

    lai_out = lai(toks)
    lai_2d_loss = lai.compute_loss(lai_out, torch.randint(0, 3, (2, 6)))
    assert float(lai_2d_loss.detach()) >= 0.0
    with pytest.raises(ValueError, match="local ancestry labels"):
        lai.compute_loss(lai_out, torch.full((2, 6), 9, dtype=torch.long))

    prs_out = prs(torch.randn(2, cfg.d_model), covariates=torch.randn(2, 2))
    prs_2d_loss = prs.compute_loss(prs_out, torch.randn(2, 2))
    assert float(prs_2d_loss.detach()) >= 0.0

    backbone = GenoformerBackbone(cfg)
    heads = MultiTaskHeads(cfg, n_prs_traits=2, lai_window_size=4)
    with pytest.raises(ValueError, match="ancestry_labels"):
        Predictor(backbone, heads, ancestry_labels=("AFR", "EUR"))

    predictor = Predictor(backbone, heads)
    genome = _sample_tokenized_genome(n_loci=12)
    with pytest.raises(ValueError, match="sample_id"):
        predictor.predict(genome, sample_id="../bad")
    with pytest.raises(ValueError, match="Single-genome inference"):
        predictor.predict(genome, covariates=torch.randn(2, 2))

    res = predictor.predict(genome, sample_id="VALID_01")
    with pytest.raises(ValueError, match="sample_id"):
        predictor.write_outputs(res, tmp_path, prefix="bad/name")
