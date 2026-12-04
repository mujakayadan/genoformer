"""Tests for GenoformerModelConfig, FactorizedSNPEmbedding, and ContinuousGenomicRelativeBias (T-007)."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import torch

from genoformer.data.loader import ChipMaskCollator, CohortSample
from genoformer.data.tokens import (
    STATE_HET_01,
    STATE_HET_10,
    STATE_HET_UNPHASED,
    STATE_HOM_ALT,
    STATE_HOM_REF,
    STATE_INDEL,
    STATE_MASK,
    STATE_UNPROBED,
    STATE_VOCAB_SIZE,
)
from genoformer.logger import StructuredLogger
from genoformer.model import (
    ContinuousGenomicRelativeBias,
    FactorizedSNPEmbedding,
    GenoformerModelConfig,
    encode_allele_tensor,
    normalize_bp_tensor,
)
from genoformer.tokenizer.vocab import (
    CHROM_TO_ID,
    STATE_VOCAB,
    AlleleCode,
    StateToken,
    normalize_bp,
)


def _make_config(**overrides: object) -> GenoformerModelConfig:
    defaults: dict[str, object] = {
        "d_model": 32,
        "n_heads": 4,
        "n_local_layers": 2,
        "n_global_layers": 1,
        "window_size": 16,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "coord_num_frequencies": 8,
        "rel_bias_hidden_dim": 16,
    }
    defaults.update(overrides)
    return GenoformerModelConfig.model_validate(defaults)


def test_model_config_validation_and_derived_properties() -> None:
    cfg = GenoformerModelConfig()
    assert cfg.vocab_size == 8
    assert cfg.n_chromosomes == 25
    assert cfg.n_alleles == 5
    assert cfg.head_dim == 32
    assert cfg.mlp_hidden_dim == 1024

    with pytest.raises(ValueError, match="divisible by n_heads"):
        GenoformerModelConfig(d_model=30, n_heads=4)

    with pytest.raises(ValueError):
        GenoformerModelConfig(dropout=1.0)

    with pytest.raises(ValueError):
        GenoformerModelConfig.model_validate({"unknown_key": 1})


def test_factorized_token_consistency_with_data_tokens_and_tokenizer_vocab() -> None:
    cfg = _make_config()
    assert cfg.vocab_size == STATE_VOCAB_SIZE == len(STATE_VOCAB) == 8

    expected_state_ids = (
        STATE_HOM_REF,
        STATE_HET_UNPHASED,
        STATE_HOM_ALT,
        STATE_HET_01,
        STATE_HET_10,
        STATE_INDEL,
        STATE_MASK,
        STATE_UNPROBED,
    )
    assert tuple(int(tok) for tok in StateToken) == expected_state_ids

    log_stream = io.StringIO()
    logger = StructuredLogger("genoformer.model.embeddings", stream=log_stream)
    emb = FactorizedSNPEmbedding(cfg, logger=logger)
    emb.eval()

    states = torch.tensor([list(expected_state_ids)], dtype=torch.long)
    chroms = torch.full((1, 8), CHROM_TO_ID["22"], dtype=torch.long)
    bp = torch.linspace(16_000_000, 16_080_000, 8, dtype=torch.long).unsqueeze(0)
    norm_bp = normalize_bp_tensor(chroms, bp)
    assert pytest.approx(float(norm_bp[0, 0]), rel=1e-6) == normalize_bp("22", 16_000_000)

    cm = torch.linspace(0.0, 1.5, 8, dtype=torch.float32).unsqueeze(0)
    ref_codes = torch.full((1, 8), int(AlleleCode.A), dtype=torch.long)
    alt_codes = torch.full((1, 8), int(AlleleCode.G), dtype=torch.long)

    out_codes = emb(states, chroms, norm_bp, cm, ref_codes, alt_codes)
    assert out_codes.shape == (1, 8, cfg.d_model)
    assert torch.isfinite(out_codes).all()

    # ASCII allele codes emitted by ZarrCohortDataset must match AlleleCode tensors identically.
    ref_ascii = torch.full((1, 8), ord("A"), dtype=torch.uint8)
    alt_ascii = torch.full((1, 8), ord("G"), dtype=torch.uint8)
    assert torch.equal(encode_allele_tensor(ref_ascii), ref_codes)
    out_ascii = emb(states, chroms, norm_bp, cm, ref_ascii, alt_ascii)
    assert torch.allclose(out_codes, out_ascii, atol=1e-6)

    # Swapping ref/alt alleles produces distinct locus embeddings.
    out_swapped = emb(states, chroms, norm_bp, cm, alt_codes, ref_codes)
    assert not torch.allclose(out_codes, out_swapped)

    # Distinct state tokens produce distinct embeddings at identical coordinates.
    same_coord_states = torch.tensor([list(expected_state_ids)], dtype=torch.long)
    same_norm_bp = torch.full((1, 8), 0.25, dtype=torch.float32)
    same_cm = torch.full((1, 8), 0.5, dtype=torch.float32)
    out_same_locus = emb(same_coord_states, chroms, same_norm_bp, same_cm, ref_codes, alt_codes)
    pairwise_diffs = torch.cdist(out_same_locus[0], out_same_locus[0])
    off_diag = pairwise_diffs + torch.eye(8) * 10.0
    assert float(off_diag.detach().min()) > 1e-2

    log_record = json.loads(log_stream.getvalue().strip().splitlines()[0])
    assert log_record["component"] == "genoformer.model.embeddings"
    assert log_record["fields"]["vocab_size"] == 8


def test_arbitrary_snp_subset_spacings_without_fixed_index_assumptions() -> None:
    cfg = _make_config()
    emb = FactorizedSNPEmbedding(cfg)
    rel_bias = ContinuousGenomicRelativeBias(cfg)
    emb.eval()
    rel_bias.eval()

    n_dense = 20
    torch.manual_seed(7)
    states = torch.randint(0, cfg.vocab_size, (2, n_dense))
    chroms = torch.full((2, n_dense), CHROM_TO_ID["1"], dtype=torch.long)
    bp = torch.tensor(
        [100_000 + i * 2_500 + (i % 5) * 17_000 for i in range(n_dense)],
        dtype=torch.long,
    ).repeat(2, 1)
    norm_bp = normalize_bp_tensor(chroms, bp)
    cm = torch.cumsum(torch.linspace(0.002, 0.15, n_dense), dim=0).unsqueeze(0).repeat(2, 1)
    ref = torch.randint(0, cfg.n_alleles, (2, n_dense))
    alt = torch.randint(0, cfg.n_alleles, (2, n_dense))

    full_emb = emb(states, chroms, norm_bp, cm, ref, alt)
    full_bias = rel_bias(bp, cm, chrom_ids=chroms)
    assert full_bias.shape == (2, cfg.n_heads, n_dense, n_dense)

    # Arbitrary sparse microarray subset of indices.
    subset_idx = torch.tensor([0, 2, 7, 13, 18], dtype=torch.long)
    sub_emb = emb(
        states[:, subset_idx],
        chroms[:, subset_idx],
        norm_bp[:, subset_idx],
        cm[:, subset_idx],
        ref[:, subset_idx],
        alt[:, subset_idx],
    )
    sub_bias = rel_bias(bp[:, subset_idx], cm[:, subset_idx], chrom_ids=chroms[:, subset_idx])

    assert torch.allclose(sub_emb, full_emb[:, subset_idx], atol=1e-6)
    expected_sub_bias = full_bias[:, :, subset_idx][:, :, :, subset_idx]
    assert torch.allclose(sub_bias, expected_sub_bias, atol=1e-6)


def test_relative_bias_block_slices_and_delta_apis_match() -> None:
    cfg = _make_config(n_heads=6, d_model=48)
    rel_bias = ContinuousGenomicRelativeBias(cfg)
    rel_bias.eval()

    batch_size, n_blocks, win_q, win_kv = 2, 3, 8, 12
    bp_q = torch.randint(10_000, 50_000_000, (batch_size, n_blocks, win_q), dtype=torch.long)
    bp_k = torch.randint(10_000, 50_000_000, (batch_size, n_blocks, win_kv), dtype=torch.long)
    cm_q = torch.rand((batch_size, n_blocks, win_q), dtype=torch.float32) * 20.0
    cm_k = torch.rand((batch_size, n_blocks, win_kv), dtype=torch.float32) * 20.0
    chrom_q = torch.full((batch_size, n_blocks, win_q), 2, dtype=torch.long)
    chrom_k = torch.full((batch_size, n_blocks, win_kv), 2, dtype=torch.long)
    chrom_k[:, 1, :4] = 3  # Inject cross-chromosome boundary inside block 1.

    block_bias = rel_bias(
        bp_q,
        cm_q,
        key_positions_bp=bp_k,
        key_positions_cm=cm_k,
        chrom_ids=chrom_q,
        key_chrom_ids=chrom_k,
    )
    assert block_bias.shape == (batch_size, n_blocks, cfg.n_heads, win_q, win_kv)
    assert torch.isfinite(block_bias).all()

    delta_bp = (bp_q.to(torch.float64).unsqueeze(-1) - bp_k.to(torch.float64).unsqueeze(-2)).to(
        torch.float32
    )
    delta_cm = cm_q.unsqueeze(-1) - cm_k.unsqueeze(-2)
    same_chrom = chrom_q.unsqueeze(-1) == chrom_k.unsqueeze(-2)
    bias_deltas = rel_bias.bias_from_deltas(delta_bp, delta_cm, same_chrom=same_chrom)
    assert torch.allclose(block_bias, bias_deltas, atol=1e-6)

    # High-bp coordinates (~200M bp) must retain 1-bp precision without float32 cancellation.
    high_bp = torch.tensor([[200_000_000, 200_000_005]], dtype=torch.long)
    high_cm = torch.tensor([[150.0, 150.0]], dtype=torch.float32)
    high_bias = rel_bias(high_bp, high_cm)
    assert not torch.allclose(high_bias[:, :, 0, 1], high_bias[:, :, 0, 0], atol=1e-6)


@pytest.mark.parametrize("missing_ratio", [0.0, 0.5, 0.88, 0.95, 1.0])
def test_shape_invariance_across_variable_missingness_ratios(missing_ratio: float) -> None:
    cfg = _make_config()
    emb = FactorizedSNPEmbedding(cfg)
    emb.eval()

    batch_size, seq_len = 3, 64
    rng = np.random.default_rng(42)
    states_np = rng.integers(0, 5, size=(batch_size, seq_len), dtype=np.int64)
    n_missing = round(missing_ratio * seq_len)
    if n_missing > 0:
        for b_idx in range(batch_size):
            missing_cols = rng.choice(seq_len, size=n_missing, replace=False)
            half = n_missing // 2
            states_np[b_idx, missing_cols[:half]] = STATE_UNPROBED
            states_np[b_idx, missing_cols[half:]] = STATE_MASK

    states = torch.from_numpy(states_np)
    chroms = torch.full((batch_size, seq_len), 22, dtype=torch.long)
    norm_bp = torch.linspace(0.1, 0.9, seq_len, dtype=torch.float32).repeat(batch_size, 1)
    cm = torch.linspace(0.0, 4.0, seq_len, dtype=torch.float32).repeat(batch_size, 1)
    ref = torch.zeros((batch_size, seq_len), dtype=torch.long)
    alt = torch.ones((batch_size, seq_len), dtype=torch.long)

    out = emb(states, chroms, norm_bp, cm, ref, alt)
    assert out.shape == (batch_size, seq_len, cfg.d_model)
    assert torch.isfinite(out).all()


def test_gradient_flow_and_bf16_compatibility() -> None:
    cfg = _make_config(dropout=0.1)
    emb = FactorizedSNPEmbedding(cfg)
    rel_bias = ContinuousGenomicRelativeBias(cfg)

    batch_size, seq_len = 2, 17
    states = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    chroms = torch.randint(1, cfg.n_chromosomes + 1, (batch_size, seq_len))
    bp = torch.randint(1_000, 10_000_000, (batch_size, seq_len), dtype=torch.long)
    norm_bp = normalize_bp_tensor(chroms, bp)
    cm = torch.linspace(0.0, 5.0, seq_len).repeat(batch_size, 1)
    ref = torch.randint(0, cfg.n_alleles, (batch_size, seq_len))
    alt = torch.randint(0, cfg.n_alleles, (batch_size, seq_len))

    x = emb(states, chroms, norm_bp, cm, ref, alt)
    bias = rel_bias(bp, cm, chrom_ids=chroms)
    attn_weights = torch.softmax(bias, dim=-1).mean(dim=1)
    loss = (attn_weights @ x).pow(2).mean()
    loss.backward()

    for module_name, module in (("embedding", emb), ("rel_bias", rel_bias)):
        for param_name, param in module.named_parameters():
            assert param.grad is not None, f"Missing grad for {module_name}.{param_name}"
            assert torch.isfinite(param.grad).all(), (
                f"Non-finite grad for {module_name}.{param_name}"
            )
            assert float(param.grad.abs().sum()) > 0.0, f"Zero grad for {module_name}.{param_name}"

    # Mixed precision bf16 forward pass compatibility.
    emb_bf16 = emb.to(dtype=torch.bfloat16)
    rel_bf16 = rel_bias.to(dtype=torch.bfloat16)
    x_bf16 = emb_bf16(states, chroms, norm_bp, cm, ref, alt)
    bias_bf16 = rel_bf16(bp, cm, chrom_ids=chroms)
    assert x_bf16.dtype == torch.bfloat16
    assert bias_bf16.dtype == torch.bfloat16
    assert torch.isfinite(x_bf16).all()
    assert torch.isfinite(bias_bf16).all()


def test_integration_with_chip_mask_collator_batch() -> None:
    rng = np.random.default_rng(9)
    n_loci = 32
    samples = [
        CohortSample(
            sample_id=f"s{i}",
            shard_id="shard_0",
            chromosomes=np.full(n_loci, 22, dtype=np.uint8),
            positions_bp=np.arange(16_000_000, 16_000_000 + n_loci * 1000, 1000, dtype=np.int64),
            positions_cm=np.linspace(0.0, 2.5, n_loci, dtype=np.float32),
            ref_alleles=np.full(n_loci, ord("C"), dtype=np.uint8),
            alt_alleles=np.full(n_loci, ord("T"), dtype=np.uint8),
            hap0=rng.integers(0, 2, size=n_loci, dtype=np.uint8),
            hap1=rng.integers(0, 2, size=n_loci, dtype=np.uint8),
            lai_hap0=np.zeros(n_loci, dtype=np.uint8),
            lai_hap1=np.ones(n_loci, dtype=np.uint8),
            global_ancestry=np.array([0.5, 0.3, 0.2], dtype=np.float32),
            chip_masks={},
        )
        for i in range(4)
    ]
    batch = ChipMaskCollator(seed=11)(samples)
    assert batch.view_b is not None

    cfg = _make_config()
    emb = FactorizedSNPEmbedding(cfg)
    rel_bias = ContinuousGenomicRelativeBias(cfg)

    chroms = torch.from_numpy(batch.chromosomes).to(torch.long)
    bp = torch.from_numpy(batch.positions_bp).to(torch.long)
    norm_bp = normalize_bp_tensor(chroms, bp)
    cm = torch.from_numpy(batch.positions_cm)
    ref = torch.from_numpy(batch.ref_alleles)
    alt = torch.from_numpy(batch.alt_alleles)

    out_a = emb(torch.from_numpy(batch.view_a.input_states), chroms, norm_bp, cm, ref, alt)
    out_b = emb(torch.from_numpy(batch.view_b.input_states), chroms, norm_bp, cm, ref, alt)
    bias = rel_bias(bp, cm, chrom_ids=chroms)

    assert out_a.shape == (4, n_loci, cfg.d_model)
    assert out_b.shape == (4, n_loci, cfg.d_model)
    assert bias.shape == (4, cfg.n_heads, n_loci, n_loci)


def test_boundary_validation_rejects_invalid_inputs_and_logs_errors() -> None:
    cfg = _make_config()
    log_stream = io.StringIO()
    logger = StructuredLogger("genoformer.model.embeddings", stream=log_stream)
    emb = FactorizedSNPEmbedding(cfg, logger=logger)
    rel_bias = ContinuousGenomicRelativeBias(cfg, logger=logger)

    valid_states = torch.zeros((2, 4), dtype=torch.long)
    valid_chroms = torch.ones((2, 4), dtype=torch.long)
    valid_norm_bp = torch.full((2, 4), 0.5, dtype=torch.float32)
    valid_cm = torch.full((2, 4), 1.0, dtype=torch.float32)
    valid_alleles = torch.zeros((2, 4), dtype=torch.long)

    with pytest.raises(ValueError, match="states"):
        emb(
            torch.full((2, 4), 9, dtype=torch.long),
            valid_chroms,
            valid_norm_bp,
            valid_cm,
            valid_alleles,
            valid_alleles,
        )

    with pytest.raises(ValueError, match="chrom_ids"):
        emb(
            valid_states,
            torch.full((2, 4), 26, dtype=torch.long),
            valid_norm_bp,
            valid_cm,
            valid_alleles,
            valid_alleles,
        )

    with pytest.raises(ValueError, match="norm_bp"):
        emb(
            valid_states,
            valid_chroms,
            torch.full((2, 4), 1.5),
            valid_cm,
            valid_alleles,
            valid_alleles,
        )

    with pytest.raises(ValueError, match="positions_cm"):
        emb(
            valid_states,
            valid_chroms,
            valid_norm_bp,
            torch.full((2, 4), -0.1),
            valid_alleles,
            valid_alleles,
        )

    with pytest.raises(ValueError, match="unrecognized"):
        emb(
            valid_states,
            valid_chroms,
            valid_norm_bp,
            valid_cm,
            torch.full((2, 4), 99),
            valid_alleles,
        )

    with pytest.raises(ValueError, match="key_positions_bp and key_positions_cm"):
        rel_bias(valid_chroms, valid_cm, key_positions_bp=valid_chroms)

    with pytest.raises(ValueError, match="key_chrom_ids"):
        rel_bias(valid_chroms, valid_cm, key_chrom_ids=valid_chroms)

    records = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
    assert any(r["level"] == "ERROR" for r in records)
