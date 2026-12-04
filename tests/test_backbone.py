"""Tests for LocalLDWindowAttention, GenoformerBackbone, and safetensors checkpoints."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from genoformer.logger import StructuredLogger
from genoformer.model.attention import LocalLDWindowAttention, natten_available
from genoformer.model.backbone import (
    BackboneOutput,
    ChromosomeArmAggregator,
    GenoformerBackbone,
)
from genoformer.model.checkpoints import (
    MANIFEST_FILENAME,
    METADATA_FILENAME,
    WEIGHTS_FILENAME,
    CheckpointIntegrityError,
    load_checkpoint,
    save_checkpoint,
    verify_checkpoint_manifest,
)
from genoformer.model.config import GenoformerModelConfig
from genoformer.model.embeddings import ContinuousGenomicRelativeBias


@pytest.mark.parametrize(
    ("seq_len", "window_size", "chunk_size"),
    [
        (1, 5, 4),
        (13, 7, 5),
        (37, 6, 8),
        (65, 11, 16),
    ],
)
def test_local_ld_attention_chunked_matches_masked_reference(
    seq_len: int,
    window_size: int,
    chunk_size: int,
) -> None:
    torch.manual_seed(42)
    attn = LocalLDWindowAttention(
        d_model=32,
        n_heads=4,
        window_size=window_size,
        chunk_size=chunk_size,
        macro_chunk_batch=2,
        use_internal_rel_bias=True,
    )
    attn.eval()

    x = torch.randn(3, seq_len, 32, dtype=torch.float32)
    bp = torch.linspace(1_000.0, 250_000.0, seq_len).unsqueeze(0).repeat(3, 1)
    cm = torch.linspace(0.0, 3.0, seq_len).unsqueeze(0).repeat(3, 1)
    chrom = torch.ones(3, seq_len, dtype=torch.long)
    if seq_len > 4:
        chrom[:, seq_len // 2 :] = 2

    mask = torch.ones(3, seq_len, dtype=torch.bool)
    if seq_len > 2:
        mask[1, -2:] = False
    # Exercise an entirely masked sample to confirm zero NaNs in forward/backward.
    mask[2, :] = False

    out_ref = attn(
        x,
        attention_mask=mask,
        positions_bp=bp,
        positions_cm=cm,
        chromosomes=chrom,
        backend="reference",
    )
    out_chunked = attn(
        x,
        attention_mask=mask,
        positions_bp=bp,
        positions_cm=cm,
        chromosomes=chrom,
        backend="chunked",
    )

    assert out_ref.shape == x.shape
    assert out_chunked.shape == x.shape
    assert torch.isfinite(out_chunked).all()
    torch.testing.assert_close(out_chunked, out_ref, atol=1e-4, rtol=0.0)
    # Fully masked batch element must remain exact zero.
    assert torch.equal(out_chunked[2], torch.zeros_like(out_chunked[2]))


def test_local_ld_attention_gradient_flow_and_unbiased_parity() -> None:
    torch.manual_seed(7)
    attn = LocalLDWindowAttention(
        d_model=24,
        n_heads=3,
        window_size=9,
        chunk_size=7,
        macro_chunk_batch=2,
        use_internal_rel_bias=True,
    )
    x = torch.randn(2, 29, 24, requires_grad=True)
    bp = torch.arange(29, dtype=torch.float32).unsqueeze(0).repeat(2, 1) * 1_500.0
    cm = torch.arange(29, dtype=torch.float32).unsqueeze(0).repeat(2, 1) * 0.05

    attn.eval()
    out_auto = attn(x, positions_bp=bp, positions_cm=cm, backend="auto")
    out_ref = attn(x, positions_bp=bp, positions_cm=cm, backend="reference")
    torch.testing.assert_close(out_auto, out_ref, atol=1e-4, rtol=0.0)

    loss = out_auto.pow(2).mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0
    for param in attn.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_local_ld_attention_natten_fallback_and_explicit_guard() -> None:
    attn = LocalLDWindowAttention(d_model=16, n_heads=2, window_size=5, chunk_size=4)
    x = torch.randn(1, 10, 16)
    out = attn(x, backend="auto")
    assert out.shape == (1, 10, 16)

    if not natten_available() or not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="natten backend requested"):
            attn(x, backend="natten")


class _ToyTiedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_in = nn.Linear(8, 8)
        self.proj_out = nn.Linear(8, 8)
        # Tied weight storage tests safetensors shared-pointer handling.
        self.proj_out.weight = self.proj_in.weight


def test_safetensors_checkpoint_roundtrip_and_tied_weights(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = _ToyTiedModel()
    log_stream = io.StringIO()
    logger = StructuredLogger("genoformer.checkpoints", stream=log_stream)

    ckpt_dir = tmp_path / "ckpt_step_50"
    save_checkpoint(
        model,
        ckpt_dir,
        step=50,
        epoch=2,
        config={"d_model": 8},
        extra_metadata={"loss": 0.123},
        logger=logger,
    )

    assert (ckpt_dir / WEIGHTS_FILENAME).is_file()
    assert (ckpt_dir / METADATA_FILENAME).is_file()
    assert (ckpt_dir / MANIFEST_FILENAME).is_file()

    restored = _ToyTiedModel()
    with torch.no_grad():
        for param in restored.parameters():
            param.zero_()

    loaded = load_checkpoint(ckpt_dir, model=restored, logger=logger)
    assert loaded.metadata["step"] == 50
    assert loaded.metadata["epoch"] == 2
    assert loaded.metadata["config"] == {"d_model": 8}
    assert loaded.metadata["extra"] == {"loss": 0.123}

    for name, param in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], param)

    log_lines = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
    assert len(log_lines) == 2
    assert log_lines[0]["component"] == "genoformer.checkpoints"


def test_checkpoint_sha256_tamper_rejection(tmp_path: Path) -> None:
    model = _ToyTiedModel()
    ckpt_dir = save_checkpoint(model, tmp_path / "ckpt")
    verify_checkpoint_manifest(ckpt_dir)

    weights_path = ckpt_dir / WEIGHTS_FILENAME
    raw_bytes = bytearray(weights_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    weights_path.write_bytes(bytes(raw_bytes))

    with pytest.raises(CheckpointIntegrityError, match="SHA-256"):
        load_checkpoint(ckpt_dir)


def test_checkpoint_metadata_tamper_and_path_traversal_rejection(tmp_path: Path) -> None:
    model = _ToyTiedModel()
    ckpt_dir = save_checkpoint(model, tmp_path / "ckpt_meta")

    meta_path = ckpt_dir / METADATA_FILENAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["step"] = 999
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="SHA-256"):
        verify_checkpoint_manifest(ckpt_dir)

    ckpt_traversal = save_checkpoint(model, tmp_path / "ckpt_traversal")
    manifest_path = ckpt_traversal / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["../escape.txt"] = {"sha256": "0" * 64, "size_bytes": 1}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="traversal"):
        verify_checkpoint_manifest(ckpt_traversal)


def test_checkpoint_rejects_pickle_suffixes_and_uses_zero_pickle() -> None:
    with pytest.raises(CheckpointIntegrityError, match="Unsupported checkpoint suffix"):
        load_checkpoint("model.pt")
    with pytest.raises(CheckpointIntegrityError, match="Unsupported checkpoint suffix"):
        load_checkpoint("weights.pkl")

    checkpoints_path = Path(__file__).resolve().parents[1] / "src/genoformer/model/checkpoints.py"
    source = checkpoints_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "pickle" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.module is None or "pickle" not in node.module
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "torch"
        ):
            # Ensure torch.load is never referenced in checkpoints.py.
            assert node.attr != "load"


def test_local_attention_with_continuous_genomic_bias_high_bp_parity() -> None:
    torch.manual_seed(99)
    cfg = GenoformerModelConfig(
        d_model=32,
        n_heads=4,
        n_local_layers=1,
        n_global_layers=1,
        window_size=9,
        dropout=0.0,
        attention_dropout=0.0,
        use_natten=False,
    )
    rel_bias = ContinuousGenomicRelativeBias(cfg)
    attn = LocalLDWindowAttention(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        window_size=cfg.window_size,
        chunk_size=6,
        macro_chunk_batch=2,
        use_natten=False,
        rel_bias=rel_bias,
    )
    attn.eval()

    seq_len = 25
    x = torch.randn(2, seq_len, cfg.d_model)
    bp = torch.arange(200_000_000, 200_000_000 + seq_len * 5, 5, dtype=torch.int64)
    bp = bp.unsqueeze(0).repeat(2, 1)
    cm = torch.linspace(12.0, 12.25, seq_len).unsqueeze(0).repeat(2, 1)
    chrom = torch.ones(2, seq_len, dtype=torch.long)

    out_ref = attn(
        x,
        positions_bp=bp,
        positions_cm=cm,
        chromosomes=chrom,
        backend="reference",
    )
    out_chk = attn(
        x,
        positions_bp=bp,
        positions_cm=cm,
        chromosomes=chrom,
        backend="chunked",
    )
    torch.testing.assert_close(out_chk, out_ref, atol=1e-4, rtol=0.0)


def test_chromosome_arm_aggregator_handles_partial_and_empty_masks() -> None:
    torch.manual_seed(17)
    agg = ChromosomeArmAggregator(
        d_model=32,
        n_heads=4,
        n_global_layers=2,
        block_size=8,
        dropout=0.0,
        attention_dropout=0.0,
    )
    tokens = torch.randn(3, 21, 32, requires_grad=True)
    mask = torch.ones(3, 21, dtype=torch.bool)
    mask[1, 9:] = False
    mask[2, :] = False
    chroms = torch.ones(3, 21, dtype=torch.long)
    chroms[:, 12:] = 3
    cms = torch.linspace(0.0, 4.0, 21).unsqueeze(0).repeat(3, 1)

    block_states, genome_emb, block_mask = agg(
        tokens,
        attention_mask=mask,
        chrom_ids=chroms,
        positions_cm=cms,
    )
    assert block_states.shape == (3, 3, 32)
    assert genome_emb.shape == (3, 32)
    assert block_mask.shape == (3, 3)
    assert torch.equal(block_mask[0], torch.tensor([True, True, True]))
    assert torch.equal(block_mask[1], torch.tensor([True, True, False]))
    assert torch.equal(block_mask[2], torch.tensor([False, False, False]))
    assert torch.isfinite(block_states).all()
    assert torch.isfinite(genome_emb).all()
    assert torch.equal(block_states[2], torch.zeros_like(block_states[2]))

    (block_states.sum() + genome_emb.sum()).backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()


@pytest.mark.parametrize("seq_len", [13, 32, 75])
def test_genoformer_backbone_forward_backward_across_lengths(seq_len: int) -> None:
    torch.manual_seed(123)
    cfg = GenoformerModelConfig(
        d_model=32,
        n_heads=4,
        n_local_layers=2,
        n_global_layers=2,
        window_size=16,
        dropout=0.0,
        attention_dropout=0.0,
        use_natten=False,
    )
    backbone = GenoformerBackbone(cfg, block_size=16)

    batch_size = 2
    states = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), dtype=torch.long)
    chrom_ids = torch.ones((batch_size, seq_len), dtype=torch.long)
    if seq_len > 6:
        chrom_ids[:, seq_len // 2 :] = 2
    positions_bp = (
        torch.arange(1_000_000, 1_000_000 + seq_len * 2_000, 2_000, dtype=torch.int64)
        .unsqueeze(0)
        .repeat(batch_size, 1)
    )
    positions_cm = torch.linspace(0.0, 2.0, seq_len).unsqueeze(0).repeat(batch_size, 1)
    ref_alleles = torch.randint(0, cfg.n_alleles, (batch_size, seq_len), dtype=torch.long)
    alt_alleles = torch.randint(0, cfg.n_alleles, (batch_size, seq_len), dtype=torch.long)
    attn_mask = torch.ones((batch_size, seq_len), dtype=torch.bool)
    attn_mask[1, -2:] = False

    out = backbone(
        states,
        chrom_ids,
        positions_bp,
        positions_cm,
        ref_alleles,
        alt_alleles,
        attention_mask=attn_mask,
    )
    assert isinstance(out, BackboneOutput)
    expected_blocks = (seq_len + 15) // 16
    assert out.token_states.shape == (batch_size, seq_len, cfg.d_model)
    assert out.block_states.shape == (batch_size, expected_blocks, cfg.d_model)
    assert out.genome_embedding.shape == (batch_size, cfg.d_model)
    assert torch.isfinite(out.token_states).all()
    assert torch.isfinite(out.block_states).all()
    assert torch.isfinite(out.genome_embedding).all()

    loss = (
        out.token_states.pow(2).mean()
        + out.block_states.pow(2).mean()
        + out.genome_embedding.pow(2).mean()
    )
    loss.backward()

    grad_norms = [p.grad.abs().sum().item() for p in backbone.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(p.grad).all() for p in backbone.parameters() if p.grad is not None)


def test_genoformer_backbone_safetensors_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(55)
    cfg = GenoformerModelConfig(
        d_model=32,
        n_heads=4,
        n_local_layers=2,
        n_global_layers=1,
        window_size=8,
        dropout=0.0,
        attention_dropout=0.0,
        use_natten=False,
    )
    backbone = GenoformerBackbone(cfg, block_size=8)
    backbone.eval()

    ckpt_dir = save_checkpoint(
        backbone,
        tmp_path / "backbone_ckpt",
        step=100,
        config=cfg.model_dump(),
    )
    reloaded = GenoformerBackbone(cfg, block_size=8)
    reloaded.eval()
    load_checkpoint(ckpt_dir, model=reloaded)

    states = torch.randint(0, cfg.vocab_size, (1, 20), dtype=torch.long)
    chrom_ids = torch.ones((1, 20), dtype=torch.long)
    bp = torch.arange(100_000, 100_000 + 20 * 1_000, 1_000, dtype=torch.int64).unsqueeze(0)
    cm = torch.linspace(0.0, 1.0, 20).unsqueeze(0)
    ref = torch.zeros((1, 20), dtype=torch.long)
    alt = torch.ones((1, 20), dtype=torch.long)

    out_orig = backbone(states, chrom_ids, bp, cm, ref, alt)
    out_load = reloaded(states, chrom_ids, bp, cm, ref, alt)
    torch.testing.assert_close(out_orig.token_states, out_load.token_states)
    torch.testing.assert_close(out_orig.block_states, out_load.block_states)
    torch.testing.assert_close(out_orig.genome_embedding, out_load.genome_embedding)
