"""Unit and integration tests for Genoformer IBD bi-encoder and relative search index."""

from __future__ import annotations

import json
import socket
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO

import numpy as np
import pytest
import torch

from genoformer.ibd import (
    DEFAULT_MAX_GENOME_BYTES,
    IBDWindowBiEncoder,
    InMemoryCosineIndex,
    QdrantClientAdapter,
    WindowMatch,
    WindowRecord,
    aggregate_ibd_segments,
    estimate_kinship_degree,
    ibd_contrastive_loss,
)
from genoformer.logger import StructuredLogger
from genoformer.model import FactorizedSNPEmbedding, GenoformerModelConfig, normalize_bp_tensor


@dataclass(frozen=True)
class _StubBackboneOutput:
    token_states: torch.Tensor
    block_states: torch.Tensor
    genome_embedding: torch.Tensor


def _unused_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_biencoder_l2_normalization_and_byte_budget() -> None:
    torch.manual_seed(7)
    log_stream = StringIO()
    logger = StructuredLogger("genoformer.test.ibd", stream=log_stream)
    encoder = IBDWindowBiEncoder.from_config(
        GenoformerModelConfig(d_model=64, n_heads=4, dropout=0.0, ibd_dim=64),
        window_cm=1.5,
        storage_dtype="float16",
        n_haplotypes=2,
        logger=logger,
    )

    seq_len = 120
    # Two chromosomes (chr1 and chr2), ~4.5 cM each -> 6 canonical 1.5 cM windows.
    chrom_ids = torch.cat(
        [torch.ones(60, dtype=torch.long), torch.full((60,), 2, dtype=torch.long)]
    )
    positions_cm = torch.cat(
        [
            torch.linspace(0.0, 4.4, steps=60),
            torch.linspace(0.0, 4.4, steps=60),
        ]
    )
    positions_bp = torch.arange(1, seq_len + 1, dtype=torch.long) * 10_000
    token_states = torch.randn(2, seq_len, 64)

    out_fp32 = encoder(
        token_states,
        chrom_ids,
        positions_cm,
        positions_bp=positions_bp,
        cast_storage=False,
    )
    assert out_fp32.embeddings.dtype == torch.float32
    assert out_fp32.embeddings.shape == (2, 6, 64)
    norms = torch.linalg.norm(out_fp32.embeddings, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert out_fp32.within_byte_budget is True
    assert out_fp32.projected_full_genome_bytes <= DEFAULT_MAX_GENOME_BYTES
    assert log_stream.getvalue() == ""

    out_fp16 = encoder(
        token_states,
        chrom_ids,
        positions_cm,
        positions_bp=positions_bp,
        cast_storage=True,
    )
    assert out_fp16.embeddings.dtype == torch.float16
    norms_fp16 = torch.linalg.norm(out_fp16.embeddings.to(torch.float32), dim=-1)
    assert torch.allclose(norms_fp16, torch.ones_like(norms_fp16), atol=5e-3)

    # Exceeding budget should mark within_byte_budget=False and log a stderr warning.
    oversized_stream = StringIO()
    oversized_logger = StructuredLogger("genoformer.test.ibd", stream=oversized_stream)
    oversized = IBDWindowBiEncoder(
        d_model=64,
        window_cm=1.0,
        embed_dim=128,
        storage_dtype="float32",
        n_haplotypes=2,
        logger=oversized_logger,
    )
    oversized_out = oversized(token_states, chrom_ids, positions_cm)
    assert oversized_out.within_byte_budget is False
    assert oversized_out.projected_full_genome_bytes > DEFAULT_MAX_GENOME_BYTES
    warning_record = json.loads(oversized_stream.getvalue().strip())
    assert warning_record["level"] == "WARNING"
    assert "budget" in warning_record["message"].lower()


def test_biencoder_padding_mask_backbone_output_and_gradients() -> None:
    torch.manual_seed(11)
    encoder = IBDWindowBiEncoder(d_model=32, window_cm=1.5, embed_dim=16)

    chrom_ids = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.long)
    positions_cm = torch.tensor([0.2, 0.8, 1.7, 2.5, 0.0, 0.0], dtype=torch.float32)
    valid_mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, False, False, False, False],
        ]
    )
    token_states = torch.randn(2, 6, 32, requires_grad=True)
    backbone_out = _StubBackboneOutput(
        token_states=token_states,
        block_states=torch.zeros(2, 1, 32),
        genome_embedding=torch.zeros(2, 32),
    )

    out = encoder.encode_backbone_output(
        backbone_out,
        chrom_ids,
        positions_cm,
        valid_mask=valid_mask,
    )
    assert out.embeddings.shape == (2, 2, 16)
    assert out.window_mask.tolist() == [[True, True], [True, False]]
    # Masked-out second window of sample 1 must be zeroed.
    assert torch.allclose(out.embeddings[1, 1], torch.zeros(16))

    pos_states = token_states.detach() + 0.01 * torch.randn_like(token_states)
    out_pos = encoder(pos_states, chrom_ids, positions_cm, valid_mask=valid_mask)
    loss = ibd_contrastive_loss(
        out.embeddings,
        out_pos.embeddings,
        window_mask=out.window_mask & out_pos.window_mask,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert token_states.grad is not None
    assert torch.all(torch.isfinite(token_states.grad))
    for param in encoder.parameters():
        assert param.grad is not None
        assert torch.all(torch.isfinite(param.grad))


def test_segment_stitching_and_kinship_degrees() -> None:
    assert estimate_kinship_degree(2600.0) == "sibling"
    assert estimate_kinship_degree(860.0) == "first_cousin"
    assert estimate_kinship_degree(215.0) == "second_cousin"
    assert estimate_kinship_degree(72.0) == "third_cousin"
    assert estimate_kinship_degree(2.0) == "unrelated"

    # Two segments on chr1 separated by a 3.0 cM gap (exceeds max_gap_cm=1.5),
    # plus a 1-window noise spike that should be filtered by min_windows=2.
    matches = [
        WindowMatch("q", 0, "rel_a", 0, 1, 0, 0.0, 1.5, 100, 1500, 0.96),
        WindowMatch("q", 0, "rel_a", 0, 1, 1, 1.5, 3.0, 1501, 3000, 0.95),
        WindowMatch("q", 0, "rel_a", 0, 1, 2, 3.0, 4.5, 3001, 4500, 0.94),
        # Gap from 4.5 to 6.0 (1.5 cM) bridges if max_gap_cm=1.5, then another tract.
        WindowMatch("q", 0, "rel_a", 0, 1, 4, 6.0, 7.5, 6001, 7500, 0.93),
        WindowMatch("q", 0, "rel_a", 0, 1, 5, 7.5, 9.0, 7501, 9000, 0.92),
        # Separate tract after 4.5 cM gap
        WindowMatch("q", 0, "rel_a", 0, 1, 9, 13.5, 15.0, 13501, 15000, 0.91),
        WindowMatch("q", 0, "rel_a", 0, 1, 10, 15.0, 16.5, 15001, 16500, 0.90),
        WindowMatch("q", 0, "rel_a", 0, 1, 11, 16.5, 18.0, 16501, 18000, 0.89),
        # Single isolated window on chr2 -> filtered out
        WindowMatch("q", 0, "rel_a", 0, 2, 0, 0.0, 1.5, 100, 1500, 0.99),
    ]
    relatives = aggregate_ibd_segments(
        matches,
        min_similarity=0.80,
        max_gap_cm=1.5,
        min_segment_cm=4.0,
        min_windows=2,
    )
    assert len(relatives) == 1
    rel = relatives[0]
    assert rel.segment_count == 2
    assert rel.segments[0].start_cm == pytest.approx(0.0)
    assert rel.segments[0].end_cm == pytest.approx(9.0)
    assert rel.segments[1].start_cm == pytest.approx(13.5)
    assert rel.segments[1].end_cm == pytest.approx(18.0)
    assert rel.total_shared_cm == pytest.approx(13.5)


def test_planted_shared_haplotype_cousin_and_sibling_retrieval_f1() -> None:
    """Verify F1 >= 0.95 retrieving planted sibling, 1st, 2nd, and 3rd cousin IBD tracts."""
    rng = np.random.default_rng(12345)
    torch.manual_seed(12345)

    d_model = 48
    window_cm = 1.5
    snps_per_window = 6
    encoder = IBDWindowBiEncoder(
        d_model=d_model,
        window_cm=window_cm,
        embed_dim=48,
        storage_dtype="float32",
        n_haplotypes=1,
    )
    encoder.eval()

    # Build a synthetic multi-chromosome map spanning ~3,450 cM across 20 chromosomes
    # (115 windows per chromosome * 1.5 cM = 172.5 cM/chrom, 2,300 windows total).
    n_chroms = 20
    windows_per_chrom = 115
    total_windows = n_chroms * windows_per_chrom
    total_genome_cm = total_windows * window_cm  # 3450.0 cM
    seq_len = total_windows * snps_per_window

    chrom_ids = torch.repeat_interleave(
        torch.arange(1, n_chroms + 1, dtype=torch.long),
        windows_per_chrom * snps_per_window,
    )
    per_chrom_cm = torch.linspace(
        0.05, windows_per_chrom * window_cm - 0.05, steps=windows_per_chrom * snps_per_window
    )
    positions_cm = per_chrom_cm.repeat(n_chroms)
    positions_bp = torch.arange(1, seq_len + 1, dtype=torch.long) * 1_000

    def _random_hap_states() -> torch.Tensor:
        return torch.from_numpy(rng.normal(0.0, 1.0, size=(seq_len, d_model)).astype(np.float32))

    # Create proband + 12 unrelated distractors + 4 relatives (sibling, 1st/2nd/3rd cousin).
    sample_states: dict[str, torch.Tensor] = {"proband": _random_hap_states()}
    for idx in range(12):
        sample_states[f"unrelated_{idx}"] = _random_hap_states()

    # Plant contiguous multi-cM shared haplotype tracts per relationship degree.
    # Each tuple: (sample_id, expected_degree, list of (chrom_1_based, start_win, end_win_excl))
    planted_specs: list[tuple[str, str, list[tuple[int, int, int]]]] = [
        (
            "sibling",
            "sibling",
            [(c, 5, 90) for c in range(1, 21)],  # 20 * 85 * 1.5 = 2550 cM
        ),
        (
            "cousin_1",
            "first_cousin",
            [(c, 10, 48) for c in range(1, 16)],  # 15 * 38 * 1.5 = 855 cM
        ),
        (
            "cousin_2",
            "second_cousin",
            [(c, 20, 48) for c in range(1, 6)],  # 5 * 28 * 1.5 = 210 cM
        ),
        (
            "cousin_3",
            "third_cousin",
            [(2, 30, 54), (7, 40, 64)],  # 2 * 24 * 1.5 = 72 cM
        ),
    ]

    planted_windows: set[tuple[str, int, int]] = set()
    for rel_id, _deg, tracts in planted_specs:
        states = _random_hap_states()
        for chrom_1, w_start, w_end in tracts:
            base_win = (chrom_1 - 1) * windows_per_chrom
            snp_start = (base_win + w_start) * snps_per_window
            snp_end = (base_win + w_end) * snps_per_window
            states[snp_start:snp_end] = sample_states["proband"][snp_start:snp_end]
            for w_idx in range(w_start, w_end):
                planted_windows.add((rel_id, chrom_1, w_idx))
        sample_states[rel_id] = states

    sample_ids = list(sample_states.keys())
    batch_states = torch.stack([sample_states[sid] for sid in sample_ids], dim=0)
    with torch.no_grad():
        encoded = encoder(batch_states, chrom_ids, positions_cm, positions_bp=positions_bp)

    assert encoded.within_byte_budget is True
    records = encoded.to_window_records(sample_ids, haplotype_id=0)

    index = InMemoryCosineIndex(dimension=48, match_same_window=True)
    proband_records = [r for r in records if r.sample_id == "proband"]
    db_records = [r for r in records if r.sample_id != "proband"]
    index.upsert(db_records)

    raw_matches = index.search(proband_records, top_k=5, min_similarity=0.80)
    relatives = aggregate_ibd_segments(
        raw_matches,
        min_similarity=0.80,
        max_gap_cm=0.0,
        min_segment_cm=6.0,
        min_windows=4,
        genome_cm=total_genome_cm,
    )

    retrieved_by_id = {rel.target_sample_id: rel for rel in relatives}
    assert set(retrieved_by_id.keys()) == {"sibling", "cousin_1", "cousin_2", "cousin_3"}

    for rel_id, expected_degree, _tracts in planted_specs:
        assert retrieved_by_id[rel_id].kinship_degree == expected_degree

    predicted_windows: set[tuple[str, int, int]] = set()
    for rel in relatives:
        for seg in rel.segments:
            w_start = round(seg.start_cm / window_cm)
            w_end = round(seg.end_cm / window_cm)
            for w_idx in range(w_start, w_end):
                predicted_windows.add((rel.target_sample_id, seg.chrom_id, w_idx))

    tp = len(planted_windows & predicted_windows)
    fp = len(predicted_windows - planted_windows)
    fn = len(planted_windows - predicted_windows)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-12, precision + recall)
    assert f1 >= 0.95


def test_qdrant_offline_graceful_fallback_logs_stderr_warning() -> None:
    dead_port = _unused_localhost_port()
    stderr_buf = StringIO()
    logger = StructuredLogger("genoformer.test.qdrant", stream=stderr_buf)

    adapter = QdrantClientAdapter(
        base_url=f"http://127.0.0.1:{dead_port}",
        collection_name="test_ibd",
        dimension=8,
        timeout_s=0.5,
        logger=logger,
    )

    v_shared = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_other = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    db_records = [
        WindowRecord("target_a", 0, 22, 0, 0.0, 1.5, 1000, 2000, v_shared),
        WindowRecord("target_a", 0, 22, 1, 1.5, 3.0, 2001, 3000, v_shared),
        WindowRecord("target_b", 0, 22, 0, 0.0, 1.5, 1000, 2000, v_other),
    ]
    upserted = adapter.upsert(db_records)
    assert upserted == 3
    assert adapter.using_fallback is True
    assert adapter.count() == 3

    queries = [
        WindowRecord("query_1", 0, 22, 0, 0.0, 1.5, 1000, 2000, v_shared),
        WindowRecord("query_1", 0, 22, 1, 1.5, 3.0, 2001, 3000, v_shared),
    ]
    matches = adapter.search(queries, top_k=2, min_similarity=0.80)
    assert len(matches) == 2
    assert all(m.target_sample_id == "target_a" for m in matches)
    assert adapter.delete_sample("target_b") == 1
    assert adapter.count() == 2

    log_lines = [json.loads(line) for line in stderr_buf.getvalue().strip().splitlines()]
    assert len(log_lines) >= 1
    assert log_lines[0]["level"] == "WARNING"
    assert "InMemoryCosineIndex" in log_lines[0]["message"]
    assert log_lines[0]["fields"]["collection"] == "test_ibd"


def test_qdrant_http_roundtrip_and_url_validation() -> None:
    with pytest.raises(ValueError, match="Unsupported Qdrant URL"):
        QdrantClientAdapter(base_url="file:///tmp/qdrant", dimension=4)

    collections: dict[str, dict[int, dict[str, object]]] = {}

    class _MockQdrantHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, body: dict[str, object]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/collections/ibd_live":
                if "ibd_live" in collections:
                    self._send_json(200, {"result": {"status": "green"}})
                else:
                    self._send_json(404, {"status": {"error": "not found"}})
                return
            self._send_json(404, {"status": {"error": "unknown"}})

        def do_PUT(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/collections/ibd_live":
                collections.setdefault("ibd_live", {})
                self._send_json(200, {"result": True})
                return
            if self.path.startswith("/collections/ibd_live/points"):
                store = collections["ibd_live"]
                for pt in body["points"]:
                    store[int(pt["id"])] = pt
                self._send_json(200, {"result": {"status": "completed"}})
                return
            self._send_json(404, {"status": {"error": "unknown"}})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            store = collections.get("ibd_live", {})
            if self.path == "/collections/ibd_live/points/search/batch":
                results: list[list[dict[str, object]]] = []
                for req in body["searches"]:
                    qvec = np.asarray(req["vector"], dtype=np.float32)
                    scored_hits: list[tuple[float, dict[str, object]]] = []
                    for pt in store.values():
                        pvec = np.asarray(pt["vector"], dtype=np.float32)
                        score = float(np.dot(qvec, pvec))
                        scored_hits.append(
                            (score, {"id": pt["id"], "score": score, "payload": pt["payload"]})
                        )
                    scored_hits.sort(key=lambda item: item[0], reverse=True)
                    results.append([entry for _, entry in scored_hits[: int(req["limit"])]])
                self._send_json(200, {"result": results})
                return
            if self.path == "/collections/ibd_live/points/count":
                self._send_json(200, {"result": {"count": len(store)}})
                return
            if self.path.startswith("/collections/ibd_live/points/delete"):
                sample_val = body["filter"]["must"][0]["match"]["value"]
                to_del = []
                for pid, pt in store.items():
                    payload = pt.get("payload")
                    if isinstance(payload, dict) and payload.get("sample_id") == sample_val:
                        to_del.append(pid)
                for pid in to_del:
                    del store[pid]
                self._send_json(200, {"result": {"status": "completed"}})
                return
            self._send_json(404, {"status": {"error": "unknown"}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockQdrantHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        log_buf = StringIO()
        adapter = QdrantClientAdapter(
            base_url=f"http://127.0.0.1:{port}",
            collection_name="ibd_live",
            dimension=4,
            api_key="ephemeral-test-secret",
            logger=StructuredLogger("genoformer.test.qdrant_live", stream=log_buf),
        )
        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        adapter.upsert(
            [
                WindowRecord("s_match", 0, 1, 0, 0.0, 1.5, 100, 200, v1),
                WindowRecord("s_other", 0, 1, 0, 0.0, 1.5, 100, 200, v2),
            ]
        )
        assert adapter.using_fallback is False
        assert adapter.count() == 2

        matches = adapter.search(
            [WindowRecord("q_user", 0, 1, 0, 0.0, 1.5, 100, 200, v1)],
            top_k=1,
            min_similarity=0.5,
        )
        assert len(matches) == 1
        assert matches[0].target_sample_id == "s_match"
        assert matches[0].similarity == pytest.approx(1.0)

        adapter.delete_sample("s_other")
        assert adapter.count() == 1
        assert "ephemeral-test-secret" not in log_buf.getvalue()
    finally:
        server.shutdown()
        server.server_close()

    # After server shuts down mid-session, search falls back seamlessly to local index.
    fallback_matches = adapter.search(
        [WindowRecord("q_user", 0, 1, 0, 0.0, 1.5, 100, 200, v1)],
        top_k=1,
        min_similarity=0.5,
    )
    assert adapter.using_fallback is True
    assert len(fallback_matches) == 1
    assert fallback_matches[0].target_sample_id == "s_match"


def test_default_model_config_budget_and_cross_window_index() -> None:
    # Default GenoformerModelConfig (d_model=256, ibd_dim=128) fits <= 1 MB at 2.0 cM float16.
    cfg = GenoformerModelConfig()
    encoder = IBDWindowBiEncoder.from_config(cfg, window_cm=2.0, storage_dtype="float16")
    assert encoder.estimate_genome_bytes(n_haplotypes=2) <= DEFAULT_MAX_GENOME_BYTES

    # Smoke integration with FactorizedSNPEmbedding -> IBDWindowBiEncoder.
    small_cfg = GenoformerModelConfig(d_model=64, n_heads=4, ibd_dim=32, dropout=0.0)
    snp_emb = FactorizedSNPEmbedding(small_cfg)
    small_ibd = IBDWindowBiEncoder.from_config(small_cfg, window_cm=1.5)
    chrom_ids = torch.ones((2, 16), dtype=torch.long)
    bp = torch.linspace(1_000_000, 3_000_000, steps=16, dtype=torch.long).unsqueeze(0).expand(2, 16)
    norm_bp = normalize_bp_tensor(chrom_ids, bp)
    cm = torch.linspace(0.1, 2.9, steps=16, dtype=torch.float32).unsqueeze(0).expand(2, 16)
    states = torch.zeros((2, 16), dtype=torch.long)
    ref = torch.zeros((2, 16), dtype=torch.long)
    alt = torch.ones((2, 16), dtype=torch.long)
    token_states = snp_emb(states, chrom_ids, norm_bp, cm, ref, alt)
    ibd_out = small_ibd(token_states, chrom_ids, cm, positions_bp=bp)
    assert ibd_out.embeddings.shape == (2, 2, 32)
    assert ibd_out.within_byte_budget is True

    idx = InMemoryCosineIndex(dimension=4, match_same_window=False)
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    idx.upsert(
        [
            WindowRecord("a", 0, 1, 0, 0.0, 1.5, 100, 200, v1),
            WindowRecord("b", 0, 2, 5, 7.5, 9.0, 500, 600, v1),
            WindowRecord("c", 0, 2, 5, 7.5, 9.0, 500, 600, v2),
        ]
    )
    hits = idx.search(
        [WindowRecord("q", 0, 1, 0, 0.0, 1.5, 100, 200, v1)],
        top_k=5,
        min_similarity=0.9,
        exclude_sample_ids={"a"},
    )
    assert [h.target_sample_id for h in hits] == ["b"]
