"""Vector search indices and IBD segment aggregation for haplotype window matching."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray

from genoformer.logger import StructuredLogger

KinshipDegree = Literal[
    "identical",
    "sibling",
    "second_degree",
    "first_cousin",
    "second_cousin",
    "third_cousin",
    "distant",
    "unrelated",
]

DEFAULT_GENOME_CM = 3500.0
_QDRANT_BATCH_SIZE = 256


def _validate_identifier(value: str, field_name: str) -> str:
    """Validate non-empty identifier strings free of null bytes or control characters."""
    if not value.strip() or "\x00" in value:
        raise ValueError(f"{field_name} must be non-empty and free of null bytes")
    return value


def _l2_normalize_1d(vector: NDArray[np.float32] | NDArray[np.float16]) -> NDArray[np.float32]:
    """Convert a 1D vector to contiguous float32 and L2-normalize it."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Window embedding vector contains NaN or Inf values")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm window embedding vector")
    return np.ascontiguousarray(arr / norm, dtype=np.float32)


def _deterministic_point_id(
    sample_id: str,
    haplotype_id: int,
    chrom_id: int,
    window_index: int,
) -> int:
    """Derive a deterministic unsigned 63-bit integer ID for Qdrant point upserts."""
    raw = f"{sample_id}\x00{haplotype_id}\x00{chrom_id}\x00{window_index}".encode()
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


@dataclass(frozen=True, slots=True)
class WindowRecord:
    """One L2-normalized cM-window embedding with genomic coordinates."""

    sample_id: str
    haplotype_id: int
    chrom_id: int
    window_index: int
    start_cm: float
    end_cm: float
    start_bp: int
    end_bp: int
    vector: NDArray[np.float32]

    def __post_init__(self) -> None:
        _validate_identifier(self.sample_id, "sample_id")
        if self.haplotype_id < 0:
            raise ValueError("haplotype_id must be >= 0")
        if self.chrom_id < 1:
            raise ValueError("chrom_id must be >= 1")
        if self.window_index < 0:
            raise ValueError("window_index must be >= 0")
        if self.start_cm < 0.0 or self.end_cm <= self.start_cm:
            raise ValueError(
                f"Invalid window cM span [{self.start_cm}, {self.end_cm}]; expected 0 <= start < end"
            )
        if self.start_bp < 0 or self.end_bp < self.start_bp:
            raise ValueError(
                f"Invalid window bp span [{self.start_bp}, {self.end_bp}]; expected 0 <= start <= end"
            )
        normalized = _l2_normalize_1d(self.vector)
        object.__setattr__(self, "vector", normalized)


@dataclass(frozen=True, slots=True)
class WindowMatch:
    """Candidate window match returned by vector similarity retrieval."""

    query_sample_id: str
    query_haplotype_id: int
    target_sample_id: str
    target_haplotype_id: int
    chrom_id: int
    window_index: int
    start_cm: float
    end_cm: float
    start_bp: int
    end_bp: int
    similarity: float


@dataclass(frozen=True, slots=True)
class IBDSegment:
    """Contiguous shared IBD tract stitched from adjacent matching cM windows."""

    sample_a: str
    sample_b: str
    chrom_id: int
    start_cm: float
    end_cm: float
    length_cm: float
    start_bp: int
    end_bp: int
    window_count: int
    mean_similarity: float
    max_similarity: float


@dataclass(frozen=True, slots=True)
class RelativeMatch:
    """Pairwise relatedness summary aggregated across stitched IBD tracts."""

    query_sample_id: str
    target_sample_id: str
    total_shared_cm: float
    max_segment_cm: float
    segment_count: int
    mean_similarity: float
    kinship_degree: KinshipDegree
    segments: tuple[IBDSegment, ...]


@runtime_checkable
class VectorIndex(Protocol):
    """Protocol implemented by local and remote IBD haplotype window indices."""

    def upsert(self, records: Sequence[WindowRecord]) -> int:
        """Insert or update window records and return the number indexed."""
        ...

    def search(
        self,
        query_records: Sequence[WindowRecord],
        *,
        top_k: int = 10,
        min_similarity: float = 0.0,
        exclude_sample_ids: set[str] | None = None,
        exclude_self: bool = True,
    ) -> list[WindowMatch]:
        """Retrieve top-K candidate window matches for each query window."""
        ...

    def delete_sample(self, sample_id: str) -> int:
        """Delete all indexed window vectors belonging to a sample ID."""
        ...

    def count(self) -> int:
        """Return total number of indexed window vectors."""
        ...


@dataclass(slots=True)
class _IndexBucket:
    """Contiguous matrix cache for one `(chrom_id, window_index)` bucket."""

    entries: dict[tuple[str, int], WindowRecord]
    matrix: NDArray[np.float32] | None = None
    ordered_records: list[WindowRecord] | None = None

    def invalidate(self) -> None:
        self.matrix = None
        self.ordered_records = None

    def ensure_matrix(self) -> tuple[NDArray[np.float32], list[WindowRecord]]:
        if self.matrix is None or self.ordered_records is None:
            records = list(self.entries.values())
            self.ordered_records = records
            if records:
                self.matrix = np.ascontiguousarray(
                    np.stack([rec.vector for rec in records], axis=0),
                    dtype=np.float32,
                )
            else:
                self.matrix = np.empty((0, 0), dtype=np.float32)
        return self.matrix, self.ordered_records


class InMemoryCosineIndex:
    """Exact cosine similarity index over L2-normalized cM-window embeddings."""

    def __init__(
        self,
        *,
        dimension: int | None = None,
        match_same_window: bool = True,
        logger: StructuredLogger | None = None,
    ) -> None:
        if dimension is not None and dimension < 1:
            raise ValueError("dimension must be >= 1")
        self.dimension = dimension
        self.match_same_window = match_same_window
        self._logger = logger or StructuredLogger("genoformer.ibd.index")
        self._buckets: dict[tuple[int, int], _IndexBucket] = {}

    def _bucket_key(self, chrom_id: int, window_index: int) -> tuple[int, int]:
        return (chrom_id, window_index) if self.match_same_window else (0, 0)

    def upsert(self, records: Sequence[WindowRecord]) -> int:
        """Insert or update window embeddings in the in-memory index."""
        if not records:
            return 0

        for rec in records:
            vec_dim = int(rec.vector.shape[0])
            if self.dimension is None:
                self.dimension = vec_dim
            elif vec_dim != self.dimension:
                raise ValueError(
                    f"Vector dimension mismatch: expected {self.dimension}, got {vec_dim}"
                )

            key = self._bucket_key(rec.chrom_id, rec.window_index)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _IndexBucket(entries={})
                self._buckets[key] = bucket
            entry_key = (rec.sample_id, rec.haplotype_id)
            if not self.match_same_window:
                # Encode genomic locus into bucket slot key when pooling all windows globally.
                entry_key = (
                    f"{rec.sample_id}\x00{rec.chrom_id}\x00{rec.window_index}",
                    rec.haplotype_id,
                )
            bucket.entries[entry_key] = rec
            bucket.invalidate()

        return len(records)

    def search(
        self,
        query_records: Sequence[WindowRecord],
        *,
        top_k: int = 10,
        min_similarity: float = 0.0,
        exclude_sample_ids: set[str] | None = None,
        exclude_self: bool = True,
    ) -> list[WindowMatch]:
        """Retrieve top-K cosine matches for each query window."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not query_records or not self._buckets:
            return []

        excluded = set() if exclude_sample_ids is None else set(exclude_sample_ids)
        grouped_queries: dict[tuple[int, int], list[WindowRecord]] = defaultdict(list)
        for query in query_records:
            if self.dimension is not None and int(query.vector.shape[0]) != self.dimension:
                raise ValueError(
                    f"Query vector dimension mismatch: expected {self.dimension}, "
                    f"got {query.vector.shape[0]}"
                )
            grouped_queries[self._bucket_key(query.chrom_id, query.window_index)].append(query)

        matches: list[WindowMatch] = []
        for bkey, queries in grouped_queries.items():
            bucket = self._buckets.get(bkey)
            if bucket is None or not bucket.entries:
                continue

            target_matrix, target_records = bucket.ensure_matrix()
            if target_matrix.shape[0] == 0:
                continue

            query_matrix = np.stack([q.vector for q in queries], axis=0)
            sim_matrix = query_matrix @ target_matrix.T

            for q_idx, query in enumerate(queries):
                sims = sim_matrix[q_idx]
                candidate_indices = np.flatnonzero(sims >= min_similarity)
                if candidate_indices.size == 0:
                    continue

                filtered: list[tuple[float, WindowRecord]] = []
                for idx in candidate_indices.tolist():
                    target = target_records[idx]
                    if exclude_self and target.sample_id == query.sample_id:
                        continue
                    if target.sample_id in excluded:
                        continue
                    filtered.append((float(sims[idx]), target))

                if not filtered:
                    continue

                filtered.sort(key=lambda item: item[0], reverse=True)
                for sim_score, target in filtered[:top_k]:
                    matches.append(
                        WindowMatch(
                            query_sample_id=query.sample_id,
                            query_haplotype_id=query.haplotype_id,
                            target_sample_id=target.sample_id,
                            target_haplotype_id=target.haplotype_id,
                            chrom_id=target.chrom_id,
                            window_index=target.window_index,
                            start_cm=target.start_cm,
                            end_cm=target.end_cm,
                            start_bp=target.start_bp,
                            end_bp=target.end_bp,
                            similarity=sim_score,
                        )
                    )

        return matches

    def delete_sample(self, sample_id: str) -> int:
        """Remove all window records for a given sample ID."""
        _validate_identifier(sample_id, "sample_id")
        removed = 0
        empty_keys: list[tuple[int, int]] = []
        for bkey, bucket in self._buckets.items():
            to_delete = [ekey for ekey, rec in bucket.entries.items() if rec.sample_id == sample_id]
            for ekey in to_delete:
                del bucket.entries[ekey]
                removed += 1
            if to_delete:
                bucket.invalidate()
            if not bucket.entries:
                empty_keys.append(bkey)

        for bkey in empty_keys:
            del self._buckets[bkey]
        return removed

    def count(self) -> int:
        """Return total number of stored window embeddings."""
        return sum(len(bucket.entries) for bucket in self._buckets.values())


class QdrantClientAdapter:
    """Pure-HTTP Qdrant HNSW vector index adapter with offline in-memory fallback."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:6333",
        collection_name: str = "ibd_haplotype_index",
        dimension: int = 64,
        timeout_s: float = 2.0,
        api_key: str | None = None,
        hnsw_m: int = 16,
        hnsw_ef_construct: int = 128,
        match_same_window: bool = True,
        mirror_to_fallback: bool = True,
        fallback_index: InMemoryCosineIndex | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        if not base_url.strip() or "\x00" in base_url:
            raise ValueError("base_url must be non-empty and free of null bytes")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Unsupported Qdrant URL {base_url!r}; expected http(s)://host[:port]")
        _validate_identifier(collection_name, "collection_name")
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0")
        if hnsw_m < 4 or hnsw_ef_construct < 8:
            raise ValueError("hnsw_m must be >= 4 and hnsw_ef_construct >= 8")

        self.base_url = base_url.rstrip("/")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self.collection_name = collection_name
        self.dimension = dimension
        self.timeout_s = timeout_s
        self._api_key = api_key
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construct = hnsw_ef_construct
        self.match_same_window = match_same_window
        self.mirror_to_fallback = mirror_to_fallback
        self._logger = logger or StructuredLogger("genoformer.ibd.qdrant")
        self._fallback = fallback_index or InMemoryCosineIndex(
            dimension=dimension,
            match_same_window=match_same_window,
            logger=self._logger,
        )
        self._collection_ready = False
        self._using_fallback = False

    @property
    def using_fallback(self) -> bool:
        """Return True when the adapter has fallen back to InMemoryCosineIndex."""
        return self._using_fallback

    @property
    def fallback_index(self) -> InMemoryCosineIndex:
        """Expose the backing local InMemoryCosineIndex."""
        return self._fallback

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Issue one HTTP JSON request to Qdrant and parse the JSON response."""
        full_path = f"{self._base_path}{path}"
        headers: dict[str, str] = {"Accept": "application/json"}
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self._api_key:
            headers["api-key"] = self._api_key

        conn: http.client.HTTPConnection
        if self._scheme == "https":
            conn = http.client.HTTPSConnection(self._host, self._port, timeout=self.timeout_s)
        else:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout_s)

        try:
            conn.request(method, full_path, body=body, headers=headers)
            response = conn.getresponse()
            raw_body = response.read().decode("utf-8", errors="replace")
        finally:
            conn.close()

        if response.status == 404:
            raise FileNotFoundError(f"Qdrant resource not found: {full_path}")
        if response.status >= 400:
            raise RuntimeError(f"Qdrant HTTP {response.status} on {method} {full_path}: {raw_body}")

        decoded = json.loads(raw_body) if raw_body.strip() else {}
        if not isinstance(decoded, dict):
            raise RuntimeError("Unexpected non-object JSON response from Qdrant")
        return decoded

    def _activate_fallback(self, operation: str, exc: Exception) -> None:
        """Record transition to local InMemoryCosineIndex on stderr."""
        self._using_fallback = True
        self._logger.warning(
            "Qdrant unavailable; falling back to InMemoryCosineIndex",
            operation=operation,
            qdrant_url=self.base_url,
            collection=self.collection_name,
            error=str(exc),
        )

    def ensure_collection(self) -> bool:
        """Create the Qdrant HNSW cosine collection if missing. Returns False if offline."""
        if self._collection_ready:
            return True
        collection_path = f"/collections/{self.collection_name}"
        try:
            try:
                self._request_json("GET", collection_path)
            except FileNotFoundError:
                self._request_json(
                    "PUT",
                    collection_path,
                    {
                        "vectors": {
                            "size": self.dimension,
                            "distance": "Cosine",
                        },
                        "hnsw_config": {
                            "m": self.hnsw_m,
                            "ef_construct": self.hnsw_ef_construct,
                        },
                    },
                )
            self._collection_ready = True
            self._using_fallback = False
            return True
        except (OSError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            self._activate_fallback("ensure_collection", exc)
            return False

    def upsert(self, records: Sequence[WindowRecord]) -> int:
        """Upsert window records to Qdrant, falling back locally if offline."""
        if not records:
            return 0
        for rec in records:
            if int(rec.vector.shape[0]) != self.dimension:
                raise ValueError(
                    f"Vector dimension mismatch: expected {self.dimension}, "
                    f"got {rec.vector.shape[0]}"
                )

        if self.mirror_to_fallback:
            self._fallback.upsert(records)

        if not self.ensure_collection():
            if not self.mirror_to_fallback:
                self._fallback.upsert(records)
            return len(records)

        try:
            for offset in range(0, len(records), _QDRANT_BATCH_SIZE):
                chunk = records[offset : offset + _QDRANT_BATCH_SIZE]
                points = [
                    {
                        "id": _deterministic_point_id(
                            rec.sample_id,
                            rec.haplotype_id,
                            rec.chrom_id,
                            rec.window_index,
                        ),
                        "vector": rec.vector.tolist(),
                        "payload": {
                            "sample_id": rec.sample_id,
                            "haplotype_id": rec.haplotype_id,
                            "chrom_id": rec.chrom_id,
                            "window_index": rec.window_index,
                            "start_cm": rec.start_cm,
                            "end_cm": rec.end_cm,
                            "start_bp": rec.start_bp,
                            "end_bp": rec.end_bp,
                        },
                    }
                    for rec in chunk
                ]
                self._request_json(
                    "PUT",
                    f"/collections/{self.collection_name}/points?wait=true",
                    {"points": points},
                )
            self._using_fallback = False
            return len(records)
        except (OSError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            self._activate_fallback("upsert", exc)
            if not self.mirror_to_fallback:
                self._fallback.upsert(records)
            return len(records)

    def _build_search_filter(
        self,
        query: WindowRecord,
        excluded: set[str],
        *,
        exclude_self: bool,
    ) -> dict[str, object] | None:
        must: list[dict[str, object]] = []
        if self.match_same_window:
            must.append({"key": "chrom_id", "match": {"value": query.chrom_id}})
            must.append({"key": "window_index", "match": {"value": query.window_index}})

        must_not: list[dict[str, object]] = []
        skip_ids = set(excluded)
        if exclude_self:
            skip_ids.add(query.sample_id)
        for sample_id in sorted(skip_ids):
            must_not.append({"key": "sample_id", "match": {"value": sample_id}})

        filter_obj: dict[str, object] = {}
        if must:
            filter_obj["must"] = must
        if must_not:
            filter_obj["must_not"] = must_not
        return filter_obj or None

    def search(
        self,
        query_records: Sequence[WindowRecord],
        *,
        top_k: int = 10,
        min_similarity: float = 0.0,
        exclude_sample_ids: set[str] | None = None,
        exclude_self: bool = True,
    ) -> list[WindowMatch]:
        """Search Qdrant HNSW index in batches, falling back to InMemoryCosineIndex if offline."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not query_records:
            return []

        for query in query_records:
            if int(query.vector.shape[0]) != self.dimension:
                raise ValueError(
                    f"Query vector dimension mismatch: expected {self.dimension}, "
                    f"got {query.vector.shape[0]}"
                )

        if self._using_fallback or not self.ensure_collection():
            return self._fallback.search(
                query_records,
                top_k=top_k,
                min_similarity=min_similarity,
                exclude_sample_ids=exclude_sample_ids,
                exclude_self=exclude_self,
            )

        excluded = set() if exclude_sample_ids is None else set(exclude_sample_ids)
        try:
            matches: list[WindowMatch] = []
            for offset in range(0, len(query_records), _QDRANT_BATCH_SIZE):
                chunk = query_records[offset : offset + _QDRANT_BATCH_SIZE]
                searches: list[dict[str, object]] = []
                for query in chunk:
                    entry: dict[str, object] = {
                        "vector": query.vector.tolist(),
                        "limit": top_k,
                        "with_payload": True,
                    }
                    if min_similarity > 0.0:
                        entry["score_threshold"] = min_similarity
                    filt = self._build_search_filter(query, excluded, exclude_self=exclude_self)
                    if filt is not None:
                        entry["filter"] = filt
                    searches.append(entry)

                response = self._request_json(
                    "POST",
                    f"/collections/{self.collection_name}/points/search/batch",
                    {"searches": searches},
                )
                result_batches = response.get("result")
                if not isinstance(result_batches, list):
                    raise RuntimeError("Malformed Qdrant batch search result")

                for query, hits in zip(chunk, result_batches, strict=True):
                    if not isinstance(hits, list):
                        continue
                    for hit in hits:
                        if not isinstance(hit, dict):
                            continue
                        score = float(hit.get("score", 0.0))
                        if score < min_similarity:
                            continue
                        payload = hit.get("payload")
                        if not isinstance(payload, dict):
                            continue
                        target_sample = str(payload["sample_id"])
                        if exclude_self and target_sample == query.sample_id:
                            continue
                        if target_sample in excluded:
                            continue
                        matches.append(
                            WindowMatch(
                                query_sample_id=query.sample_id,
                                query_haplotype_id=query.haplotype_id,
                                target_sample_id=target_sample,
                                target_haplotype_id=int(payload["haplotype_id"]),
                                chrom_id=int(payload["chrom_id"]),
                                window_index=int(payload["window_index"]),
                                start_cm=float(payload["start_cm"]),
                                end_cm=float(payload["end_cm"]),
                                start_bp=int(payload["start_bp"]),
                                end_bp=int(payload["end_bp"]),
                                similarity=score,
                            )
                        )
            return matches
        except (OSError, TimeoutError, RuntimeError, json.JSONDecodeError, KeyError) as exc:
            self._activate_fallback("search", exc)
            return self._fallback.search(
                query_records,
                top_k=top_k,
                min_similarity=min_similarity,
                exclude_sample_ids=exclude_sample_ids,
                exclude_self=exclude_self,
            )

    def delete_sample(self, sample_id: str) -> int:
        """Delete a sample's vectors from Qdrant (and fallback if active/mirrored)."""
        _validate_identifier(sample_id, "sample_id")
        fallback_removed = self._fallback.delete_sample(sample_id)
        if not self.ensure_collection():
            return fallback_removed
        try:
            self._request_json(
                "POST",
                f"/collections/{self.collection_name}/points/delete?wait=true",
                {
                    "filter": {
                        "must": [
                            {"key": "sample_id", "match": {"value": sample_id}},
                        ]
                    }
                },
            )
            return max(fallback_removed, 1)
        except (OSError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            self._activate_fallback("delete_sample", exc)
            return fallback_removed

    def count(self) -> int:
        """Return number of vectors indexed in Qdrant or the local fallback."""
        if self._using_fallback or not self.ensure_collection():
            return self._fallback.count()
        try:
            response = self._request_json(
                "POST",
                f"/collections/{self.collection_name}/points/count",
                {"exact": True},
            )
            result = response.get("result")
            if isinstance(result, dict) and "count" in result:
                return int(result["count"])
            return 0
        except (OSError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            self._activate_fallback("count", exc)
            return self._fallback.count()


def estimate_kinship_degree(
    total_shared_cm: float,
    *,
    genome_cm: float = DEFAULT_GENOME_CM,
    max_segment_cm: float | None = None,
) -> KinshipDegree:
    """Classify pairwise kinship degree from total shared IBD centiMorgans.

    Thresholds follow empirical Shared cM Project autosomal bounds (scaled if
    evaluating a partial genetic map with `genome_cm != 3500.0`).
    """
    if genome_cm <= 0.0:
        raise ValueError("genome_cm must be > 0")
    if total_shared_cm < 0.0:
        raise ValueError("total_shared_cm must be >= 0")

    scaled_cm = total_shared_cm * (DEFAULT_GENOME_CM / genome_cm)
    if scaled_cm < 7.0:
        return "unrelated"
    if scaled_cm < 20.0:
        if max_segment_cm is not None and max_segment_cm * (DEFAULT_GENOME_CM / genome_cm) >= 15.0:
            return "third_cousin"
        return "distant"
    if scaled_cm < 130.0:
        return "third_cousin"
    if scaled_cm < 450.0:
        return "second_cousin"
    if scaled_cm < 1350.0:
        return "first_cousin"
    if scaled_cm < 1900.0:
        return "second_degree"
    if scaled_cm < 3350.0:
        return "sibling"
    return "identical"


def aggregate_ibd_segments(
    matches: Sequence[WindowMatch],
    *,
    min_similarity: float = 0.75,
    max_gap_cm: float = 0.5,
    min_segment_cm: float = 4.0,
    min_windows: int = 2,
    genome_cm: float = DEFAULT_GENOME_CM,
) -> list[RelativeMatch]:
    """Merge adjacent matching cM windows into contiguous IBD tracts and kinship degrees."""
    if min_windows < 1:
        raise ValueError("min_windows must be >= 1")
    if min_segment_cm < 0.0:
        raise ValueError("min_segment_cm must be >= 0")
    if max_gap_cm < 0.0:
        raise ValueError("max_gap_cm must be >= 0")

    # Deduplicate per (query_sample, target_sample, chrom_id, window_index), keeping best match.
    best_per_window: dict[tuple[str, str, int, int], WindowMatch] = {}
    for match in matches:
        if match.similarity < min_similarity or not math.isfinite(match.similarity):
            continue
        key = (
            match.query_sample_id,
            match.target_sample_id,
            match.chrom_id,
            match.window_index,
        )
        prev = best_per_window.get(key)
        if prev is None or match.similarity > prev.similarity:
            best_per_window[key] = match

    by_pair_chrom: dict[tuple[str, str, int], list[WindowMatch]] = defaultdict(list)
    for match in best_per_window.values():
        by_pair_chrom[(match.query_sample_id, match.target_sample_id, match.chrom_id)].append(match)

    pair_segments: dict[tuple[str, str], list[IBDSegment]] = defaultdict(list)
    for (query_id, target_id, chrom_id), chrom_matches in by_pair_chrom.items():
        chrom_matches.sort(key=lambda m: (m.start_cm, m.window_index))

        run: list[WindowMatch] = [chrom_matches[0]]
        for nxt in chrom_matches[1:]:
            prev = run[-1]
            gap = nxt.start_cm - prev.end_cm
            if gap <= max_gap_cm + 1e-6:
                run.append(nxt)
            else:
                _emit_run_if_valid(
                    run,
                    query_id=query_id,
                    target_id=target_id,
                    chrom_id=chrom_id,
                    min_segment_cm=min_segment_cm,
                    min_windows=min_windows,
                    out=pair_segments[(query_id, target_id)],
                )
                run = [nxt]

        _emit_run_if_valid(
            run,
            query_id=query_id,
            target_id=target_id,
            chrom_id=chrom_id,
            min_segment_cm=min_segment_cm,
            min_windows=min_windows,
            out=pair_segments[(query_id, target_id)],
        )

    relatives: list[RelativeMatch] = []
    for (query_id, target_id), segs in pair_segments.items():
        if not segs:
            continue
        segs.sort(key=lambda s: (s.chrom_id, s.start_cm))
        total_cm = round(sum(seg.length_cm for seg in segs), 6)
        max_cm = max(seg.length_cm for seg in segs)
        total_wins = sum(seg.window_count for seg in segs)
        mean_sim = sum(seg.mean_similarity * seg.window_count for seg in segs) / max(1, total_wins)
        degree = estimate_kinship_degree(
            total_cm,
            genome_cm=genome_cm,
            max_segment_cm=max_cm,
        )
        relatives.append(
            RelativeMatch(
                query_sample_id=query_id,
                target_sample_id=target_id,
                total_shared_cm=total_cm,
                max_segment_cm=max_cm,
                segment_count=len(segs),
                mean_similarity=mean_sim,
                kinship_degree=degree,
                segments=tuple(segs),
            )
        )

    relatives.sort(key=lambda r: (r.total_shared_cm, r.mean_similarity), reverse=True)
    return relatives


def _emit_run_if_valid(
    run: Sequence[WindowMatch],
    *,
    query_id: str,
    target_id: str,
    chrom_id: int,
    min_segment_cm: float,
    min_windows: int,
    out: list[IBDSegment],
) -> None:
    """Append a stitched IBDSegment if it satisfies window count and cM length bounds."""
    if len(run) < min_windows:
        return
    start_cm = run[0].start_cm
    end_cm = max(m.end_cm for m in run)
    length_cm = round(end_cm - start_cm, 6)
    if length_cm < min_segment_cm:
        return
    start_bp = min(m.start_bp for m in run)
    end_bp = max(m.end_bp for m in run)
    sims = [m.similarity for m in run]
    out.append(
        IBDSegment(
            sample_a=query_id,
            sample_b=target_id,
            chrom_id=chrom_id,
            start_cm=start_cm,
            end_cm=end_cm,
            length_cm=length_cm,
            start_bp=start_bp,
            end_bp=end_bp,
            window_count=len(run),
            mean_similarity=sum(sims) / len(sims),
            max_similarity=max(sims),
        )
    )
