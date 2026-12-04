"""IBD haplotype window bi-encoder and vector search integration."""

from genoformer.ibd.encoder import (
    DEFAULT_MAX_GENOME_BYTES,
    IBDWindowBiEncoder,
    IBDWindowOutput,
    StorageDType,
    ibd_contrastive_loss,
)
from genoformer.ibd.index import (
    DEFAULT_GENOME_CM,
    IBDSegment,
    InMemoryCosineIndex,
    KinshipDegree,
    QdrantClientAdapter,
    RelativeMatch,
    VectorIndex,
    WindowMatch,
    WindowRecord,
    aggregate_ibd_segments,
    estimate_kinship_degree,
)

__all__ = [
    "DEFAULT_GENOME_CM",
    "DEFAULT_MAX_GENOME_BYTES",
    "IBDSegment",
    "IBDWindowBiEncoder",
    "IBDWindowOutput",
    "InMemoryCosineIndex",
    "KinshipDegree",
    "QdrantClientAdapter",
    "RelativeMatch",
    "StorageDType",
    "VectorIndex",
    "WindowMatch",
    "WindowRecord",
    "aggregate_ibd_segments",
    "estimate_kinship_degree",
    "ibd_contrastive_loss",
]
