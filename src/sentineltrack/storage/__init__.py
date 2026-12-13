"""SQLite WAL database, vector indexes, and repositories."""

from sentineltrack.storage.db import DatabaseManager
from sentineltrack.storage.repositories import (
    HOI_EVENT_TYPES,
    AssetRepository,
    AuditRepository,
    AuthorizationResult,
    ConsentRequiredError,
    EventRepository,
    IncidentRepository,
    PersonRepository,
    RecordNotFoundError,
    blob_to_vector,
    vector_to_blob,
)
from sentineltrack.storage.vector_index import (
    ErasureCoordinator,
    SessionBodyGallery,
    SessionBodyMatch,
    VectorIndex,
    VectorMatch,
)

__all__ = [
    "HOI_EVENT_TYPES",
    "AssetRepository",
    "AuditRepository",
    "AuthorizationResult",
    "ConsentRequiredError",
    "DatabaseManager",
    "ErasureCoordinator",
    "EventRepository",
    "IncidentRepository",
    "PersonRepository",
    "RecordNotFoundError",
    "SessionBodyGallery",
    "SessionBodyMatch",
    "VectorIndex",
    "VectorMatch",
    "blob_to_vector",
    "vector_to_blob",
]
