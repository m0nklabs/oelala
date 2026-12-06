"""The gallery sorts on `modified_at`, so that field must mean "when it was made".

S3 stamps Last-Modified at upload time. Every migration, mirror or copy therefore collapses a
library onto one timestamp and the gallery order becomes arbitrary — measured on 2026-12-06 after
moving 1415 objects into SeaweedFS: 122 user files all reported the same second. The real creation
time has to travel as object metadata, and the listing prefers it.
"""

from datetime import datetime, timezone

from storage_client import StorageClient


class _Obj:
    """The subset of minio's Object this code touches."""

    def __init__(self, last_modified, metadata=None):
        self.last_modified = last_modified
        self.metadata = metadata


STAMP = datetime(2026, 12, 6, 19, 23, 24, tzinfo=timezone.utc)


def test_metadata_created_wins_over_upload_time():
    obj = _Obj(STAMP, {"X-Amz-Meta-Created": "2026-04-24T14:12:58+00:00"})
    assert StorageClient._created_at(obj) == "2026-04-24T14:12:58+00:00"


def test_lowercase_metadata_key_also_works():
    """Different S3 servers normalise the header differently; both spellings are accepted."""
    obj = _Obj(STAMP, {"x-amz-meta-created": "2026-04-24T14:12:58+00:00"})
    assert StorageClient._created_at(obj) == "2026-04-24T14:12:58+00:00"


def test_without_metadata_the_upload_time_is_used():
    """Older objects keep their old behaviour rather than getting an invented timestamp."""
    obj = _Obj(STAMP, {})
    assert StorageClient._created_at(obj) == STAMP.isoformat()


def test_missing_metadata_attribute_is_not_fatal():
    obj = _Obj(STAMP, None)
    assert StorageClient._created_at(obj) == STAMP.isoformat()
