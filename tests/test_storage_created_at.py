"""The gallery sorts on `modified_at`, so that field must mean "when it was made".

S3 stamps Last-Modified at upload time and no API can move it. Every migration, mirror or copy
therefore collapses a library onto one timestamp and the gallery order becomes arbitrary —
measured on 2026-12-06 after moving 1415 objects into the new storage: 122 user files all
reported the same second, and the videos generated last sank below older images.

Object metadata is the only field a writer controls, so the listing prefers it. A ListObjects
response does not carry it on this server, which is why the cost is one HEAD per object.
"""

from datetime import datetime, timezone

from storage_client import StorageClient


STAMP = datetime(2026, 12, 6, 19, 23, 24, tzinfo=timezone.utc)


def test_metadata_created_wins_over_upload_time():
    created = StorageClient._created_from(
        {"X-Amz-Meta-Created": "2026-04-24T14:12:58+00:00"}, STAMP
    )
    assert created == "2026-04-24T14:12:58+00:00"


def test_lowercase_metadata_key_also_works():
    """S3 servers normalise the header differently; both spellings are accepted."""
    created = StorageClient._created_from(
        {"x-amz-meta-created": "2026-04-24T14:12:58+00:00"}, STAMP
    )
    assert created == "2026-04-24T14:12:58+00:00"


def test_without_metadata_the_upload_time_is_used():
    """Older objects keep their old behaviour rather than getting an invented timestamp."""
    assert StorageClient._created_from({}, STAMP) == STAMP.isoformat()


def test_no_metadata_and_no_timestamp_is_empty_not_a_crash():
    assert StorageClient._created_from(None, None) == ""


class _Obj:
    def __init__(self, last_modified):
        self.object_name = "users/x/images/a.png"
        self.last_modified = last_modified


class _FakeMinio:
    def __init__(self, metadata=None, boom=False):
        self._metadata = metadata
        self._boom = boom

    def stat_object(self, bucket, key):
        if self._boom:
            raise __import__("minio.error", fromlist=["S3Error"]).S3Error(
                "boom", "boom", "res", "rid", "hid", None
            )
        return type("Stat", (), {"metadata": self._metadata})()


def _client(minio):
    """A StorageClient without __init__: constructing it for real would build a real S3 client."""
    client = object.__new__(StorageClient)
    client._minio = minio
    return client


def test_the_wrapper_reads_the_metadata_a_listing_cannot_see():
    client = _client(_FakeMinio({"X-Amz-Meta-Created": "2026-04-24T14:12:58+00:00"}))
    created, _content_type = client._object_meta("b", _Obj(STAMP))
    assert created == "2026-04-24T14:12:58+00:00"


def test_a_failing_head_falls_back_to_the_upload_time():
    """A HEAD that fails must not break the listing — it is a sort key, not a dependency."""
    client = _client(_FakeMinio(boom=True))
    created, content_type = client._object_meta("b", _Obj(STAMP))
    assert created == STAMP.isoformat()
    assert content_type == ""
