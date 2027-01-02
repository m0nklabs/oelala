"""Regression tests for the two October media-delete fixes (issue #511).

* ``DELETE /user/media/{type}/{filename}`` must remove the matching Supabase
  ``user_media`` row after deleting the storage object; a row-delete failure
  must not turn a successful storage delete into an error.
* ``DELETE /delete-comfyui-media`` must try the pathed object key first (the
  shape ``/api/media/unified`` sends), only report objects that actually
  existed, and still fall back to the flat basename and the local ComfyUI
  output dir.
"""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import app as app_module  # noqa: E402
from app import _delete_bucket_candidates  # noqa: E402
from auth import get_current_user  # noqa: E402


USER_ID = "11111111-2222-3333-4444-555555555555"


class FakeStorage:
    """In-memory object store for the delete endpoints."""

    def __init__(self, objects, fail_delete=()):
        self.objects = set(objects)
        self.fail_delete = set(fail_delete)
        self.exists_calls = []
        self.delete_calls = []

    def exists(self, bucket, key):
        self.exists_calls.append((bucket, key))
        return (bucket, key) in self.objects

    def delete(self, bucket, key):
        self.delete_calls.append((bucket, key))
        if (bucket, key) in self.fail_delete:
            return False
        if (bucket, key) not in self.objects:
            return False
        self.objects.remove((bucket, key))
        return True


@pytest.fixture
def client():
    app_module.app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        id=USER_ID
    )
    try:
        yield TestClient(app_module.app)
    finally:
        app_module.app.dependency_overrides.clear()


@pytest.fixture
def comfyui_output(tmp_path, monkeypatch):
    out = tmp_path / "output"
    out.mkdir()
    monkeypatch.setattr(app_module.paths, "comfyui_output_dir", lambda: out)
    return out


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("cloud-minimaxh3/file.mp4", ["cloud-minimaxh3/file.mp4", "file.mp4"]),
        ("nested/dir/file.mp4", ["nested/dir/file.mp4", "file.mp4"]),
        ("file.mp4", ["file.mp4"]),
        ("../evil.mp4", ["evil.mp4"]),
        ("folder\\file.mp4", ["file.mp4"]),
    ],
)
def test_delete_bucket_candidates(filename, expected):
    """The pathed key is tried first; invalid paths fall back to the basename."""
    assert _delete_bucket_candidates(filename) == expected


def test_pathed_key_deleted_from_storage(client, monkeypatch, comfyui_output):
    storage = FakeStorage({("generated", "cloud-minimaxh3/file.mp4")})
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["cloud-minimaxh3/file.mp4"]},
    )

    assert response.status_code == 200
    assert response.json() == {
        "deleted": ["cloud-minimaxh3/file.mp4"],
        "errors": [],
        "count": 1,
    }
    assert ("generated", "cloud-minimaxh3/file.mp4") not in storage.objects
    # The pathed candidate was probed before the flat basename.
    assert storage.exists_calls == [
        ("comfyui-local", "cloud-minimaxh3/file.mp4"),
        ("generated", "cloud-minimaxh3/file.mp4"),
    ]


def test_missing_pathed_key_is_reported_not_deleted(
    client, monkeypatch, comfyui_output
):
    storage = FakeStorage(set())
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["cloud-minimaxh3/missing.mp4"]},
    )

    assert response.status_code == 200
    assert response.json() == {
        "deleted": [],
        "errors": [
            {"filename": "cloud-minimaxh3/missing.mp4", "error": "File not found"}
        ],
        "count": 0,
    }
    assert storage.delete_calls == []
    # Both the pathed key and the flat basename were probed in both buckets.
    assert storage.exists_calls == [
        ("comfyui-local", "cloud-minimaxh3/missing.mp4"),
        ("generated", "cloud-minimaxh3/missing.mp4"),
        ("comfyui-local", "missing.mp4"),
        ("generated", "missing.mp4"),
    ]


def test_flat_basename_fallback_when_pathed_key_absent(
    client, monkeypatch, comfyui_output
):
    storage = FakeStorage({("generated", "file.mp4")})
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["cloud-minimaxh3/file.mp4"]},
    )

    assert response.json() == {
        "deleted": ["file.mp4"],
        "errors": [],
        "count": 1,
    }
    assert ("generated", "file.mp4") not in storage.objects


def test_pathed_delete_failure_does_not_fall_back_to_flat_key(
    client, monkeypatch, comfyui_output
):
    pathed = ("generated", "cloud-minimaxh3/file.mp4")
    flat = ("generated", "file.mp4")
    storage = FakeStorage({pathed, flat}, fail_delete={pathed})
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["cloud-minimaxh3/file.mp4"]},
    )

    assert response.json() == {
        "deleted": [],
        "errors": [{"filename": "cloud-minimaxh3/file.mp4", "error": "delete failed"}],
        "count": 0,
    }
    assert pathed in storage.objects
    assert flat in storage.objects
    assert flat not in storage.delete_calls


def test_pathed_delete_exception_does_not_fall_back_to_local_flat(
    client, monkeypatch, comfyui_output
):
    pathed = ("generated", "cloud-minimaxh3/local.mp4")
    storage = FakeStorage({pathed})
    original_delete = storage.delete

    def _raise_delete(bucket, key):
        if (bucket, key) == pathed:
            storage.delete_calls.append((bucket, key))
            raise RuntimeError("access denied")
        return original_delete(bucket, key)

    storage.delete = _raise_delete
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)
    local_file = comfyui_output / "local.mp4"
    local_file.write_bytes(b"x")

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["cloud-minimaxh3/local.mp4"]},
    )

    assert response.json() == {
        "deleted": [],
        "errors": [{"filename": "cloud-minimaxh3/local.mp4", "error": "delete failed"}],
        "count": 0,
    }
    assert pathed in storage.objects
    assert local_file.exists()


def test_flat_basename_delete_still_works(client, monkeypatch, comfyui_output):
    storage = FakeStorage({("comfyui-local", "flat.mp4")})
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["flat.mp4"]},
    )

    assert response.json() == {
        "deleted": ["flat.mp4"],
        "errors": [],
        "count": 1,
    }
    assert ("comfyui-local", "flat.mp4") not in storage.objects


def test_local_comfyui_fallback_for_flat_name(client, monkeypatch, comfyui_output):
    storage = FakeStorage(set())
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)
    local_file = comfyui_output / "local.mp4"
    local_file.write_bytes(b"x")

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["local.mp4"]},
    )

    assert response.json() == {
        "deleted": ["local.mp4"],
        "errors": [],
        "count": 1,
    }
    assert not local_file.exists()


def test_local_comfyui_fallback_for_pathed_name_uses_basename(
    client, monkeypatch, comfyui_output
):
    storage = FakeStorage(set())
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)
    local_file = comfyui_output / "local.mp4"
    local_file.write_bytes(b"x")

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["cloud-minimaxh3/local.mp4"]},
    )

    assert response.json() == {
        "deleted": ["local.mp4"],
        "errors": [],
        "count": 1,
    }
    assert not local_file.exists()


def test_local_comfyui_delete_failure_reports_requested_key(
    client, monkeypatch, comfyui_output
):
    storage = FakeStorage(set())
    monkeypatch.setattr(app_module, "get_storage_client", lambda: storage)
    local_file = comfyui_output / "local.mp4"
    local_file.write_bytes(b"x")

    def _fail_unlink(self):
        raise OSError("permission denied")

    monkeypatch.setattr(Path, "unlink", _fail_unlink)

    response = client.request(
        "DELETE",
        "/delete-comfyui-media",
        json={"filenames": ["cloud-minimaxh3/local.mp4"]},
    )

    assert response.json() == {
        "deleted": [],
        "errors": [{"filename": "cloud-minimaxh3/local.mp4", "error": "delete failed"}],
        "count": 0,
    }


def test_delete_user_media_removes_row_after_storage(client, monkeypatch):
    calls = []

    class RowService:
        async def delete_media_record_by_path(self, user_id, storage_path):
            calls.append(("row", user_id, storage_path))
            return True

    class Storage:
        def delete_user_media(self, user_id, media_type, filename):
            calls.append(("storage", user_id, media_type, filename))
            return True

    monkeypatch.setattr(app_module, "get_storage_client", lambda: Storage())
    monkeypatch.setattr(app_module, "get_media_service", lambda: RowService())

    response = client.delete("/user/media/videos/clip.mp4")

    assert response.status_code == 200
    assert response.json() == {"success": True, "deleted": "clip.mp4"}
    assert calls == [
        ("storage", USER_ID, "videos", "clip.mp4"),
        ("row", USER_ID, f"users/{USER_ID}/videos/clip.mp4"),
    ]


def test_delete_user_media_row_error_does_not_fail_request(client, monkeypatch, caplog):
    class RowService:
        async def delete_media_record_by_path(self, user_id, storage_path):
            raise RuntimeError("supabase down")

    class Storage:
        def delete_user_media(self, user_id, media_type, filename):
            return True

    monkeypatch.setattr(app_module, "get_storage_client", lambda: Storage())
    monkeypatch.setattr(app_module, "get_media_service", lambda: RowService())

    with caplog.at_level(logging.WARNING):
        response = client.delete("/user/media/images/clip.png")

    assert response.status_code == 200
    assert response.json() == {"success": True, "deleted": "clip.png"}
    assert any(
        "Could not delete user_media row" in record.getMessage()
        and record.levelno == logging.WARNING
        for record in caplog.records
    )


def test_delete_user_media_storage_delete_failure_skips_row_delete(client, monkeypatch):
    row_service = MagicMock()
    row_service.delete_media_record_by_path = AsyncMock(return_value=True)

    class Storage:
        def delete_user_media(self, user_id, media_type, filename):
            return False

    monkeypatch.setattr(app_module, "get_storage_client", lambda: Storage())
    monkeypatch.setattr(app_module, "get_media_service", lambda: row_service)

    response = client.delete("/user/media/videos/missing.mp4")

    assert response.status_code == 404
    row_service.delete_media_record_by_path.assert_not_called()


def test_delete_user_media_retry_after_row_failure_cleans_row(
    client, monkeypatch, caplog
):
    """A missing object is still a successful storage delete (idempotent), so a
    retry after a failed row delete reaches the row cleanup again."""
    row_calls = []

    class RowService:
        async def delete_media_record_by_path(self, user_id, storage_path):
            row_calls.append((user_id, storage_path))
            if len(row_calls) == 1:
                raise RuntimeError("supabase down")
            return True

    class IdempotentStorage:
        def delete_user_media(self, user_id, media_type, filename):
            # MinIO remove_object succeeds even when the object is already gone.
            return True

    monkeypatch.setattr(app_module, "get_storage_client", lambda: IdempotentStorage())
    monkeypatch.setattr(app_module, "get_media_service", lambda: RowService())

    with caplog.at_level(logging.WARNING):
        first = client.delete("/user/media/videos/clip.mp4")
    assert first.status_code == 200

    second = client.delete("/user/media/videos/clip.mp4")

    assert second.status_code == 200
    assert second.json() == {"success": True, "deleted": "clip.mp4"}
    assert row_calls == [
        (USER_ID, f"users/{USER_ID}/videos/clip.mp4"),
        (USER_ID, f"users/{USER_ID}/videos/clip.mp4"),
    ]
