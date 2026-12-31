"""Regression: ``GET /api/media/unified`` must include the user's uploads library.

Files uploaded to the mixed ``uploads/`` prefix (for example the R2V/H3 picker uploads
and ImageToVideoTool's sidecar) were missing from the typed listings because the
endpoint only asked storage for ``images``/``videos``/``audio``. The API now merges
``uploads/`` into those views and classifies each object by stored media type, content
type or file extension, while keeping the stable ``/user/media/uploads/<filename>``
URL the R2V picker fetches.
"""

import re
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient


backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import app as app_module  # noqa: E402
from app import app as backend_app  # noqa: E402
from auth import User, get_current_user  # noqa: E402
from storage_client import StorageClient  # noqa: E402


USER_ID = "11111111-2222-3333-4444-555555555555"
OTHER_USER_ID = "99999999-8888-7777-6666-555555555555"


def _obj(media_type, filename, *, size=1, content_type="", modified_at=None):
    return {
        "key": f"{media_type}/{filename}",
        "filename": filename,
        "media_type": media_type,
        "size": size,
        "modified_at": modified_at or "2026-12-30T12:00:00+00:00",
        "content_type": content_type,
    }


class FakeStorage:
    """Mimics the list_user_media output shape without MinIO, scoped per user."""

    def __init__(self, objects_by_user, *, all_user_keys=None):
        self.objects_by_user = objects_by_user
        self.all_user_keys = all_user_keys or []
        self.calls = []

    def list_user_media(self, user_id, media_type=None):
        self.calls.append((user_id, media_type))
        objects_by_type = self.objects_by_user.get(user_id, {})
        if media_type is None:
            return [
                dict(obj) for objects in objects_by_type.values() for obj in objects
            ]
        return [dict(obj) for obj in objects_by_type.get(media_type, [])]

    def list(self, bucket, prefix=""):
        assert bucket == "users"
        return [dict(obj) for obj in self.all_user_keys]


def _objects():
    return {
        "images": [_obj("images", "generated.png")],
        "videos": [_obj("videos", "generated.mp4")],
        "audio": [_obj("audio", "generated.mp3")],
        "uploads": [
            _obj("uploads", "upload-image.png"),
            _obj("uploads", "upload-video.mp4"),
            _obj("uploads", "upload-audio.mp3"),
            # Picker-accepted extensions that the backend classifier also knows.
            _obj("uploads", "upload-legacy.flv"),
            _obj("uploads", "upload-legacy.svg"),
            # No usable extension: the content type decides.
            _obj("uploads", "upload-raw.bin", content_type="video/mp4"),
            # Not media: must not masquerade as an image.
            _obj("uploads", "notes.txt"),
        ],
    }


def _other_objects():
    return {
        "images": [_obj("images", "other-generated.png")],
        "videos": [_obj("videos", "other-generated.mp4")],
        "uploads": [
            _obj("uploads", "other-upload.png"),
            _obj("uploads", "other-upload.mp4"),
        ],
    }


def _fake_storage(*, all_user_keys=None):
    return FakeStorage(
        {USER_ID: _objects(), OTHER_USER_ID: _other_objects()},
        all_user_keys=all_user_keys,
    )


@pytest.fixture
def client_with_user():
    backend_app.dependency_overrides[get_current_user] = lambda: User(
        id=USER_ID, email="test@example.invalid"
    )
    try:
        yield TestClient(backend_app)
    finally:
        backend_app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture
def storage(monkeypatch):
    fake = _fake_storage()

    async def _not_admin(_user):
        return False

    monkeypatch.setattr(app_module, "get_storage_client", lambda: fake)
    monkeypatch.setattr(app_module, "check_admin", _not_admin)
    return fake


@pytest.mark.parametrize(
    ("media_type", "expected_names", "expected_urls"),
    [
        (
            "image",
            {"generated.png", "upload-image.png", "upload-legacy.svg"},
            {
                "/user/media/images/generated.png",
                "/user/media/uploads/upload-image.png",
                "/user/media/uploads/upload-legacy.svg",
            },
        ),
        (
            "video",
            {
                "generated.mp4",
                "upload-video.mp4",
                "upload-legacy.flv",
                "upload-raw.bin",
            },
            {
                "/user/media/videos/generated.mp4",
                "/user/media/uploads/upload-video.mp4",
                "/user/media/uploads/upload-legacy.flv",
                "/user/media/uploads/upload-raw.bin",
            },
        ),
        (
            "audio",
            {"generated.mp3", "upload-audio.mp3"},
            {
                "/user/media/audio/generated.mp3",
                "/user/media/uploads/upload-audio.mp3",
            },
        ),
    ],
)
def test_typed_listing_includes_classified_uploads(
    client_with_user, storage, media_type, expected_names, expected_urls
):
    response = client_with_user.get(
        "/api/media/unified", params={"type": media_type, "source": "user"}
    )

    assert response.status_code == 200
    media = response.json()["media"]
    assert {item["filename"] for item in media} == expected_names
    assert {item["url"] for item in media} == expected_urls
    for item in media:
        assert item["type"] == media_type
        assert item["source"] == "user"
        assert item["visibility"] == "private"

    # The uploads prefix is merged into the typed view: one call per typed prefix
    # plus one for uploads.
    storage_type = {"image": "images", "video": "videos", "audio": "audio"}[media_type]
    assert (USER_ID, storage_type) in storage.calls
    assert (USER_ID, "uploads") in storage.calls


@pytest.mark.parametrize(
    ("type_param", "expected_kind"),
    [("images", "image"), ("videos", "video"), ("audio", "audio")],
)
def test_plural_storage_prefix_type_merges_only_uploads_of_that_kind(
    client_with_user, storage, type_param, expected_kind
):
    """A storage-prefix alias (type=images/...) must not leak other upload kinds.

    type_map.get(type, type) forwards plural names to the storage prefix; the uploads
    merge filters by the classified kind so an audio upload never appears in type=images.
    """
    response = client_with_user.get(
        "/api/media/unified", params={"type": type_param, "source": "user"}
    )

    assert response.status_code == 200
    media = response.json()["media"]
    assert media
    assert {item["type"] for item in media} == {expected_kind}


def test_type_all_classifies_uploads_without_duplicating_them(
    client_with_user, storage
):
    response = client_with_user.get(
        "/api/media/unified", params={"type": "all", "source": "user"}
    )

    assert response.status_code == 200
    media = response.json()["media"]
    by_name = {item["filename"]: item for item in media}

    assert len(media) == len(by_name) == 9  # 3 generated + 6 media uploads
    assert by_name["upload-image.png"]["type"] == "image"
    assert by_name["upload-video.mp4"]["type"] == "video"
    assert by_name["upload-audio.mp3"]["type"] == "audio"
    assert by_name["upload-legacy.flv"]["type"] == "video"
    assert by_name["upload-legacy.svg"]["type"] == "image"
    assert by_name["upload-raw.bin"]["type"] == "video"
    assert "notes.txt" not in by_name
    assert by_name["upload-image.png"]["url"] == "/user/media/uploads/upload-image.png"
    assert by_name["upload-image.png"]["source"] == "user"
    assert by_name["upload-image.png"]["visibility"] == "private"
    assert by_name["upload-image.png"]["size"] == 1
    assert by_name["upload-image.png"]["mtime"] > 0

    # No type filter: the single whole-bucket listing already contains uploads.
    assert storage.calls == [(USER_ID, None)]


def test_admin_user_filter_includes_uploads_for_the_filtered_user(
    client_with_user, storage, monkeypatch
):
    async def _is_admin(_user):
        return True

    monkeypatch.setattr(app_module, "check_admin", _is_admin)

    response = client_with_user.get(
        "/api/media/unified",
        params={
            "type": "image",
            "source": "user",
            "filter_user_id": OTHER_USER_ID,
        },
    )

    assert response.status_code == 200
    media = response.json()["media"]
    assert {item["filename"] for item in media} == {
        "other-generated.png",
        "other-upload.png",
    }
    for item in media:
        assert item["owner_id"] == OTHER_USER_ID
    assert (OTHER_USER_ID, "images") in storage.calls
    assert (OTHER_USER_ID, "uploads") in storage.calls
    assert all(user_id == OTHER_USER_ID for user_id, _type in storage.calls)


def test_admin_all_users_includes_uploads_with_admin_urls(
    client_with_user, monkeypatch
):
    fake = _fake_storage(
        all_user_keys=[
            {"key": f"{USER_ID}/images/generated.png"},
            {"key": f"{OTHER_USER_ID}/images/other-generated.png"},
        ],
    )

    async def _is_admin(_user):
        return True

    monkeypatch.setattr(app_module, "get_storage_client", lambda: fake)
    monkeypatch.setattr(app_module, "check_admin", _is_admin)

    response = client_with_user.get(
        "/api/media/unified",
        params={"type": "video", "source": "user", "include_all_users": True},
    )

    assert response.status_code == 200
    media = response.json()["media"]
    by_name = {item["filename"]: item for item in media}
    assert set(by_name) == {
        "generated.mp4",
        "upload-video.mp4",
        "upload-legacy.flv",
        "upload-raw.bin",
        "other-generated.mp4",
        "other-upload.mp4",
    }
    assert by_name["upload-video.mp4"]["owner_id"] == USER_ID
    assert (
        by_name["upload-video.mp4"]["url"]
        == f"/admin/user-media/{USER_ID}/uploads/upload-video.mp4"
    )
    assert by_name["generated.mp4"]["url"] == (
        f"/admin/user-media/{USER_ID}/videos/generated.mp4"
    )
    assert by_name["other-upload.mp4"]["owner_id"] == OTHER_USER_ID
    assert by_name["other-upload.mp4"]["url"] == (
        f"/admin/user-media/{OTHER_USER_ID}/uploads/other-upload.mp4"
    )


class _StubMinioObject:
    def __init__(self, key, size, content_type, last_modified):
        self.object_name = key
        self.size = size
        self.content_type = content_type
        self.last_modified = last_modified
        self.etag = "etag"
        self.is_dir = False
        self.metadata = {}


class _StubMinio:
    def __init__(self, objects):
        self._objects = objects

    def list_objects(self, bucket, prefix="", recursive=True):
        return [obj for obj in self._objects if obj.object_name.startswith(prefix)]

    def stat_object(self, bucket, key):
        for obj in self._objects:
            if obj.object_name == key:
                return obj
        raise AssertionError(f"unexpected stat_object for {key}")


def test_real_storage_client_list_user_media_row_shape():
    """Pin the real list/list_user_media shape the uploads merge relies on.

    The fake above mirrors this shape; this test keeps the mirror honest. A listing row has
    ``media_type == "uploads"``, its filename loses the user-id prefix, the per-object HEAD
    fills ``content_type`` (the only signal an extension-less upload has), and a
    ``media_type=None`` listing includes uploads from the single whole-bucket walk.
    """
    from datetime import datetime, timezone

    created = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    objects = [
        _StubMinioObject(f"{USER_ID}/uploads/photo.png", 1, "image/png", created),
        _StubMinioObject(f"{USER_ID}/uploads/raw-clip", 4, "video/mp4", created),
        _StubMinioObject(f"{USER_ID}/images/generated.png", 2, "image/png", created),
        _StubMinioObject(
            f"{USER_ID}/videos/clip.mp4", 3, "application/octet-stream", created
        ),
    ]
    client = object.__new__(StorageClient)
    client._minio = _StubMinio(objects)

    uploads = client.list_user_media(USER_ID, "uploads")
    assert {
        (obj["media_type"], obj["filename"], obj["content_type"]) for obj in uploads
    } == {
        ("uploads", "photo.png", "image/png"),
        ("uploads", "raw-clip", "video/mp4"),
    }

    whole_bucket = client.list_user_media(USER_ID)
    assert {
        (obj["media_type"], obj["filename"], obj["content_type"])
        for obj in whole_bucket
    } == {
        ("uploads", "photo.png", "image/png"),
        ("uploads", "raw-clip", "video/mp4"),
        ("images", "generated.png", "image/png"),
        ("videos", "clip.mp4", "application/octet-stream"),
    }
    assert all(obj["modified_at"] == created.isoformat() for obj in whole_bucket)


def test_picker_extension_allowlist_matches_backend_classifier():
    """The picker's UPLOAD_KIND_BY_EXT and the backend classifier must stay in step.

    A legacy object under the mixed ``uploads/`` prefix with an empty content type is
    classified by extension, so an extension the picker accepts but the backend omits
    would be uploaded fine to a typed prefix yet vanish from the typed listings.
    """
    picker = (
        Path(__file__).resolve().parents[1]
        / "src/frontend/src/dashboard/tools/MyMediaTool.jsx"
    ).read_text(encoding="utf-8")
    block = re.search(r"const UPLOAD_KIND_BY_EXT = \{(.*?)\n\}", picker, re.S)
    assert block, "UPLOAD_KIND_BY_EXT not found in MyMediaTool.jsx"
    frontend = {"video": set(), "audio": set(), "image": set()}
    for ext, kind in re.findall(r"(\w+):\s*'(\w+)'", block.group(1)):
        frontend[kind].add(ext)

    backend = {
        kind: set(extensions)
        for kind, extensions in app_module._USER_MEDIA_KIND_EXTENSIONS.items()
    }
    assert frontend == backend
