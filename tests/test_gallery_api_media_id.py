"""Regression: gallery path parameters must be validated as UUIDs.

``published_media.id`` and ``published_media.user_id`` are ``uuid`` columns.
Before these guards, a malformed path segment (for example external scanners
requesting ``GET /api/gallery/publish`` or ``GET /api/gallery/users/file``)
reached PostgREST as a uuid filter and raised 22P02 ("invalid input syntax for
type uuid"), which the handler turned into a 500 plus an error traceback. Every
gallery endpoint that takes a ``{media_id}`` or ``{user_id}`` path parameter
must reject non-UUID ids with a clean 404 before any Supabase call, while valid
UUIDs keep working.
"""

import logging
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient


backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

from app import app as backend_app  # noqa: E402
from auth import User, get_current_user  # noqa: E402
from gallery_api import validate_media_id, validate_user_id  # noqa: E402


VALID_MEDIA_ID = "a1111111-2222-4333-8444-555555555555"
VALID_USER_ID = "b1111111-2222-4333-8444-555555555555"
INVALID_IDS = ["publish", "not-a-uuid", "12345"]

# (method, path template) for every endpoint that takes a {media_id} path param.
MEDIA_ID_ENDPOINTS = [
    ("GET", "/api/gallery/{media_id}"),
    ("GET", "/api/gallery/{media_id}/workflow"),
    ("GET", "/api/gallery/{media_id}/file"),
    ("POST", "/api/gallery/{media_id}/like"),
    ("DELETE", "/api/gallery/{media_id}"),
]


class _Result:
    def __init__(self, data, count=None):
        self.data = data
        self.count = count


class _Query:
    """Minimal Supabase query chain that records table/filter usage."""

    def __init__(self, fake, table):
        self.fake = fake
        self.table = table
        self.operation = "select"
        self.filters = []
        self.payload = None

    def select(self, *_args, **_kwargs):
        return self

    def eq(self, column, value):
        self.filters.append((column, value))
        return self

    def delete(self):
        self.operation = "delete"
        return self

    def insert(self, payload):
        self.operation = "insert"
        self.payload = payload
        return self

    def update(self, payload):
        self.operation = "update"
        self.payload = payload
        return self

    def order(self, *_args, **_kwargs):
        return self

    def range(self, *_args, **_kwargs):
        return self

    def execute(self):
        self.fake.queries.append((self.table, self.operation, list(self.filters)))
        if self.table == "published_media":
            if self.operation in ("select", "delete"):
                rows = list(self.fake.published)
                return _Result(rows, count=len(rows))
            return _Result([])
        return _Result([])


class _Rpc:
    def __init__(self, fake, name, params):
        self.fake = fake
        self.name = name
        self.params = params

    def execute(self):
        self.fake.rpcs.append((self.name, self.params))
        return _Result([])


class _FakeSupabase:
    def __init__(self, published=None):
        self.published = published or []
        self.queries = []
        self.rpcs = []

    def table(self, name):
        return _Query(self, name)

    def rpc(self, name, params=None):
        return _Rpc(self, name, params)


def _published_row(media_id=VALID_MEDIA_ID):
    return {
        "id": media_id,
        "user_id": VALID_USER_ID,
        "storage_path": "video/clip.mp4",
        "title": "Test clip",
        "description": None,
        "tags": [],
        "is_nsfw": False,
        "media_type": "video",
        "thumbnail_url": None,
        "metadata": {},
        "view_count": 0,
        "like_count": 0,
        "created_at": "2027-01-01T00:00:00+00:00",
        "updated_at": "2027-01-01T00:00:00+00:00",
    }


def _error_records(caplog):
    return [
        r
        for r in caplog.records
        if r.name == "gallery_api" and r.levelno >= logging.ERROR
    ]


@pytest.fixture
def client():
    return TestClient(backend_app)


@pytest.fixture
def authenticated_user():
    backend_app.dependency_overrides[get_current_user] = lambda: User(
        id=VALID_USER_ID, email="test@example.invalid"
    )
    try:
        yield
    finally:
        backend_app.dependency_overrides.pop(get_current_user, None)


def test_validate_media_id_accepts_and_canonicalizes_uuid():
    assert VALID_MEDIA_ID.upper() != VALID_MEDIA_ID
    assert validate_media_id(VALID_MEDIA_ID.upper()) == VALID_MEDIA_ID


def test_validate_media_id_rejects_non_uuid():
    with pytest.raises(HTTPException) as exc:
        validate_media_id("publish")
    assert exc.value.status_code == 404
    assert exc.value.detail == "Media not found"


def test_validate_user_id_accepts_and_canonicalizes_uuid():
    assert VALID_USER_ID.upper() != VALID_USER_ID
    assert validate_user_id(VALID_USER_ID.upper()) == VALID_USER_ID


def test_validate_user_id_rejects_non_uuid():
    with pytest.raises(HTTPException) as exc:
        validate_user_id("file")
    assert exc.value.status_code == 404
    assert exc.value.detail == "User not found"


@pytest.mark.parametrize("invalid_id", INVALID_IDS)
@pytest.mark.parametrize("method,path_template", MEDIA_ID_ENDPOINTS)
def test_invalid_media_id_returns_404_without_supabase(
    client, authenticated_user, caplog, method, path_template, invalid_id
):
    caplog.set_level(logging.ERROR, logger="gallery_api")
    path = path_template.format(media_id=invalid_id)

    with patch("gallery_api.get_supabase_client") as get_supabase_client:
        response = client.request(method, path)

    assert response.status_code == 404, (method, path, response.text)
    assert response.json() == {"detail": "Media not found"}
    get_supabase_client.assert_not_called()
    assert not _error_records(caplog), [r.getMessage() for r in _error_records(caplog)]
    assert not any(r.exc_info for r in caplog.records)


@pytest.mark.parametrize("invalid_id", INVALID_IDS)
def test_invalid_user_id_returns_404_without_supabase(client, caplog, invalid_id):
    caplog.set_level(logging.ERROR, logger="gallery_api")
    path = f"/api/gallery/users/{invalid_id}"

    with patch("gallery_api.get_supabase_client") as get_supabase_client:
        response = client.get(path)

    assert response.status_code == 404, (path, response.text)
    assert response.json() == {"detail": "User not found"}
    get_supabase_client.assert_not_called()
    assert not _error_records(caplog), [r.getMessage() for r in _error_records(caplog)]
    assert not any(r.exc_info for r in caplog.records)


def test_gallery_users_file_is_clean_404_not_500(client, caplog):
    """`/users/{user_id}` is declared before `/{media_id}/file`.

    ``GET /api/gallery/users/file`` therefore routes to the user endpoint; its
    UUID guard must keep that ambiguous path a clean 404 before PostgREST.
    """
    caplog.set_level(logging.ERROR, logger="gallery_api")

    with patch("gallery_api.get_supabase_client") as get_supabase_client:
        response = client.get("/api/gallery/users/file")

    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "User not found"}
    get_supabase_client.assert_not_called()
    assert not _error_records(caplog), [r.getMessage() for r in _error_records(caplog)]
    assert not any(r.exc_info for r in caplog.records)


def test_get_gallery_publish_is_clean_404_not_500(client, caplog):
    """The operator traceback scenario: GET /api/gallery/publish."""
    caplog.set_level(logging.ERROR, logger="gallery_api")

    with patch("gallery_api.get_supabase_client") as get_supabase_client:
        response = client.get("/api/gallery/publish")

    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "Media not found"}
    get_supabase_client.assert_not_called()
    assert not any(r.exc_info for r in caplog.records)
    assert not _error_records(caplog)


def test_valid_uuid_media_id_fetches_media(client):
    fake = _FakeSupabase(published=[_published_row()])
    with patch("gallery_api.get_supabase_client", return_value=fake):
        response = client.get(f"/api/gallery/{VALID_MEDIA_ID}")

    assert response.status_code == 200, response.text
    assert response.json()["id"] == VALID_MEDIA_ID
    published_queries = [q for q in fake.queries if q[0] == "published_media"]
    assert published_queries, "valid media id did not query published_media"
    assert ("id", VALID_MEDIA_ID) in published_queries[0][2]
    assert fake.rpcs == [("increment_view_count", {"p_media_id": VALID_MEDIA_ID})]


def test_valid_uuid_is_canonicalized_before_query(client):
    fake = _FakeSupabase(published=[_published_row()])
    with patch("gallery_api.get_supabase_client", return_value=fake):
        response = client.get(f"/api/gallery/{VALID_MEDIA_ID.upper()}")

    assert response.status_code == 200, response.text
    published_queries = [q for q in fake.queries if q[0] == "published_media"]
    assert published_queries
    query_id = dict(published_queries[0][2])["id"]
    assert query_id == str(UUID(VALID_MEDIA_ID))
    assert query_id == VALID_MEDIA_ID


def test_valid_uuid_user_id_lists_user_media(client):
    fake = _FakeSupabase(published=[_published_row()])
    with patch("gallery_api.get_supabase_client", return_value=fake):
        response = client.get(f"/api/gallery/users/{VALID_USER_ID}")

    assert response.status_code == 200, response.text
    assert response.json()["total"] == 1
    assert response.json()["items"][0]["user_id"] == VALID_USER_ID
    published_queries = [q for q in fake.queries if q[0] == "published_media"]
    assert published_queries, "valid user id did not query published_media"
    assert ("user_id", VALID_USER_ID) in published_queries[0][2]


def test_valid_uuid_user_id_is_canonicalized_before_query(client):
    fake = _FakeSupabase(published=[_published_row()])
    with patch("gallery_api.get_supabase_client", return_value=fake):
        response = client.get(f"/api/gallery/users/{VALID_USER_ID.upper()}")

    assert response.status_code == 200, response.text
    published_queries = [q for q in fake.queries if q[0] == "published_media"]
    assert published_queries
    query_user_id = dict(published_queries[0][2])["user_id"]
    assert query_user_id == str(UUID(VALID_USER_ID))
    assert query_user_id == VALID_USER_ID


def test_valid_uuid_like_and_unpublish_still_work(client, authenticated_user):
    fake = _FakeSupabase(published=[_published_row()])
    with patch("gallery_api.get_supabase_client", return_value=fake):
        like_response = client.post(f"/api/gallery/{VALID_MEDIA_ID}/like")
        delete_response = client.delete(f"/api/gallery/{VALID_MEDIA_ID}")

    assert like_response.status_code == 200, like_response.text
    assert like_response.json()["liked"] is True
    assert delete_response.status_code == 200, delete_response.text
    assert delete_response.json()["success"] is True
    assert fake.queries, "valid UUID handlers made no Supabase queries"
