#!/usr/bin/env python3
"""
Unit tests for media_service.py MinIO integration.

Tests the MediaService with mocked dependencies (MinIO storage client + Supabase).
"""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from pathlib import Path
import sys
import httpx

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "backend"))

from media_service import (
    MediaService,
    MediaRecord,
    TIER_RETENTION_DAYS,
    _idempotent_extension,
)


class TestMediaRecord:
    """Test MediaRecord dataclass."""

    def test_bucket_from_storage_path(self):
        record = MediaRecord(
            id="1",
            user_id="user-abc",
            storage_path="users/user-abc/videos/test.mp4",
            media_type="video",
        )
        assert record.bucket == "users/user-abc"
        assert record.key == "videos/test.mp4"
        assert record.filename == "test.mp4"

    def test_storage_url(self):
        record = MediaRecord(
            id="1",
            user_id="user-abc",
            storage_path="users/user-abc/videos/test.mp4",
            media_type="video",
        )
        assert record.storage_url == "/users/user-abc/videos/test.mp4"


class TestMediaServiceInit:
    """Test MediaService initialisation."""

    @patch.dict(
        "os.environ",
        {
            "MINIO_ENDPOINT": "http://test-minio:9000",
            "SUPABASE_URL": "https://test.supabase.co",
        },
    )
    def test_reads_minio_endpoint(self):
        service = MediaService()
        assert service.storage_url == "http://test-minio:9000"

    @patch.dict(
        "os.environ",
        {
            "STORAGE_URL": "http://fallback:7990",
        },
        clear=False,
    )
    def test_falls_back_to_storage_url(self):
        """When MINIO_ENDPOINT not set, falls back to STORAGE_URL."""
        import os

        os.environ.pop("MINIO_ENDPOINT", None)
        service = MediaService()
        assert service.storage_url == "http://fallback:7990"


class TestMediaServiceSignedUrl:
    """Test presigned URL generation (replaces HMAC)."""

    def test_generate_signed_url_uses_storage_client(self):
        service = MediaService()
        mock_client = MagicMock()
        mock_client.public_url.return_value = None
        mock_client.presigned_get.return_value = "http://minio:9000/oelala-users/user-abc/videos/test.mp4?X-Amz-Signature=xyz"
        service._storage_client = mock_client

        url = service.generate_signed_url(
            "users/user-abc/videos/test.mp4", expires_in=3600
        )

        assert "X-Amz-Signature" in url
        mock_client.public_url.assert_called_once_with(
            "users/user-abc", "videos/test.mp4"
        )
        mock_client.presigned_get.assert_called_once_with(
            "users/user-abc", "videos/test.mp4", expires=3600
        )

    def test_generate_signed_url_simple_path(self):
        service = MediaService()
        mock_client = MagicMock()
        mock_client.public_url.return_value = (
            "https://storage.oelala.xyz/generated/video.mp4"
        )
        service._storage_client = mock_client

        url = service.generate_signed_url("generated/video.mp4", expires_in=7200)

        assert url == "https://storage.oelala.xyz/generated/video.mp4"
        mock_client.public_url.assert_called_once_with("generated", "video.mp4")
        mock_client.presigned_get.assert_not_called()


class TestMediaServiceQuota:
    """Test quota calculation via Supabase."""

    @pytest.mark.asyncio
    async def test_quota_from_supabase(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )

        # Mock tier fetch
        mock_http = AsyncMock()
        tier_resp = MagicMock()
        tier_resp.status_code = 200
        tier_resp.json.return_value = [{"tier": "free"}]

        # Mock media list fetch (PostgREST returns flat objects with select=metadata->size_bytes)
        media_resp = MagicMock()
        media_resp.status_code = 200
        media_resp.json.return_value = [
            {"size_bytes": 1000},
            {"size_bytes": 2000},
            {"size_bytes": 500},
        ]
        media_resp.headers = {"content-range": "0-2/3"}

        mock_http.get = AsyncMock(side_effect=[tier_resp, media_resp])
        service._http_client = mock_http

        quota = await service.get_user_quota("user-abc")

        assert quota["used_bytes"] == 3500
        assert quota["file_count"] == 3
        assert quota["tier"] == "free"
        assert quota["quota_bytes"] == 5 * 1024 * 1024 * 1024  # 5 GB for free tier


class TestMediaServiceUpload:
    """Test upload with MinIO storage client."""

    @pytest.mark.asyncio
    async def test_upload_uses_storage_client(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )

        # Mock storage client
        mock_storage = MagicMock()
        mock_storage.put.return_value = {
            "bucket": "users",
            "key": "user-abc/videos/test.mp4",
            "size": 1000,
            "hash": "abc123",
            "content_type": "video/mp4",
        }
        service._storage_client = mock_storage

        # Mock HTTP client for tier + supabase insert
        mock_http = AsyncMock()
        tier_resp = MagicMock()
        tier_resp.status_code = 200
        tier_resp.json.return_value = [{"tier": "free"}]

        insert_resp = MagicMock()
        insert_resp.status_code = 201
        insert_resp.json.return_value = [
            {"id": "record-1", "created_at": "2026-01-01T00:00:00Z"}
        ]

        mock_http.get = AsyncMock(return_value=tier_resp)
        mock_http.post = AsyncMock(return_value=insert_resp)
        service._http_client = mock_http

        record = await service.upload(
            user_id="user-abc",
            file_data=b"video bytes",
            filename="test.mp4",
            mime_type="video/mp4",
        )

        assert record.user_id == "user-abc"
        assert record.media_type == "video"
        mock_storage.put.assert_called_once()
        post = mock_http.post.call_args
        assert post.kwargs["params"] is None
        assert post.kwargs["json"]["storage_path"] == record.storage_path
        assert post.kwargs["json"]["media_type"] == "video"
        assert post.kwargs["json"]["is_published"] is False

    @pytest.mark.asyncio
    async def test_upload_idempotency_key_upserts_and_reuses_row(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_storage = MagicMock()
        mock_storage.put.return_value = {
            "bucket": "users/user-abc",
            "key": "videos/prompt-123.mp4",
            "size": 1000,
            "hash": "abc123",
            "content_type": "video/mp4",
        }
        service._storage_client = mock_storage

        mock_http = AsyncMock()
        tier_resp = MagicMock(status_code=200)
        tier_resp.json.return_value = [{"tier": "free"}]
        # PostgREST returns 200 when the upsert merged an existing row.
        merged_resp = MagicMock(status_code=200)
        merged_resp.json.return_value = [
            {"id": "record-existing", "created_at": "2026-01-01T00:00:00Z"}
        ]
        mock_http.get = AsyncMock(return_value=tier_resp)
        mock_http.post = AsyncMock(return_value=merged_resp)
        service._http_client = mock_http

        record = await service.upload(
            user_id="user-abc",
            file_data=b"video bytes",
            filename="generated-at-retry-time.mp4",
            mime_type="video/mp4",
            workflow_id="prompt-123",
            idempotency_key="prompt-123",
        )

        assert record.storage_path == "users/user-abc/videos/prompt-123.mp4"
        assert record.id == "record-existing"
        mock_storage.put.assert_called_once()
        assert mock_storage.put.call_args.args[:2] == (
            "users/user-abc",
            "videos/prompt-123.mp4",
        )
        post = mock_http.post.call_args
        assert post.kwargs["params"] == {"on_conflict": "user_id,storage_path"}
        assert "resolution=merge-duplicates" in post.kwargs["headers"]["Prefer"]
        assert "return=representation" in post.kwargs["headers"]["Prefer"]
        assert post.kwargs["json"]["storage_path"] == (
            "users/user-abc/videos/prompt-123.mp4"
        )
        assert post.kwargs["json"]["workflow_id"] == "prompt-123"
        # Merging must not reset a media row that the user already published.
        assert "is_published" not in post.kwargs["json"]

    @pytest.mark.asyncio
    async def test_upload_idempotency_key_upserts_new_row(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_storage = MagicMock()
        mock_storage.put.return_value = {
            "bucket": "users/user-abc",
            "key": "videos/prompt-456.mp4",
            "size": 1000,
            "hash": "abc123",
            "content_type": "video/mp4",
        }
        service._storage_client = mock_storage

        mock_http = AsyncMock()
        tier_resp = MagicMock(status_code=200)
        tier_resp.json.return_value = [{"tier": "free"}]
        insert_resp = MagicMock(status_code=201)
        insert_resp.json.return_value = [
            {"id": "record-new", "created_at": "2026-01-01T00:00:00Z"}
        ]
        mock_http.get = AsyncMock(return_value=tier_resp)
        mock_http.post = AsyncMock(return_value=insert_resp)
        service._http_client = mock_http

        record = await service.upload(
            user_id="user-abc",
            file_data=b"video bytes",
            filename="retry-name.mp4",
            mime_type="video/mp4",
            workflow_id="prompt-456",
            idempotency_key="prompt-456",
        )

        assert record.storage_path == "users/user-abc/videos/prompt-456.mp4"
        assert record.id == "record-new"
        post = mock_http.post.call_args
        assert post.kwargs["params"] == {"on_conflict": "user_id,storage_path"}
        assert post.kwargs["json"]["storage_path"] == (
            "users/user-abc/videos/prompt-456.mp4"
        )

    @pytest.mark.asyncio
    async def test_upload_idempotency_path_stable_across_retry_filenames(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_storage = MagicMock()
        mock_storage.put.return_value = {"hash": "abc123"}
        service._storage_client = mock_storage

        mock_http = AsyncMock()
        tier_resp = MagicMock(status_code=200)
        tier_resp.json.return_value = [{"tier": "free"}]
        insert_resp = MagicMock(status_code=201)
        insert_resp.json.return_value = [{"id": "record-1"}]
        mock_http.get = AsyncMock(return_value=tier_resp)
        mock_http.post = AsyncMock(return_value=insert_resp)
        service._http_client = mock_http

        first = await service.upload(
            user_id="user-abc",
            file_data=b"video bytes",
            filename="output.mp4",
            mime_type="video/mp4",
            idempotency_key="prompt-789",
        )
        second = await service.upload(
            user_id="user-abc",
            file_data=b"video bytes",
            filename="retried-output.webm",
            mime_type="video/mp4; codecs=avc1",
            idempotency_key="prompt-789",
        )

        assert first.storage_path == "users/user-abc/videos/prompt-789.mp4"
        assert second.storage_path == first.storage_path

    def test_generate_storage_path_sanitizes_adversarial_key(self):
        service = MediaService(supabase_url=None, supabase_key=None)
        path = service._generate_storage_path(
            "user-abc",
            "clip.mp4",
            "video",
            idempotency_key="../../other-user/x",
        )
        assert path.startswith("users/user-abc/videos/")
        assert ".." not in path
        assert "/other-user/" not in path
        assert path.endswith(".mp4")

    def test_idempotent_extension_mapping_is_fixed(self):
        assert _idempotent_extension("image/jpeg") == ".jpg"
        assert _idempotent_extension("VIDEO/MP4") == ".mp4"
        assert _idempotent_extension("video/mp4; codecs=avc1") == ".mp4"
        assert _idempotent_extension("application/octet-stream") is None
        assert _idempotent_extension(None) is None

    @pytest.mark.asyncio
    async def test_upload_idempotent_normalizes_mime_case_and_params(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_storage = MagicMock()
        mock_storage.put.return_value = {"hash": "abc123"}
        service._storage_client = mock_storage
        mock_http = AsyncMock()
        tier_resp = MagicMock(status_code=200)
        tier_resp.json.return_value = [{"tier": "free"}]
        insert_resp = MagicMock(status_code=201)
        insert_resp.json.return_value = [{"id": "record-case"}]
        mock_http.get = AsyncMock(return_value=tier_resp)
        mock_http.post = AsyncMock(return_value=insert_resp)
        service._http_client = mock_http

        record = await service.upload(
            user_id="user-abc",
            file_data=b"image bytes",
            filename="image.png",
            mime_type=" IMAGE/PNG ; charset=binary",
            idempotency_key="k",
        )

        assert record.media_type == "image"
        assert record.storage_path == "users/user-abc/images/k.png"
        assert mock_http.post.call_args.kwargs["json"]["media_type"] == "image"

    @pytest.mark.asyncio
    async def test_upload_idempotent_unknown_mime_is_retry_stable(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_storage = MagicMock()
        mock_storage.put.return_value = {"hash": "abc123"}
        service._storage_client = mock_storage
        mock_http = AsyncMock()
        tier_resp = MagicMock(status_code=200)
        tier_resp.json.return_value = [{"tier": "free"}]
        insert_resp = MagicMock(status_code=201)
        insert_resp.json.return_value = [{"id": "record-unknown"}]
        mock_http.get = AsyncMock(return_value=tier_resp)
        mock_http.post = AsyncMock(return_value=insert_resp)
        service._http_client = mock_http

        first = await service.upload(
            user_id="user-abc",
            file_data=b"unknown bytes",
            filename="a.bin",
            mime_type="application/octet-stream",
            idempotency_key="k",
        )
        second = await service.upload(
            user_id="user-abc",
            file_data=b"unknown bytes",
            filename="b.dat",
            mime_type="application/octet-stream",
            idempotency_key="k",
        )

        assert first.storage_path == "users/user-abc/videos/k.mp4"
        assert second.storage_path == first.storage_path

    @pytest.mark.asyncio
    async def test_upload_idempotent_autodetected_mime_is_retry_stable(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_storage = MagicMock()
        mock_storage.put.return_value = {"hash": "abc123"}
        service._storage_client = mock_storage
        mock_http = AsyncMock()
        tier_resp = MagicMock(status_code=200)
        tier_resp.json.return_value = [{"tier": "free"}]
        insert_resp = MagicMock(status_code=201)
        insert_resp.json.return_value = [{"id": "record-auto"}]
        mock_http.get = AsyncMock(return_value=tier_resp)
        mock_http.post = AsyncMock(return_value=insert_resp)
        service._http_client = mock_http

        first = await service.upload(
            user_id="user-abc",
            file_data=b"video bytes",
            filename="out.mp4",
            idempotency_key="auto-key",
        )
        second = await service.upload(
            user_id="user-abc",
            file_data=b"video bytes",
            filename="retry.webm",
            idempotency_key="auto-key",
        )

        assert first.storage_path == "users/user-abc/videos/auto-key.mp4"
        assert second.storage_path == first.storage_path

    def test_generate_storage_path_distinguishes_sanitised_keys(self):
        service = MediaService(supabase_url=None, supabase_key=None)
        slash = service._generate_storage_path(
            "user-abc", "clip.mp4", "video", idempotency_key="job/1"
        )
        question = service._generate_storage_path(
            "user-abc", "clip.mp4", "video", idempotency_key="job?1"
        )
        assert slash != question

        long_a = service._generate_storage_path(
            "user-abc", "clip.mp4", "video", idempotency_key="k" * 80 + "a"
        )
        long_b = service._generate_storage_path(
            "user-abc", "clip.mp4", "video", idempotency_key="k" * 80 + "b"
        )
        assert long_a != long_b

        # Keys that need no sanitising or truncation keep their exact path.
        assert (
            service._generate_storage_path(
                "user-abc", "clip.mp4", "video", idempotency_key="prompt-123"
            )
            == "users/user-abc/videos/prompt-123.mp4"
        )

    def test_user_media_schema_contract_for_idempotent_upload(self):
        sql_path = (
            Path(__file__).parent.parent
            / "src"
            / "backend"
            / "migrations"
            / "006_user_media.sql"
        )
        sql = sql_path.read_text()
        assert (
            "CONSTRAINT user_media_user_storage_unique UNIQUE (user_id, storage_path)"
            in sql
        )
        assert "is_published BOOLEAN DEFAULT false" in sql

    @pytest.mark.asyncio
    async def test_comfyui_on_job_complete_async_uses_idempotent_storage_path(
        self, tmp_path, monkeypatch
    ):
        import comfyui_client

        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_storage = MagicMock()
        mock_storage.put.return_value = {"hash": "abc123"}
        service._storage_client = mock_storage

        mock_http = AsyncMock()
        tier_resp = MagicMock(status_code=200)
        tier_resp.json.return_value = [{"tier": "free"}]
        insert_resp = MagicMock(status_code=201)
        insert_resp.json.return_value = [{"id": "record-caller"}]
        mock_http.get = AsyncMock(return_value=tier_resp)
        mock_http.post = AsyncMock(return_value=insert_resp)
        service._http_client = mock_http

        monkeypatch.setattr(comfyui_client, "get_media_service", lambda: service)
        client = comfyui_client.ComfyUIClient(host="127.0.0.1", port=8188)
        client.register_job(
            "prompt-caller",
            "user-abc",
            prompt="a test clip",
            settings={"job_type": "t2v", "model_name": "h3"},
        )
        output = tmp_path / "cloud-output.mp4"
        output.write_bytes(b"video bytes")

        storage_path = await client.on_job_complete_async(
            "prompt-caller", str(output), "video"
        )

        assert storage_path == "users/user-abc/videos/prompt-caller.mp4"
        assert storage_path.startswith("users/user-abc/")
        assert mock_http.post.call_args.kwargs["params"] == {
            "on_conflict": "user_id,storage_path"
        }
        assert mock_http.post.call_args.kwargs["json"]["workflow_id"] == (
            "prompt-caller"
        )
        assert not output.exists()


class TestMediaServiceDelete:
    """Test delete with MinIO storage client."""

    @pytest.mark.asyncio
    async def test_hard_delete_uses_storage_client(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )

        # Mock storage client
        mock_storage = MagicMock()
        mock_storage.delete.return_value = True
        service._storage_client = mock_storage

        # Mock get() to return a record
        mock_http = AsyncMock()
        get_resp = MagicMock()
        get_resp.status_code = 200
        get_resp.json.return_value = [
            {
                "id": "record-1",
                "user_id": "user-abc",
                "storage_path": "users/user-abc/videos/test.mp4",
                "media_type": "video",
            }
        ]

        delete_resp = MagicMock()
        delete_resp.status_code = 204

        mock_http.get = AsyncMock(return_value=get_resp)
        mock_http.delete = AsyncMock(return_value=delete_resp)
        service._http_client = mock_http

        result = await service.delete("record-1", hard_delete=True)

        assert result is True
        mock_storage.delete.assert_called_once_with("users/user-abc", "videos/test.mp4")


class TestTierRetention:
    """Test tier-based retention configuration."""

    def test_known_tiers(self):
        assert TIER_RETENTION_DAYS["free"] == 30
        assert TIER_RETENTION_DAYS["pro"] == 90
        assert TIER_RETENTION_DAYS["vip"] == 365

    def test_calculate_expires_at(self):
        service = MediaService()
        from datetime import datetime

        expires = service.calculate_expires_at("pro")
        now = datetime.utcnow()

        # Should be ~90 days in the future
        delta = (expires - now).days
        assert 89 <= delta <= 91


class TestDeleteMediaRecordByPath:
    """Deleting a storage object must also remove its user_media row."""

    @pytest.mark.asyncio
    async def test_deletes_matching_row_with_quoted_filters(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_http = AsyncMock()
        delete_resp = MagicMock()
        delete_resp.status_code = 204
        mock_http.delete = AsyncMock(return_value=delete_resp)
        service._http_client = mock_http

        result = await service.delete_media_record_by_path(
            "user-abc", "users/user-abc/videos/clip(1),final.mp4"
        )

        assert result is True
        mock_http.delete.assert_called_once_with(
            "https://test.supabase.co/rest/v1/user_media",
            params={
                "user_id": 'eq."user-abc"',
                "storage_path": 'eq."users/user-abc/videos/clip(1),final.mp4"',
            },
            headers=service._supabase_headers(),
        )

    @pytest.mark.asyncio
    async def test_zero_matching_rows_is_still_success(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_http = AsyncMock()
        delete_resp = MagicMock()
        delete_resp.status_code = 200
        delete_resp.json.return_value = []
        mock_http.delete = AsyncMock(return_value=delete_resp)
        service._http_client = mock_http

        assert (
            await service.delete_media_record_by_path(
                "user-abc", "users/user-abc/videos/missing.mp4"
            )
            is True
        )

    @pytest.mark.asyncio
    async def test_quotes_and_escapes_embedded_quote_and_backslash(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_http = AsyncMock()
        delete_resp = MagicMock()
        delete_resp.status_code = 204
        mock_http.delete = AsyncMock(return_value=delete_resp)
        service._http_client = mock_http

        await service.delete_media_record_by_path(
            'user-"quoted"', 'users/u/videos/a"b\\c.mp4'
        )

        _, kwargs = mock_http.delete.call_args
        assert kwargs["params"]["user_id"] == 'eq."user-\\"quoted\\""'
        assert kwargs["params"]["storage_path"] == 'eq."users/u/videos/a\\"b\\\\c.mp4"'

    @pytest.mark.asyncio
    async def test_supabase_absent_is_a_noop(self):
        with patch.dict("os.environ", {"SUPABASE_URL": "", "SUPABASE_SERVICE_KEY": ""}):
            service = MediaService()

        assert service.supabase_url == ""
        assert (
            await service.delete_media_record_by_path(
                "user-abc", "users/user-abc/videos/test.mp4"
            )
            is False
        )

    @pytest.mark.asyncio
    async def test_failed_delete_returns_false(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_http = AsyncMock()
        delete_resp = MagicMock()
        delete_resp.status_code = 500
        delete_resp.text = "boom"
        mock_http.delete = AsyncMock(return_value=delete_resp)
        service._http_client = mock_http

        assert (
            await service.delete_media_record_by_path(
                "user-abc", "users/user-abc/videos/test.mp4"
            )
            is False
        )

    @pytest.mark.asyncio
    async def test_transport_error_returns_false(self):
        service = MediaService(
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )
        mock_http = AsyncMock()
        mock_http.delete = AsyncMock(side_effect=httpx.ConnectError("unreachable"))
        service._http_client = mock_http

        assert (
            await service.delete_media_record_by_path(
                "user-abc", "users/user-abc/videos/test.mp4"
            )
            is False
        )
