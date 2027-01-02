### Fixed
- **Pin the MinIO client region so presigning never blocks the event loop.** Both
  Minio clients in `src/backend/storage_client.py` (the internal client and the
  public presign client) now get a pinned region via the new `MINIO_REGION` env
  var (default `us-east-1`, empty/whitespace falls back to the default, also
  available as the `StorageClient(region=...)` argument). Without a region, the
  MinIO SDK made a synchronous HTTP `GetBucketLocation` request on every
  presign; a storage outage (2026-10-23, the storage endpoint returning 502)
  then froze the backend accept loop. Presigning is now pure local HMAC
  computation, covered by mocked tests that fail on any HTTP call.
