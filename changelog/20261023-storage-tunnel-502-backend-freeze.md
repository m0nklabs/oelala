### Fixed
- **Backend freeze on storage outage.** `storage.oelala.xyz` (MinIO S3 API via
  the Cloudflare tunnel) returned 502 from 2026-10-23 ~02:00 UTC because both
  cloudflared configs pointed the route at `localhost:7990` (nothing listens
  there — config edited 2026-10-21 09:09, loaded when cloudflared restarted;
  the documented and actual MinIO port is 9000). With storage down, the first
  polled generation made `get_signed_media_url` → `presigned_get` perform a
  synchronous HTTP region lookup against the 502-ing endpoint **on the asyncio
  event loop**; urllib3 retry backoff froze the loop, the accept queue grew to
  900+ pending connections and the backend stopped serving (the "backend
  offline" report). Fix, both layers:
  - Infra: `cloudflared` storage ingress restored to `http://localhost:9000`
    in `/etc/cloudflared/config.yml` and `/home/flip/.cloudflared/config.yml`;
    cloudflared restarted; storage.oelala.xyz health verified 200.
  - Code: both MinIO clients in `storage_client.py` now pin
    `region="us-east-1"`, which makes presigning pure local HMAC computation —
    no HTTP, so a storage outage can no longer block presigning. Verified:
    presign in 0.000 s and a signed URL fetched 1.5 MB (HTTP 200) end to end.
  - Tests: `TestRegionPinned` in `tests/test_storage_client.py` fails if the
    presign path ever makes an HTTP call again.
- Related finding (not fixed here): the round-robin mirror node
  `storage2.oelala.xyz` answers HTTP 530 (tunnel/origin down) — direct
  `public_url()` links served from node 2 fail until that host is brought
  back.
