### Fixed
- Webhook create/update now validate target URLs with a shared SSRF-safe validator: only `http`/`https`, a non-empty hostname, no whitespace or control characters, valid ports (closing empty-port and port-0 values), and rejection of literal non-public IPv4/IPv6 targets (private, loopback, link-local, multicast, unspecified, reserved, IPv6 site-local and IPv4-mapped IPv6) plus local hostnames (`localhost`, `*.localhost`, `*.local`, `localhost.localdomain`, `ip6-localhost`, `ip6-loopback`, `local`).
- Webhook delivery re-validates the target and resolves the hostname asynchronously before every POST; if any resolved address is non-public or DNS resolution fails/times out/returns no usable address, the delivery is blocked, logged and recorded as a failed delivery without an HTTP request (non-fatal to callers, and covers pre-existing database rows, retries and test webhooks).
- Webhook logs now redact userinfo, paths and query strings from target URLs and never include the signing secret; delivery does not follow redirects (`follow_redirects=False`).

### Changed
- Webhook CRUD keeps JWT ownership and the existing API shape; no auth, database-migration, dependency or new-endpoint changes. The DNS-rebinding window between the delivery-time resolution check and httpx's own connect is documented as out of scope.
