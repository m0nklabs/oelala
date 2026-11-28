### Fixed
- RunPod submissions that get rejected (HTTP 4xx) now raise a `RuntimeError`
  carrying the endpoint ID and RunPod's JSON `detail` instead of httpx's bare
  `409 Conflict` status line, which made a paused endpoint look like a mystery
  bug. Live case: `oelala-minimax-h3` sat at `workersMax=0`
  (`ENDPOINT_PAUSED — Endpoint is paused (max_workers=0). Set max_workers > 0
  to accept work.`) and every H3 I2V/T2V request failed with an opaque 409.
  The endpoint was restored to its configured `workersMin=0, workersMax=2`
  via the GraphQL `saveEndpoint` mutation and verified with a cheap probe job
  (handler rejected a workflow-less request in 163 ms; a real generation then
  ran). Tests: two new cases in `tests/test_runpod_client.py` cover the
  paused-detail error and the accepted-run path.
