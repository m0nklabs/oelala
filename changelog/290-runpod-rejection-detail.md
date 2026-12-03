### Fixed

- A RunPod endpoint that rejects a submission now reports **why**. A paused endpoint answers `409`
  with `{"detail": "Endpoint is paused (max_workers=0)…"}`, but the client raised a bare
  `raise_for_status()`, so the operator saw a generic failure and the actual cause was only visible
  in RunPod's dashboard. `submit_workflow` (`/run`) and `submit_workflow_sync` (`/runsync`) now
  surface the endpoint id, the HTTP status and the body's `detail` (falling back to the response
  text, then the reason phrase).
