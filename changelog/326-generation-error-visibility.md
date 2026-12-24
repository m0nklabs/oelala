### Fixed
- `useGeneration()` now re-throws failed `/v2/generate` requests after recording the error, so the calling tool's catch block displays the API's error detail instead of silently doing nothing (the previous behaviour hid a 400 from an unavailable cloud adapter in the console).
