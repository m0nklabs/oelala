### Fixed
- `useGeneration()` now re-throws failed `/v2/generate` requests after recording the error, so the calling tool's catch block displays the API's error detail instead of silently doing nothing (the previous behaviour hid a 400 from an unavailable cloud adapter in the console).
- The text-to-video tool's catch block now renders the API error message in its error banner instead of only logging it to the console; a caller-level test covers the visible error path.
