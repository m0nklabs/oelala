### Changed
- Made the deeply nested `direct_url.json` recursion regression test
  interpreter-independent: it accepts either the `json.loads()` `RecursionError`
  marker or the iterative `MAX_DIRECT_URL_DEPTH` marker, and deterministically
  pins the depth marker with a parser-accepted nested document (#359).
