### Changed
- `scripts/audit_legacy_references.py`: `_matches()` no longer re-escapes every needle spelling and
  rebuilds the two boundary regex strings on each scanned line. The compiled boundary patterns are
  cached per expanded spelling tuple in `_needle_patterns()`, keyed on the memoized
  `_expand_needle()` output so a changed needle or home root cannot reuse stale patterns. A literal
  substring check skips the regex engine when a spelling is absent from the text. Matching
  semantics are unchanged (boundaries, dash-prefixed unit values, all spellings, tuple needles,
  symlink spellings, `~`/`$HOME` expansion and case sensitivity). Audit CLI version bumped to
  1.1.49 (#351).
- Performance on a synthetic `--home` config tree (60 files, 60,000 lines, 5.1 MB; the scan made
  60,720 `_matches()` calls): a plain checkout needle (6 spellings) used to issue 717,360
  `re.search()` and 359,280 `re.escape()` calls per scan; the changed script now issues zero
  module-level `re.search()` calls, with 6 `re.escape()` and 12 `re.compile()` calls for the whole
  scan once the pattern cache is warmed (60,719 hits, 1 miss). Five alternating paired runs: plain
  min/median 3.196 s / 3.762 s → 0.614 s / 0.930 s; a symlinked `--path` alias (8 spellings,
  previously 954,240 `re.search()` and 477,840 `re.escape()` calls) 2.914 s / 3.019 s → 0.557 s /
  0.604 s, with identical reports before and after (#351).

### Added
- Regression tests in `tests/test_audit_legacy_references.py` comparing `_matches()` with the
  previous per-line implementation across single, tuple and multi-spelling needles, path
  boundaries, symlink and home-root spellings, and random boundary texts; a compile/call-count
  test proves repeated `_matches()` calls reuse the cached patterns without calling `re.escape`,
  `re.compile` or `re.search` again, and another pins the cache key to the expanded spellings when
  `$HOME` changes (#351).
