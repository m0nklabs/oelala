### Fixed

- Six backend modules used this deployment's own Supabase project URL as the **default** of
  `os.getenv("SUPABASE_URL", …)` — so a deployment with the variable unset silently talked to the
  operator's real project instead of failing. The default is now empty: a misconfiguration fails at
  the request, loudly, which is what rule 6 asks for.
- `docs/SUPABASE_SETUP.md` and `docs/USER_SYSTEM.md` carried the same project ref (and its
  dashboard, database host and user) a dozen times; they now use `<PROJECT_REF>`.

### Added

- `tests/test_no_production_identifiers.py`: no committed file may carry a `*.supabase.co` host.
  The pattern matches the shape, not one project, so it keeps working after a migration.
