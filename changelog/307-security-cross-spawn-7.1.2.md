### Fixed
- **Security: `cross-spawn` command injection on Windows** — the dev-only transitive dependency
  `cross-spawn` (pulled in by `eslint`) is bumped from `7.0.6` to `7.1.2` in
  `src/frontend/package-lock.json`, closing three advisories:
  - GHSA-ghv9-86vm-4v8m / CVE-2026-137199 (critical): command injection when spawning batch files,
    fixed in `7.1.0`.
  - GHSA-m6qr-m48x-3xhh / CVE-2026-137198 (high): argument injection via backslashes before a
    double quote, fixed in `7.1.0`.
  - GHSA-w3gc-668g-rf8f / CVE-2026-137197 (high): command injection when the command is not a
    plain program name or path, fixed in `7.1.1`.
  Batch-file arguments are now escaped with double quotes, `%` is neutralized, `cmd.exe` runs with
  `/e:on /v:off`, and line breaks are rejected. `7.1.2` additionally restores batch files found in
  `PATH` to seeing their own directory (`%~dp0`), a `7.1.0` regression that broke Gradle.
- No other package version changed and `package.json` is untouched: `eslint` already allowed
  `^7.0.6`, so `7.1.2` resolves inside the existing range.
