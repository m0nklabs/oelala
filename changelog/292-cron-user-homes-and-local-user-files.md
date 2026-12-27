### Fixed

- Cron jobs resolve `~`/`$HOME` against the passwd home of the crontab owner (per-user spool
  filename) or the username field of a system crontab (`/etc/crontab`, `/etc/cron.d/*`) instead
  of the auditor's shell home. An unresolvable owner home is reported as unaudited rather than
  silently checked against `$HOME`.
- `~user` paths consult the passwd database for the real home before falling back to synthetic
  `/home/<user>` and `/Users/<user>` candidates, so users with nonstandard homes are found.
- While `~/.local` stays pruned as vendor/cache policy, regular files under `~/.local/bin` and
  `~/.local/share/applications` are content-scanned for scripts and desktop entries that name
  live paths.
- Symlinked entries in those user directories have their target's content scanned in the same
  bounded read, so `~/.local/bin/deploy -> /opt/tools/deploy.sh` whose target names the audited
  tree is reported instead of passing as clean.
- Linked directories under `~/.local/bin` and `~/.local/share/applications` are reported as
  `NOT audited` instead of being silently skipped (`os.walk` does not descend them), so a
  `~/.local/bin/tools -> /opt/tools` whose scripts name the audited tree cannot pass the gate
  as clean.
- Cron redirection targets (`2>/path`, `1>/path`, `2>>/path` and bare `>`/`>>`) have the leading
  descriptor/operator stripped like `_shell_embedded_paths` does, so a redirect through a symlink
  into the audited tree is link-checked instead of silently discarded.
- `direct_url.json` metadata is walked iteratively, and a payload nested beyond Python's JSON
  recursion limit is reported as `NOT audited` (exit 6) instead of crashing the CLI with a
  `RecursionError` traceback.
