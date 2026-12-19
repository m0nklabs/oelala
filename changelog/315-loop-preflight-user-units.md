### Fixed

- `docs/OELALA_LOOP.md` preflight and survey now check the oelala user units with
  `systemctl --user` (exporting `XDG_RUNTIME_DIR` when needed) instead of bare `systemctl`,
  which reported active services as inactive on aikvm3.
