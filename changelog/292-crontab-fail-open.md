### Fixed

- The decommission gate treated an **unreadable** user crontab as an **empty** one. `crontab -l`
  was read without inspecting its return code: a non-zero exit was accepted as "no jobs", so a
  broken `crontab` binary produced *"no references found — the path is safe to remove"* with exit
  **0**. Measured 2026-12-08 with a stub that exits 1 with `cannot open`: exit 0, clean bill.
- Only `no crontab for <user>` still counts as a complete, empty answer. Every other non-zero exit
  and every failure to run the command at all now produces a status note, so the audit reports exit
  **6** ("incomplete") instead of declaring an unscanned category safe. Three tests pin the cases:
  unreadable → 6, "no crontab for" → 0, readable → 0.
