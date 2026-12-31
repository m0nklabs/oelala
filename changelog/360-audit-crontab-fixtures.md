### Changed
- Strengthened the system-crontab audit coverage test: fixtures are now named
  `crontab` and `cron.d/job`, and the job's external script is reached through a
  `~` path resolved against the username's passwd home (#360).
