### Fixed

- **Cron roots receive crontab command inspection too.** A job in `/etc/crontab` or `/etc/cron.d`
  naming an external script such as `/opt/start.sh` was only matched literally, so when that script
  referenced the audited checkout and every other root was clean the audit exited 0. Every file in
  a cron root is parsed for cron commands now — including the system crontab username field before
  the command — and each command path is link-checked and its external script content-scanned
  under the existing bounded read and shared seen set.
- **Cron macro schedules are parsed.** `@reboot /opt/start.sh` (and `@yearly`, `@monthly`,
  `@weekly`, `@daily`, `@midnight`, `@hourly`) has no five schedule fields, so the parser discarded
  its command and a boot-time dependency through an external script or a symlinked path read
  clean. Macro schedules now yield the command after the macro in both user and system crontabs.
