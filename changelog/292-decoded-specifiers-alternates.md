### Fixed

- **A decoded directive path is a reference even without a link.** `WorkingDirectory=/srv/old\x2dcheckout`
  decodes to the audited path, but the literal line does not match and the branch discarded the
  decoded value assuming the literal scan had reported it; clean roots then exited 0. Decoded
  matches are reported when the original line does not match.
- **Systemd specifiers are not silently dropped.** `WorkingDirectory=%h/old-checkout` needs the
  manager/user context the scanner does not have; instead of discarding a value that does not
  start with `/`, the directive is reported as unaudited (exit 6).
- **Alternate object stores keep `..` components.** An `alternates` entry `/opt/alias/../objects`
  traverses the `alias` symlink before `..`; normalising it to `/opt/objects` erased the hop and
  could return clean. Absolute and relative entries keep their components now, matching the
  hooks-path handling.
