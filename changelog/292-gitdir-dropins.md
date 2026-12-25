### Fixed

- **A `.git` pointer keeps `..` components.** `gitdir: /opt/alias/../metadata` traverses the
  symlink `alias` on the kernel before `..`; normalising the pointer erased that hop and also
  made `_git_dir` inspect an unrelated `/opt/metadata`. The pointer's components are preserved,
  its complete link chain is inspected, and `_git_dir` returns the preserved path so metadata
  passes follow the path Git resolves.
- **Type-wide drop-in directories are recognised.** A tracked `deploy/service.d/override.conf`
  (systemd reads `service.d` for every unit of that type) is now included in the repository
  semantic scan, like the per-unit `app.service.d` form.
