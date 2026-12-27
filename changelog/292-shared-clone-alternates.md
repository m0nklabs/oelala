### Fixed

- A surviving repository created with `git clone --shared` (or `--reference`) borrows its object
  store from a repository inside the audited tree and records that in
  `<gitdir>/objects/info/alternates`. Neither `git grep` nor `git ls-files` reads that file, so a
  clone with clean worktree files certified a repository whose objects would disappear with the
  tree — deleting it would corrupt the clone. The audit now inspects alternate object stores,
  resolving entries against the **object database** (as Git does) and following chains with a
  bound; an alternates file that cannot be read is reported as incomplete coverage instead of being
  skipped.
