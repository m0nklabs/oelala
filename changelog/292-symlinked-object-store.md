### Fixed

- A surviving repository whose `.git/objects` is a **directory symlink** into the audited tree was
  invisible: the link walk judged `.git` itself, repository discovery prunes `.git`, and the
  alternates walk only read `info/alternates` — which a symlinked store does not have. Every object
  store is now judged as a link before its alternates are read, so deleting the tree can no longer
  silently remove a surviving repository's objects.
