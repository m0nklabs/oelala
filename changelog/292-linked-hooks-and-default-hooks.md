### Fixed

- **A hooks path behind a symlinked parent.** `core.hooksPath` pointing at an external alias whose
  parent link points into the tree was missed by both configuration passes: the value contains no
  needle, and resolving the path lexically cannot follow a parent link. The resolved path is now
  inspected with the same link logic as every other path.
- **The default hooks directory.** A repository with `.git/hooks` linked into the old checkout and no
  `core.hooksPath` at all read as clean: discovery prunes `.git`, and the configuration and object
  passes never look at hooks. The common git directory's `hooks` and every entry in it are judged now.
