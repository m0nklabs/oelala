### Fixed

- **Git configuration.** Discovery prunes `.git`, the pointer scan reads only the `gitdir` line, and
  neither Git subprocess reports configuration, so a surviving repository with
  `core.hooksPath = /srv/old/hooks` was certified clean. Git configuration — including `include.path`
  and `includeIf` files — is now audited.
- **A symlinked alternates file.** `objects/info/alternates` was read without inspecting the file
  itself, so a link into the tree whose contents named a store elsewhere left no trace.
- **Intermediate link stops.** A chain can pass through the tree and end outside it
  (`app.service -> /opt/active/app.service`, `/opt/active -> /srv/old/deploy`, that file pointing
  outside), where neither the first hop nor the final target contains the path. Every intermediate
  symlink is now inspected; the check runs after the direct ones so their more specific explanation
  keeps winning.
- **A vacuous assertion** in the linked-worktree regression — `assert … or True` on a `glob()`
  iterator verified nothing; it now materialises the iterator and asserts it is empty.
