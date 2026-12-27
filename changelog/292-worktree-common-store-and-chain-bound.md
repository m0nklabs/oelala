### Fixed

- **Linked worktrees** put their own metadata in `<main>/.git/worktrees/<name>` and borrow the object
  database from the common directory named in their `commondir` file. The alternates probe therefore
  read a path that does not exist there, so a worktree of a shared clone stayed invisible. The common
  directory is now resolved before the object store is inspected.
- **Truncated inventory.** When enough alternate stores exhausted the traversal bound, the remaining
  stores were dropped without a note, so an unvisited second-hop dependency could still produce a
  clean result. The bound stays; running out of it is now reported as incomplete coverage.
