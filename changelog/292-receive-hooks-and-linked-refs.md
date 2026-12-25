### Fixed

- **Push hooks and the directory they run from.** A relative `core.hooksPath` names two places: non-push
  hooks run from the worktree root, push hooks from the Git directory. Only the first was judged, so a
  receive hook could live in the audited tree unnoticed. Both bases are inspected now.
- **Reference metadata.** `.git/refs` linked into the audited checkout was invisible to every pass —
  discovery prunes `.git`, and the configuration, object and hook passes each look elsewhere. The refs
  directories, `packed-refs` and the `HEAD`-family files are inspected now.
