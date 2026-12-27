### Fixed

- **Systemd unit values are tokenised and escaped the systemd way.** `shlex.split` dropped the
  backslash of `\x20` instead of decoding it to a space, so `WorkingDirectory=/opt/active\x20dir`
  was inspected as `/opt/activex20dir` and the dependency missed. Values now use a quote-aware
  tokenizer with C-style escape decoding (`\xNN`, octal, `\u`/`\U`, `\s`, `\n`, …).
- **A collapsed `..` in `core.hooksPath`/`core.worktree`/`core.excludesFile` keeps the hop.**
  Absolute and relative config path candidates no longer run through `normpath`, which erased
  `alias/..` before the symlink traversal; a plain relative path landing in the tree still matches
  through its lexical spelling.
- **Comment lines between a continued directive and its continuation are skipped.** systemd
  ignores them; closing the logical line at the comment left the continuation without a directive
  key and the linked path unscanned.
