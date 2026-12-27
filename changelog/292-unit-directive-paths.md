### Fixed

- **Unit directives that name a linked path are resolved.** `scan_file` only searched unit text
  for the literal audited path, so `WorkingDirectory=/opt/active` read clean when `/opt/active`
  links into the tree — deletion would still break the service. Path-valued directives
  (`WorkingDirectory`, `EnvironmentFile`, `ExecStart` program/arguments, path lists, `Condition*`/
  `Assert*` path checks, `Standard*` file schemes, …) now have each absolute path resolved and its
  link chain inspected; hits point at the unit line with the link evidence.
- **The growing-file regression spies on the read size.** Bounded and unbounded reads produced the
  same note when the length check stayed, so the test could not tell them apart. It now records
  the `read()` argument and asserts it is at most `MAX_SCAN_BYTES + 1`.
