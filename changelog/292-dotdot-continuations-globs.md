### Fixed

- **The initial path keeps its `..` components.** `_link_chain` `abspath`-ed the starting path,
  erasing `alias/..` before the alias symlink was walked: `WorkingDirectory=/opt/alias/../runtime`,
  with `alias` pointing into the tree, resolved outside and read clean.
- **Continued unit directives are parsed.** A trailing backslash joins the next physical line;
  without it `ExecStart=/usr/bin/python3 \` + `/opt/active/run.py` produced no path hit. Logical
  lines are inspected with the starting physical line number kept.
- **Glob directives are expanded.** `PathExistsGlob=`/`ConditionPathExistsGlob=`/
  `AssertPathExistsGlob=` patterns are expanded component by component (a wildcard before the
  linked component included) under a bounded entry budget, inspect matched paths and intermediate
  symlinks, and report incomplete coverage when the budget or an unreadable directory prevents a
  complete expansion.
