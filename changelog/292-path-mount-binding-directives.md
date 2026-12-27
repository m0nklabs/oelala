### Fixed

- **`.path` and `.mount` directives are resolved too.** `PathExists=`, `PathExistsGlob=`,
  `PathChanged=`, `PathModified=`, `DirectoryNotEmpty=`, and mount `What=`/`Where=` name paths a
  unit watches or mounts; a link into the tree behind them was invisible.
- **Binding directives split source and destination.** `BindPaths=`/`BindReadOnlyPaths=` carry
  `source[:destination[:options]]` per entry and `TemporaryFileSystem=` carries `path[:options]`;
  treating the colon-joined string as one filename missed a source or destination symlink. Both
  path parts are inspected now (escaped `\:` stays part of the path, options are ignored).
