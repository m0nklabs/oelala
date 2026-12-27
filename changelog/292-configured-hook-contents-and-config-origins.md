### Fixed

- **Contents of a configured hooks directory.** A `core.hooksPath` outside the scan roots had only its
  path judged, so a hook there invoking a script inside the audited checkout read as clean. The
  directory's entries are scanned like the default hooks directory now.
- **The link chain of a configuration origin.** Git reports the file a value came from; a global
  configuration that is a symlink into the tree carries no checkout path in its values, and only the
  origin's own link chain reveals the dependency. File origins are inspected now.
