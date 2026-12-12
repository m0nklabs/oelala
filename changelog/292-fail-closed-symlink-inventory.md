### Fixed
- Legacy-reference audit 1.0.1 no longer certifies skipped repository symlink content, failed link inventories/readlink operations, Git read-error diagnostics, pruned repository search directories, or failed repository-discovery listings as clean.
- Inspect dangling systemd unit/drop-in symlinks and unit links in `.wants`/`.requires` directories before declaring a decommission audit complete.
