### Fixed
- `scripts/audit_legacy_references.py` now records a `NOT audited` status note and exits 6 instead of crashing when an `os.scandir()` iterator raises `OSError` mid-listing (for example EIO/ESTALE on a FUSE/NFS mount or a racing unmount), across the tree, directory, pointer-tree, environment-directory and unit scans.
