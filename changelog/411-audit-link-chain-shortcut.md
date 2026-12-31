### Changed
- `scripts/audit_legacy_references.py` now skips the redundant `_link_chain()` walk in `_link_hits()` for paths whose resolved form equals their lexical form, that are not symlinks and have no `..` component; behaviour for symlinks, loops, broken links and `..` traversals is unchanged.
