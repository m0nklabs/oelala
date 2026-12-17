### Fixed

- **Non-regular metadata files are never opened.** `_read_gitfile` and `_read_metadata` opened a
  path without checking its type, so a `commondir` marker that is a FIFO with no writer blocked
  the audit in `open()` forever instead of reporting incomplete coverage. Both refuse anything but
  a regular file first; a FIFO `commondir` now yields the `commondir could not be read` note.
- **`scan_file` bounds the read itself.** The `MAX_SCAN_BYTES` stat check is a snapshot: a log that
  grew past the cap before `read_text` was read in full, defeating the memory bound. The file is
  read with `MAX_SCAN_BYTES + 1` bytes now, and exceeding the cap reports the file as uninspected
  while keeping link hits recorded before it.
