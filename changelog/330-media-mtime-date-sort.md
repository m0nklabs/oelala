### Fixed

- My Media date sorting (Ascending/Descending) now works: media timestamps are parsed with the standard library instead of the optional `python-dateutil` dependency, which is absent from the backend service interpreter and caused every media `mtime` to be `0.0`.
