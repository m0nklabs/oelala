### Fixed

- The gallery orders media by `modified_at`, which the storage layer filled with S3's
  `Last-Modified` — the moment the bytes were **uploaded**. For anything migrated or copied that
  is not when the media was made: moving 1415 objects into the new storage on 2026-12-06 gave 122
  user files the same timestamp, so "newest first" put an arbitrary set on top and the videos the
  operator had just generated sank below older images.
- The listing now prefers `x-amz-meta-created` when an object carries it and falls back to
  `Last-Modified` otherwise, so objects uploaded before this field existed keep their old
  behaviour instead of being given an invented time. Nothing changes for fresh uploads, where the
  two values are the same moment.
- A ListObjects response does not carry user metadata on this server (measured: an empty map even
  with `include_user_meta=True`), so the listing reads it with one HEAD per object. That is the
  price of an order that means something, and a per-user listing is ~150 objects.
