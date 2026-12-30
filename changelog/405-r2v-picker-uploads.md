### Fixed

- **R2V / media picker now lists the user's uploaded files.** `GET /api/media/unified`
  merges the `uploads/` library into the typed `image` / `video` / `audio` listings and
  classifies each upload by stored media type, content type or file extension, so files
  saved by `uploadUserMedia('uploads', …)` (ImageToVideoTool sidecar and the new picker
  upload) are selectable in R2V and the shared MyMediaTool listing. Non-media uploads are
  skipped; entries keep `source: "user"`, `visibility: "private"` and the
  `/user/media/uploads/<filename>` URL.
- **MyMediaTool selection-mode picker no longer lets a saved gallery filter override its
  `filter` prop**, and the `audio` filter now requests `audio` instead of `all`.

### Added

- **Upload action inside the MyMediaTool picker** (selection mode): a compact icon button
  uploads a chosen image/video/audio file to the typed `images` / `videos` / `audio`
  prefix, reports progress and errors, refreshes the list and pre-selects the new file
  for **Add selected** (single-select pickers deliver it via `onSelectItem`).
- Backend version bumped to `1.0.9`.
