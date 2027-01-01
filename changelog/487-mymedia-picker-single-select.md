### Fixed

- **MyMediaTool single-select pickers now select an item when the hover selection
  checkbox is clicked.** In single-select picker mode (`selectionMode` + `onSelectItem`,
  without `multiPick`) the `.select-checkbox` overlay called the internal browsing
  `toggleSelection` and stopped propagation, so it marked the card visually but never
  called `onSelectItem` (Image to Video "From My Creations", PostProcessingTool "Select
  from MyMedia", the shared creations picker). Checkbox clicks now call `onSelectItem`
  like a card click; normal browsing multi-selection and multi-select picker
  (`multiPick` / **Add selected**) behaviour is unchanged.
- **Picker mode locks the media type dropdown** to the picker's `filter` prop, so a
  single-select picker can no longer switch to another kind and hand a wrong-type item
  to its host; leaving picker mode restores the browsing filter.
- **Dashboard I2V creations picker stays visible over an active output** (the
  OutputPanel used to replace MyMediaTool, leaving "From My Creations" without a
  picker), requests image-only media while the picker is open, and now passes a stable
  `onCreationsModeChange` callback so ImageToVideoTool no longer re-runs its
  creations-mode effect on every Dashboard render.
- **ImageToVideoTool creation hand-off** checks `response.ok` before converting the
  fetched blob to a File and reports "Failed to load selected image" instead, ignoring
  an empty selection.

### Added

- Regression tests for single-select checkbox selection, picker filter locking and
  browsing/multiPick behaviour (`MyMediaTool.singleSelect.test.jsx`), the Dashboard
  output-panel hand-off (`creationsPicker.test.jsx`) and the I2V creations-tab hand-off
  (`ImageToVideoTool.creations.test.jsx`).
