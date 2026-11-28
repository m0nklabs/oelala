### Fixed
- MiniMax-H3 model-variant selector in the T2V and I2V tools: six variant
  buttons rendered in one non-wrapping flex row, clipping the last one
  ("🎬 Officieel" — the official
  `minimax_h3_fl2va_pruned_int8_convrot.safetensors` weights) out of view, so
  only five variants were selectable. The variant group now stacks top-to-bottom
  via a new `.grok-toggle-group.vertical` modifier (`App.css`), applied to the
  H3 variant selector in both tools; resolution and sampling groups stay
  horizontal.
