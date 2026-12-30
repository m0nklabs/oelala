### Fixed
- The H3 worker image now pins `huggingface_hub==2.8.0`, required by `transformers==5.27.1`; the previous `1.33.0` pin made ComfyUI fail at startup with an `ImportError` on `CLIPTokenizer`.
