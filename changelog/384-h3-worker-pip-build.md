### Fixed
- The MiniMax-H3 worker image build no longer fails on pip's apt `cryptography` conflict: install pinned pip `cryptography==50.0.1` with `--ignore-installed` and pin `runpod==1.12.0`, `requests==2.34.2`, `httpx==0.28.1` and `huggingface_hub==1.33.0` for reproducible builds.
