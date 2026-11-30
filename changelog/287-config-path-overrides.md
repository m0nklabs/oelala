
- The same mechanism now covers the three paths that kept runtime data on volatile storage or
  inside the checkout: `OELALA_UPLOAD_DIR`, `OELALA_GENERATED_DIR` and `OELALA_TOOLKIT_DIR`
  (`app.py`'s `/tmp` literals and `face_train_service.py`'s checkout-relative toolkit path).
  Unset reproduces the historical behaviour exactly, which a test asserts.
