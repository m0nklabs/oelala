### Added

- Python SDK (sync + async): public `v2_catalog(family=None, role=None)` method for `GET /v2/catalog` with typed dataclass models for the catalog response (`V2CatalogResponse`, filters, enums, counts, adapters, model variants, LoRAs, inventory and inventory entries), exported from `oelala`.
- JavaScript/TypeScript SDK: public `v2Catalog({ family?, role? })` method plus exported `V2CatalogResponse`, `V2CatalogParams` and the nested catalog types.
- Offline `httpx.MockTransport` tests in `tests/test_sdk_v2_client.py` covering the catalog GET path, optional `family`/`role` query params, public/no-auth behavior, bearer forwarding when configured, response parsing and error mapping.
- `GET /v2/catalog` documented in `sdk/README.md`, `sdk/python/README.md` and `sdk/javascript/README.md`.
