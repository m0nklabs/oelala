"""Tests for the read-only Oelala CLI and its agent skill.

All HTTP traffic goes through ``httpx.MockTransport`` — no network is used.
Covers command parsing, table and JSON output, HTTP 4xx/5xx/timeout errors,
base-URL/timeout configuration, the ``/v2/catalog`` -> ``/v2/adapters`` fallback,
and the committed CLI README / agent skill.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, Callable, List

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SDK_CLI = REPO_ROOT / "sdk" / "cli"
CLI_PACKAGE = SDK_CLI / "oelala_cli"
SKILL_PATH = REPO_ROOT / "sdk" / "skills" / "oelala" / "SKILL.md"
CHANGELOG_PATH = REPO_ROOT / "changelog" / "504-read-only-cli.md"

if str(SDK_CLI) not in sys.path:
    sys.path.insert(0, str(SDK_CLI))

from oelala_cli import __version__ as CLI_VERSION  # noqa: E402
from oelala_cli.cli import main  # noqa: E402

ADAPTERS_PAYLOAD = {
    "adapters": [
        {
            "name": "t2i_flux",
            "model_family": "flux",
            "supported_ops": ["generate"],
            "input_types": ["text"],
            "output_type": "image",
            "compute": "local",
            "lora_format": "single",
            "constraints": {"max_width": 2048},
        },
        {
            "name": "i2v_ltx",
            "model_family": "ltx",
            "supported_ops": ["generate", "transform"],
            "input_types": ["image"],
            "output_type": "video",
            "compute": "cloud",
            "lora_format": "single",
            "constraints": {"max_frames": 257},
        },
    ],
    "count": 2,
}

ESTIMATE_PAYLOAD = {
    "adapter": "t2i_flux",
    "credits_required": 5,
    "constraints": {"max_width": 2048, "min_width": 256},
}

CATALOG_PAYLOAD = {
    "schema_version": "1.0",
    "filters": {"family": None, "role": "all"},
    "enums": {
        "operation": ["generate", "transform"],
        "media_type": ["image", "video"],
        "compute_target": ["local", "cloud"],
        "lora_format": ["none", "single"],
    },
    "request_schema": {"title": "GenerationRequest"},
    "retired_model_families": {},
    "adapters": ADAPTERS_PAYLOAD["adapters"],
    "loras": [
        {
            "display_name": "Detail Pack",
            "filename": "detail.safetensors",
            "base_model": "flux",
            "modes": ["image"],
            "recommended_strength": 0.8,
            "nsfw": False,
            "trigger_words": ["detail", "sharp", "crisp", "extra"],
        },
    ],
    "inventory": {
        "source": "docs/model_catalog.yaml",
        "available": True,
        "entries": [
            {
                "filename": "flux.safetensors",
                "family": "flux",
                "role": "checkpoint",
                "quantization": "fp8",
                "size_gb": 12.5,
            },
        ],
    },
    "counts": {"adapters": 2, "loras": 1, "inventory": 1},
}

LLMS_TEXT = "# Oelala\n\n- `GET /v2/adapters` is public.\n"

OPENAPI_DOCUMENT = {
    "openapi": "3.1.0",
    "info": {"title": "Oelala API", "version": "2.0.0"},
    "paths": {
        "/v2/adapters": {"get": {"summary": "List adapters"}},
        "/v2/estimate": {"post": {"summary": "Estimate cost"}},
        "/v2/catalog": {"get": {"summary": "Catalog"}},
        "/api/v1/health": {"get": {}},
        "/api/v1/credits": {"get": {}},
        "/api/v1/generate": {"post": {}},
        "/llms.txt": {"get": {}},
        "/health": {"get": {}},
        "/health/deep": {"get": {}},
        "/webhooks/{webhook_id}/test": {"post": {}},
    },
}

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OELALA_BASE_URL",
        "OELALA_API_BASE_URL",
        "OELALA_CLI_TIMEOUT_SECONDS",
        "OELALA_API_KEY",
        "OELALA_ACCESS_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


def _json(payload: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


def _run(handler: Handler, argv: List[str]):
    requests: List[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(recording_handler)
    out = io.StringIO()
    err = io.StringIO()
    code = main(argv, transport=transport, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue(), requests


def _assert_no_auth(request: httpx.Request) -> None:
    assert request.headers.get("authorization") is None
    assert request.headers.get("x-api-key") is None


def test_adapters_json_prints_payload_and_sends_no_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OELALA_API_KEY", "oelala_test_key")
    monkeypatch.setenv("OELALA_ACCESS_TOKEN", "test.jwt.token")

    code, out, err, requests = _run(
        lambda request: _json(ADAPTERS_PAYLOAD),
        ["adapters", "--json"],
    )

    assert code == 0
    assert err == ""
    assert json.loads(out) == ADAPTERS_PAYLOAD
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "GET"
    assert str(request.url) == "https://api.oelala.xyz/v2/adapters"
    _assert_no_auth(request)


def test_adapters_table_contains_columns_and_rows() -> None:
    code, out, err, requests = _run(
        lambda request: _json(ADAPTERS_PAYLOAD),
        ["adapters"],
    )

    assert code == 0
    assert err == ""
    assert "2 adapters" in out
    for header in ("NAME", "OPS", "OUTPUT", "COMPUTE", "FAMILY"):
        assert header in out
    assert "t2i_flux" in out
    assert "i2v_ltx" in out
    assert "generate,transform" in out
    assert len(requests) == 1


def test_adapters_empty_payload_is_reported() -> None:
    code, out, err, _ = _run(
        lambda request: _json({"adapters": [], "count": 0}),
        ["adapters"],
    )

    assert code == 0
    assert err == ""
    assert "0 adapters" in out
    assert "No adapters returned." in out


@pytest.mark.parametrize(
    "argv",
    [
        ["--json", "adapters"],
        ["adapters", "--json"],
    ],
)
def test_json_flag_works_before_or_after_subcommand(argv: List[str]) -> None:
    code, out, err, _ = _run(
        lambda request: _json(ADAPTERS_PAYLOAD),
        argv,
    )

    assert code == 0
    assert err == ""
    assert json.loads(out) == ADAPTERS_PAYLOAD


def test_estimate_posts_typed_parameters() -> None:
    argv = [
        "estimate",
        "--operation",
        "generate",
        "--target-type",
        "image",
        "--prompt",
        "a cat riding a unicorn through space",
        "--negative-prompt",
        "blurry",
        "--width",
        "1024",
        "--height",
        "1024",
        "--steps",
        "30",
        "--cfg",
        "7.5",
        "--seed",
        "42",
        "--frames",
        "97",
        "--fps",
        "24",
        "--resolution",
        "1080p",
        "--aspect-ratio",
        "16:9",
        "--duration",
        "5.5",
        "--megapixels",
        "1.5",
        "--model-variant",
        "pro",
        "--quality-mode",
        "standard",
        "--adapter-hint",
        "t2i_flux",
        "--lightning",
        "--json",
    ]
    expected_request = {
        "operation": "generate",
        "target_type": "image",
        "prompt": "a cat riding a unicorn through space",
        "negative_prompt": "blurry",
        "width": 1024,
        "height": 1024,
        "steps": 30,
        "cfg": 7.5,
        "seed": 42,
        "frames": 97,
        "fps": 24,
        "resolution": "1080p",
        "aspect_ratio": "16:9",
        "duration": 5.5,
        "megapixels": 1.5,
        "model_variant": "pro",
        "quality_mode": "standard",
        "adapter_hint": "t2i_flux",
        "lightning": True,
    }

    code, out, err, requests = _run(
        lambda request: _json(ESTIMATE_PAYLOAD),
        argv,
    )

    assert code == 0
    assert err == ""
    assert json.loads(out) == ESTIMATE_PAYLOAD
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert request.url.path == "/v2/estimate"
    assert json.loads(request.content) == expected_request
    assert request.headers["content-type"].startswith("application/json")
    _assert_no_auth(request)


def test_estimate_table_shows_cost_and_constraints() -> None:
    code, out, err, _ = _run(
        lambda request: _json(ESTIMATE_PAYLOAD),
        [
            "estimate",
            "--operation",
            "generate",
            "--target-type",
            "image",
            "--prompt",
            "a cat",
        ],
    )

    assert code == 0
    assert err == ""
    assert "adapter" in out
    assert "t2i_flux" in out
    assert "credits_required" in out
    assert "5" in out
    assert "constraints" in out
    assert "max_width" in out


def test_estimate_param_adds_json_typed_fields() -> None:
    loras = [{"name": "detail", "strength": 0.75}]
    code, out, err, requests = _run(
        lambda request: _json(ESTIMATE_PAYLOAD),
        [
            "estimate",
            "--operation",
            "generate",
            "--target-type",
            "image",
            "--param",
            "seed=7",
            "--param",
            "lightning=true",
            "--param",
            f"loras={json.dumps(loras)}",
            "--param",
            "note=plain",
            "--json",
        ],
    )

    assert code == 0
    assert err == ""
    assert len(requests) == 1
    assert json.loads(requests[0].content) == {
        "operation": "generate",
        "target_type": "image",
        "seed": 7,
        "lightning": True,
        "loras": loras,
        "note": "plain",
    }


@pytest.mark.parametrize(
    "extra_args, expected_error",
    [
        (["--param", "broken"], "KEY=VALUE"),
        (["--prompt", "cat", "--param", "prompt=dog"], "duplicates a parameter"),
        (["--param", "seed=1", "--param", "seed=2"], "repeats key"),
        (["--param", "bad key=1"], "invalid key"),
    ],
)
def test_estimate_rejects_invalid_params(
    extra_args: List[str],
    expected_error: str,
) -> None:
    argv = [
        "estimate",
        "--operation",
        "generate",
        "--target-type",
        "image",
        *extra_args,
    ]
    code, out, err, requests = _run(
        lambda request: _json(ESTIMATE_PAYLOAD),
        argv,
    )

    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert expected_error in err
    assert requests == []


@pytest.mark.parametrize(
    "argv, missing",
    [
        (["estimate", "--target-type", "image"], "operation"),
        (["estimate", "--operation", "generate"], "target-type"),
    ],
)
def test_estimate_requires_operation_and_target_type(
    argv: List[str],
    missing: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    transport = httpx.MockTransport(
        lambda request: pytest.fail("no HTTP request expected")
    )
    with pytest.raises(SystemExit) as excinfo:
        main(
            argv,
            transport=transport,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )

    assert excinfo.value.code == 2
    assert missing in capsys.readouterr().err


def test_unknown_subcommand_exits_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    transport = httpx.MockTransport(
        lambda request: pytest.fail("no HTTP request expected")
    )
    with pytest.raises(SystemExit) as excinfo:
        main(
            ["generate"],
            transport=transport,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )

    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_catalog_uses_v2_catalog_with_filters() -> None:
    code, out, err, requests = _run(
        lambda request: _json(CATALOG_PAYLOAD),
        ["catalog", "--family", "ltx", "--role", "adapters", "--json"],
    )

    assert code == 0
    assert err == ""
    assert json.loads(out) == CATALOG_PAYLOAD
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "GET"
    assert request.url.path == "/v2/catalog"
    assert request.url.params.get("family") == "ltx"
    assert request.url.params.get("role") == "adapters"
    _assert_no_auth(request)


def test_catalog_table_summary() -> None:
    code, out, err, _ = _run(
        lambda request: _json(CATALOG_PAYLOAD),
        ["catalog"],
    )

    assert code == 0
    assert err == ""
    assert "schema_version: 1.0" in out
    assert "counts: adapters=2, loras=1, inventory=1" in out
    assert "filters: family=None, role=all" not in out
    assert "filters: role=all" in out
    assert "t2i_flux" in out


def test_catalog_role_loras_renders_lora_table() -> None:
    payload = dict(CATALOG_PAYLOAD)
    payload["filters"] = {"family": None, "role": "loras"}
    payload["adapters"] = []

    code, out, err, _ = _run(
        lambda request: _json(payload),
        ["catalog", "--role", "loras"],
    )

    assert code == 0
    assert err == ""
    assert "Detail Pack" in out
    assert "0.8" in out
    assert "detail, sharp, crisp (+1)" in out
    assert "no" in out


def test_catalog_role_inventory_renders_inventory_table() -> None:
    payload = dict(CATALOG_PAYLOAD)
    payload["filters"] = {"family": None, "role": "inventory"}
    payload["adapters"] = []

    code, out, err, _ = _run(
        lambda request: _json(payload),
        ["catalog", "--role", "inventory"],
    )

    assert code == 0
    assert err == ""
    assert "flux.safetensors" in out
    assert "checkpoint" in out
    assert "fp8" in out
    assert "12.5" in out


def test_catalog_falls_back_to_adapters_on_404() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/catalog":
            return _json({"detail": "Not Found"}, status=404)
        assert request.url.path == "/v2/adapters"
        return _json(ADAPTERS_PAYLOAD)

    code, out, err, requests = _run(
        handler,
        ["catalog", "--json", "--family", "flux"],
    )

    assert code == 0
    assert json.loads(out) == ADAPTERS_PAYLOAD
    assert "falling back to GET /v2/adapters" in err
    assert "filters are not applied" in err
    assert [request.url.path for request in requests] == [
        "/v2/catalog",
        "/v2/adapters",
    ]
    assert requests[0].url.params.get("family") == "flux"
    assert not requests[1].url.params


def test_catalog_fallback_table_renders_adapters() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/catalog":
            return _json({"detail": "Not Found"}, status=404)
        return _json(ADAPTERS_PAYLOAD)

    code, out, err, _ = _run(handler, ["catalog"])

    assert code == 0
    assert "2 adapters" in out
    assert "t2i_flux" in out
    assert "falling back to GET /v2/adapters" in err
    assert "filters are not applied" not in err


def test_catalog_does_not_fall_back_on_server_error() -> None:
    code, out, err, requests = _run(
        lambda request: _json({"detail": "boom"}, status=500),
        ["catalog", "--json"],
    )

    assert code == 1
    assert out == ""
    assert "HTTP 500" in err
    assert "boom" in err
    assert len(requests) == 1


def test_docs_prints_llms_txt() -> None:
    code, out, err, requests = _run(
        lambda request: httpx.Response(200, text=LLMS_TEXT),
        ["docs"],
    )

    assert code == 0
    assert err == ""
    assert out == LLMS_TEXT
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/llms.txt"
    _assert_no_auth(requests[0])


def test_docs_json_wraps_llms_content() -> None:
    code, out, err, _ = _run(
        lambda request: httpx.Response(200, text=LLMS_TEXT),
        ["docs", "--json"],
    )

    assert code == 0
    assert err == ""
    assert json.loads(out) == {"source": "/llms.txt", "content": LLMS_TEXT}


def test_docs_openapi_summary_table() -> None:
    code, out, err, requests = _run(
        lambda request: _json(OPENAPI_DOCUMENT),
        ["docs", "--openapi"],
    )

    assert code == 0
    assert err == ""
    assert "title: Oelala API" in out
    assert "version: 2.0.0" in out
    assert "paths: 10" in out
    assert "operations: 10" in out
    assert "/v2" in out
    assert "/api/v1" in out
    assert len(requests) == 1
    assert requests[0].url.path == "/openapi.json"


def test_docs_openapi_summary_json() -> None:
    code, out, err, _ = _run(
        lambda request: _json(OPENAPI_DOCUMENT),
        ["docs", "--openapi", "--json"],
    )

    assert code == 0
    assert err == ""
    assert json.loads(out) == {
        "title": "Oelala API",
        "version": "2.0.0",
        "path_count": 10,
        "operation_count": 10,
        "prefixes": {
            "/api/v1": 3,
            "/health": 2,
            "/llms.txt": 1,
            "/v2": 3,
            "/webhooks": 1,
        },
    }


@pytest.mark.parametrize(
    "status, body, expected",
    [
        (400, {"detail": "Unknown adapter"}, "Unknown adapter"),
        (404, {"detail": "Not Found"}, "Not Found"),
        (
            422,
            {
                "detail": [
                    {
                        "loc": ["body", "operation"],
                        "msg": "field required",
                    }
                ]
            },
            "field required",
        ),
        (500, {"detail": "Internal error"}, "Internal error"),
        (503, "Service unavailable", "Service unavailable"),
    ],
)
def test_http_error_reports_detail_and_exit_1(
    status: int,
    body: Any,
    expected: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, dict):
            return httpx.Response(status, json=body)
        return httpx.Response(status, text=body)

    code, out, err, requests = _run(handler, ["adapters", "--json"])

    assert code == 1
    assert out == ""
    assert f"HTTP {status}" in err
    assert expected in err
    assert "Traceback" not in err
    assert len(requests) == 1


def test_non_json_success_response_is_reported() -> None:
    code, out, err, _ = _run(
        lambda request: httpx.Response(200, text="<html>oops</html>"),
        ["adapters"],
    )

    assert code == 1
    assert out == ""
    assert "non-JSON response" in err
    assert "Traceback" not in err


def test_timeout_env_is_reported_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OELALA_CLI_TIMEOUT_SECONDS", "5")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    code, out, err, _ = _run(handler, ["adapters"])

    assert code == 1
    assert out == ""
    assert "timed out after 5 seconds" in err
    assert "Traceback" not in err


def test_timeout_flag_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OELALA_CLI_TIMEOUT_SECONDS", "5")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    code, out, err, _ = _run(handler, ["--timeout", "2.5", "adapters"])

    assert code == 1
    assert out == ""
    assert "timed out after 2.5 seconds" in err


def test_network_error_is_reported_cleanly() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    code, out, err, _ = _run(handler, ["adapters"])

    assert code == 1
    assert out == ""
    assert "failed:" in err
    assert "connection refused" in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    "env_name",
    ["OELALA_BASE_URL", "OELALA_API_BASE_URL"],
)
def test_base_url_env_with_path_prefix(
    env_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(env_name, "https://api.test.invalid/base/")

    code, out, err, requests = _run(
        lambda request: _json(ADAPTERS_PAYLOAD),
        ["adapters", "--json"],
    )

    assert code == 0
    assert err == ""
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.test.invalid/base/v2/adapters"


def test_base_url_flag_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OELALA_BASE_URL", "https://ignored.test.invalid")

    code, out, err, requests = _run(
        lambda request: _json(ADAPTERS_PAYLOAD),
        ["--base-url", "https://api.test.invalid/override", "adapters", "--json"],
    )

    assert code == 0
    assert err == ""
    assert str(requests[0].url) == (
        "https://api.test.invalid/override/v2/adapters"
    )


def test_primary_base_url_env_wins_over_mcp_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OELALA_BASE_URL", "https://primary.test.invalid")
    monkeypatch.setenv("OELALA_API_BASE_URL", "https://alias.test.invalid")

    code, _, err, requests = _run(
        lambda request: _json(ADAPTERS_PAYLOAD),
        ["adapters"],
    )

    assert code == 0
    assert err == ""
    assert str(requests[0].url) == "https://primary.test.invalid/v2/adapters"


@pytest.mark.parametrize(
    "value",
    [
        "",
        "not-a-url",
        "ftp://api.test.invalid",
        "https://user:pass@api.test.invalid",
        "https://api.test.invalid?x=1",
        "https://api.test.invalid#fragment",
        "https://[broken",
        "https://api.test.invalid:99999",
        "https://api.test.invalid:abc",
        "https://:8080",
    ],
)
def test_invalid_base_url_exits_2(value: str) -> None:
    code, out, err, requests = _run(
        lambda request: _json(ADAPTERS_PAYLOAD),
        ["--base-url", value, "adapters"],
    )

    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert requests == []


def test_invalid_timeout_env_exits_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OELALA_CLI_TIMEOUT_SECONDS", "soon")

    code, out, err, requests = _run(
        lambda request: _json(ADAPTERS_PAYLOAD),
        ["adapters"],
    )

    assert code == 2
    assert out == ""
    assert "OELALA_CLI_TIMEOUT_SECONDS" in err
    assert requests == []


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--cfg", "nan"],
        ["--cfg", "inf"],
        ["--duration=-inf"],
        ["--megapixels", "NaN"],
        ["--param", "cfg=NaN"],
        ["--param", "x=Infinity"],
        ["--param", "x=-Infinity"],
        ["--param", "x=1e999"],
        ["--param", 'loras=[{"name": "detail", "strength": NaN}]'],
        ["--param", 'nested={"values": [1, Infinity]}'],
    ],
)
def test_estimate_rejects_nonfinite_parameters(
    extra_args: List[str],
) -> None:
    code, out, err, requests = _run(
        lambda request: _json(ESTIMATE_PAYLOAD),
        [
            "estimate",
            "--operation",
            "generate",
            "--target-type",
            "image",
            *extra_args,
            "--json",
        ],
    )

    assert code == 2
    assert out == ""
    assert err.startswith("error:")
    assert "finite" in err
    assert requests == []


def test_cli_source_has_no_credentials_or_generation_calls() -> None:
    for path in sorted(CLI_PACKAGE.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert "/v2/generate" not in source, path
        assert "/webhooks" not in source, path
        assert "Authorization" not in source, path
        assert "X-API-Key" not in source, path


def test_skill_and_cli_docs_present_and_grounded() -> None:
    readme = SDK_CLI / "README.md"
    assert readme.is_file()
    assert SKILL_PATH.is_file()
    assert CHANGELOG_PATH.is_file()
    readme_text = readme.read_text(encoding="utf-8")
    skill_text = SKILL_PATH.read_text(encoding="utf-8")
    assert CHANGELOG_PATH.read_text(encoding="utf-8").strip()

    assert skill_text.startswith("---\n")
    frontmatter = skill_text.split("---", 2)[1]
    assert "name: oelala" in frontmatter
    assert "description:" in frontmatter
    for endpoint in (
        "/v2/adapters",
        "/v2/estimate",
        "/v2/catalog",
        "/v2/generate",
        "/llms.txt",
        "/openapi.json",
    ):
        assert endpoint in skill_text
    assert "Supabase JWT" in skill_text
    assert "X-API-Key" in skill_text
    assert "501" in skill_text
    assert "/v2/jobs" in skill_text
    mentioned_v2 = set(re.findall(r"/v2/[A-Za-z0-9_./{}-]+", skill_text))
    assert mentioned_v2 <= {
        "/v2/adapters",
        "/v2/estimate",
        "/v2/catalog",
        "/v2/generate",
        # Explicitly documented as non-existent; not offered as an endpoint.
        "/v2/jobs",
    }
    for expected in (
        "OELALA_BASE_URL",
        "OELALA_CLI_TIMEOUT_SECONDS",
        "python -m oelala_cli",
        "oelala adapters",
        "oelala estimate",
        "oelala catalog",
        "oelala docs",
    ):
        assert expected in readme_text
        assert expected in skill_text


def test_pyproject_declares_console_script() -> None:
    data = tomllib.loads((SDK_CLI / "pyproject.toml").read_text(encoding="utf-8"))

    assert data["project"]["name"] == "oelala-cli"
    assert data["project"]["version"] == CLI_VERSION
    assert data["project"]["scripts"]["oelala"] == "oelala_cli.cli:main"


def test_module_help_lists_subcommands() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SDK_CLI) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-m", "oelala_cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    for command in ("adapters", "estimate", "catalog", "docs"):
        assert command in completed.stdout

    version = subprocess.run(
        [sys.executable, "-m", "oelala_cli", "--version"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == f"oelala-cli {CLI_VERSION}"


def test_new_files_do_not_contain_private_addresses() -> None:
    private = re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|127\.0\.0\.1)\b"
    )
    files = [
        SDK_CLI / "README.md",
        SDK_CLI / "pyproject.toml",
        SKILL_PATH,
        CHANGELOG_PATH,
        Path(__file__),
        *sorted(CLI_PACKAGE.glob("*.py")),
    ]
    offenders = []
    for path in files:
        match = private.search(path.read_text(encoding="utf-8"))
        if match:
            offenders.append(f"{path}: {match.group(0)}")
    assert not offenders
