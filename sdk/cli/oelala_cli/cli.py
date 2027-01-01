"""Command-line interface for read-only Oelala API discovery."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any, Dict, Mapping, Optional, Sequence, TextIO, Tuple

import httpx

from ._version import __version__
from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SECONDS,
    ApiError,
    InvalidBaseUrlError,
    OelalaCliError,
    ReadOnlyApiClient,
    UsageError,
    normalize_base_url,
)
from .formatting import (
    dumps_json,
    render_adapters,
    render_catalog,
    render_estimate,
    render_openapi_summary,
    summarize_openapi,
)

BASE_URL_ENV_VARS = ("OELALA_BASE_URL", "OELALA_API_BASE_URL")
TIMEOUT_ENV_VAR = "OELALA_CLI_TIMEOUT_SECONDS"

OPERATIONS = (
    "generate",
    "transform",
    "edit",
    "upscale",
    "interpolate",
    "swap",
    "caption",
    "lipsync",
    "inpaint",
)
TARGET_TYPES = ("image", "video", "audio", "text")
CATALOG_ROLES = ("all", "adapters", "loras", "inventory")

ESTIMATE_OPTION_FIELDS = (
    "prompt",
    "negative_prompt",
    "width",
    "height",
    "steps",
    "cfg",
    "seed",
    "frames",
    "fps",
    "resolution",
    "aspect_ratio",
    "duration",
    "megapixels",
    "model_variant",
    "quality_mode",
    "adapter_hint",
    "lightning",
)

_PARAM_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a number, got {value!r}"
        ) from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {value!r}")
    return parsed


def _add_common_options(
    parser: argparse.ArgumentParser,
    *,
    for_subcommand: bool = False,
) -> None:
    """Add options accepted both before and after the subcommand.

    Subcommands use ``argparse.SUPPRESS`` defaults so an option given before the
    subcommand is not reset when it is omitted after the subcommand.
    """
    default = argparse.SUPPRESS if for_subcommand else False
    parser.add_argument(
        "--json",
        action="store_true",
        default=default,
        help="Print machine-readable JSON on stdout.",
    )
    parser.add_argument(
        "--base-url",
        metavar="URL",
        default=argparse.SUPPRESS if for_subcommand else None,
        help=(
            "API base URL (env: OELALA_BASE_URL or OELALA_API_BASE_URL; "
            f"default: {DEFAULT_BASE_URL})."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        metavar="SECONDS",
        default=argparse.SUPPRESS if for_subcommand else None,
        help=(
            f"Per-request timeout in seconds (env: {TIMEOUT_ENV_VAR}; "
            f"default: {DEFAULT_TIMEOUT_SECONDS:g})."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the read-only CLI."""
    parser = argparse.ArgumentParser(
        prog="oelala",
        description=(
            "Read-only Oelala API discovery: list adapters, estimate credit cost, "
            "read the model catalog, llms.txt and an OpenAPI summary. No credentials "
            "are read or sent and no generation or write operation is available."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"oelala-cli {__version__}",
    )
    _add_common_options(parser)
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="COMMAND",
    )

    adapters = subparsers.add_parser(
        "adapters",
        help="List registered adapters and their constraints.",
    )
    _add_common_options(adapters, for_subcommand=True)

    estimate = subparsers.add_parser(
        "estimate",
        help="Estimate credit cost without executing the request.",
    )
    _add_common_options(estimate, for_subcommand=True)
    estimate.add_argument(
        "--operation",
        required=True,
        choices=OPERATIONS,
        help="Generation operation (V2 enum).",
    )
    estimate.add_argument(
        "--target-type",
        required=True,
        choices=TARGET_TYPES,
        help="Target media type (V2 enum).",
    )
    estimate.add_argument("--prompt", help="Text prompt.")
    estimate.add_argument(
        "--negative-prompt",
        dest="negative_prompt",
        help="Negative prompt.",
    )
    estimate.add_argument("--width", type=int, help="Output width in pixels.")
    estimate.add_argument("--height", type=int, help="Output height in pixels.")
    estimate.add_argument("--steps", type=int, help="Sampling steps.")
    estimate.add_argument("--cfg", type=float, help="Classifier-free guidance scale.")
    estimate.add_argument("--seed", type=int, help="Seed (-1 for random).")
    estimate.add_argument("--frames", type=int, help="Number of video frames.")
    estimate.add_argument("--fps", type=int, help="Video frames per second.")
    estimate.add_argument("--resolution", help="Resolution preset.")
    estimate.add_argument("--aspect-ratio", dest="aspect_ratio", help="Aspect ratio.")
    estimate.add_argument("--duration", type=float, help="Audio duration in seconds.")
    estimate.add_argument("--megapixels", type=float, help="Target megapixels.")
    estimate.add_argument("--model-variant", dest="model_variant", help="Model variant.")
    estimate.add_argument("--quality-mode", dest="quality_mode", help="Quality mode.")
    estimate.add_argument(
        "--adapter-hint",
        dest="adapter_hint",
        help="Force a specific adapter by name.",
    )
    estimate.add_argument(
        "--lightning",
        action="store_true",
        default=None,
        help="Request low-step/lightning mode.",
    )
    estimate.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Additional GenerationRequest field; VALUE is parsed as JSON when "
            "valid, otherwise passed as a string. Repeatable."
        ),
    )

    catalog = subparsers.add_parser(
        "catalog",
        help="Read the public catalog (falls back to /v2/adapters on HTTP 404).",
    )
    _add_common_options(catalog, for_subcommand=True)
    catalog.add_argument(
        "--family",
        help="Optional model-family filter (server-side on /v2/catalog).",
    )
    catalog.add_argument(
        "--role",
        choices=CATALOG_ROLES,
        help="Optional catalog section selector.",
    )

    docs = subparsers.add_parser(
        "docs",
        help="Print /llms.txt or a compact OpenAPI summary.",
    )
    _add_common_options(docs, for_subcommand=True)
    docs.add_argument(
        "--openapi",
        action="store_true",
        help="Summarize /openapi.json instead of printing /llms.txt.",
    )
    return parser


def _resolve_base_url(
    cli_value: Optional[str],
    environ: Mapping[str, str],
) -> str:
    if cli_value is not None:
        return normalize_base_url(cli_value)
    for name in BASE_URL_ENV_VARS:
        value = environ.get(name, "").strip()
        if value:
            return normalize_base_url(value)
    return normalize_base_url(DEFAULT_BASE_URL)


def _validate_timeout(value: float, source: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise UsageError(f"{source} must be a positive number, got {value!r}")
    return value


def _resolve_timeout(
    cli_value: Optional[float],
    environ: Mapping[str, str],
) -> float:
    if cli_value is not None:
        return _validate_timeout(cli_value, "--timeout")
    raw = environ.get(TIMEOUT_ENV_VAR, "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError as exc:
            raise UsageError(
                f"{TIMEOUT_ENV_VAR} must be a positive number, got {raw!r}"
            ) from exc
        return _validate_timeout(value, TIMEOUT_ENV_VAR)
    return DEFAULT_TIMEOUT_SECONDS


def _parse_param(raw: str) -> Tuple[str, Any]:
    if "=" not in raw:
        raise UsageError(f"--param expects KEY=VALUE, got {raw!r}")
    key, raw_value = raw.split("=", 1)
    key = key.strip().replace("-", "_")
    if not _PARAM_KEY.fullmatch(key):
        raise UsageError(f"--param has an invalid key: {key!r}")
    value_text = raw_value.strip()
    try:
        value = json.loads(value_text)
    except json.JSONDecodeError:
        value = raw_value
    return key, value


def _build_estimate_request(args: argparse.Namespace) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "operation": args.operation,
        "target_type": args.target_type,
    }
    for field in ESTIMATE_OPTION_FIELDS:
        value = getattr(args, field)
        if value is not None:
            payload[field] = value
    seen = set()
    for raw in args.param:
        key, value = _parse_param(raw)
        if key in seen:
            raise UsageError(f"--param repeats key {key!r}")
        seen.add(key)
        if key in payload:
            raise UsageError(
                f"--param {key!r} duplicates a parameter already set by a flag"
            )
        payload[key] = value
    try:
        json.dumps(payload, allow_nan=False)
    except ValueError as exc:
        raise UsageError(
            "estimate parameters must contain only finite JSON numbers"
        ) from exc
    return payload


def _emit(
    stdout: TextIO,
    args: argparse.Namespace,
    payload: Any,
    rendered: str,
) -> None:
    if args.json:
        print(dumps_json(payload), file=stdout)
        return
    end = "" if rendered.endswith("\n") else "\n"
    print(rendered, end=end, file=stdout)


def _dispatch(
    args: argparse.Namespace,
    client: ReadOnlyApiClient,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    if args.command == "adapters":
        payload = client.get_adapters()
        _emit(stdout, args, payload, render_adapters(payload))
        return 0
    if args.command == "estimate":
        request = _build_estimate_request(args)
        payload = client.estimate(request)
        _emit(stdout, args, payload, render_estimate(payload))
        return 0
    if args.command == "catalog":
        try:
            payload = client.get_catalog(family=args.family, role=args.role)
            rendered = render_catalog(payload)
        except ApiError as exc:
            if exc.status_code != 404:
                raise
            print(
                "warning: GET /v2/catalog returned HTTP 404; falling back to "
                "GET /v2/adapters.",
                file=stderr,
            )
            if args.family or args.role:
                print(
                    "warning: --family/--role filters are not applied to the "
                    "/v2/adapters fallback.",
                    file=stderr,
                )
            payload = client.get_adapters()
            rendered = render_adapters(payload)
        _emit(stdout, args, payload, rendered)
        return 0
    if args.command == "docs":
        if args.openapi:
            document = client.get_openapi()
            summary = summarize_openapi(document)
            _emit(stdout, args, summary, render_openapi_summary(summary))
        else:
            text = client.get_llms_txt()
            if args.json:
                print(
                    dumps_json({"source": "/llms.txt", "content": text}),
                    file=stdout,
                )
            else:
                print(text if text.endswith("\n") else text + "\n", end="", file=stdout)
        return 0
    raise UsageError(f"unknown command: {args.command}")


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    transport: Optional[httpx.BaseTransport] = None,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    """Run the CLI and return the process exit code."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        base_url = _resolve_base_url(args.base_url, os.environ)
        timeout = _resolve_timeout(args.timeout, os.environ)
    except (InvalidBaseUrlError, UsageError) as exc:
        print(f"error: {exc}", file=err)
        return 2
    try:
        with ReadOnlyApiClient(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
        ) as client:
            return _dispatch(args, client, out, err)
    except UsageError as exc:
        print(f"error: {exc}", file=err)
        return 2
    except ApiError as exc:
        print(f"error: {exc}", file=err)
        return 1
    except OelalaCliError as exc:
        print(f"error: {exc}", file=err)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
