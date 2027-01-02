"""Cross-surface contract-parity tests for the agent-facing Oelala surfaces.

CI-safe: no network, database, ComfyUI or GPU. ``tests/test_api_contract_openapi.py``
pins the curated spec against the runtime; this module pins the *consumers* and
the docs against the same runtime truth:

* API path literals referenced by the Python SDK, JavaScript SDK, CLI and MCP
  server must resolve to a runtime OpenAPI path (``app.openapi()["paths"]``);
* every public V2 operation documented in ``sdk/openapi.json`` must be mentioned
  in ``GET /llms.txt`` and in ``docs/API_CONTRACT.md``;
* the curated spec and runtime must both carry the agent-facing V2 surface
  (generate/adapters/catalog/estimate), and every documented operation must
  resolve in the runtime.

Extraction is syntax-aware (Python ``ast`` and a small JS/TS string-literal
scanner) rather than line matching, and template interpolations are normalized
so f-strings/template literals compare equal to OpenAPI ``{param}`` paths.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "src" / "backend"
TESTS_DIR = Path(__file__).resolve().parent
for _path in (BACKEND_DIR, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Reuse the agent-facing V2 operation list from the curated-spec contract test
# instead of duplicating it here.
from test_api_contract_openapi import V2_OPERATIONS  # noqa: E402

SPEC_PATH = REPO_ROOT / "sdk" / "openapi.json"
CONTRACT_DOC_PATH = REPO_ROOT / "docs" / "API_CONTRACT.md"
HTTP_METHODS = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}

# Agent-facing surfaces and the files that build their requests.
SURFACE_GLOBS: dict[str, tuple[str, str]] = {
    "python-sdk": ("sdk/python/oelala", "*.py"),
    "javascript-sdk": ("sdk/javascript/src", "*.ts"),
    "cli": ("sdk/cli/oelala_cli", "*.py"),
    "mcp-server": ("mcp-server/oelala_mcp", "server.py"),
}

# Real runtime routes that FastAPI deliberately omits from its generated
# OpenAPI document. Keep this list minimal and commented: anything else that
# does not resolve to a runtime OpenAPI path is drift and must be fixed.
RUNTIME_PATH_ALLOWLIST: dict[str, str] = {
    # FastAPI's built-in schema route (app.openapi_url); served in app.routes
    # but not included in app.openapi()["paths"].
    "/openapi.json": "FastAPI built-in OpenAPI schema route",
}

# Intentional omissions from the public-V2 documentation checks. Key is
# (method, path) as it appears in sdk/openapi.json; value is the reason.
LLMS_TXT_OMISSIONS: dict[tuple[str, str], str] = {}
API_CONTRACT_OMISSIONS: dict[tuple[str, str], str] = {}


@dataclass(frozen=True)
class EndpointReference:
    surface: str
    source: str
    line: int
    path: str


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def _is_endpoint_path_literal(value: str) -> bool:
    """Return True when a string literal looks like a concrete API path.

    Trailing-slash prefixes (``"/v2/"``), glob patterns (``"/v2/*"``),
    protocol-relative URLs (``"//host"``) and sentence-like strings are not
    endpoint references and are ignored.
    """
    if len(value) < 2 or not value.startswith("/") or value.startswith("//"):
        return False
    if value.endswith("/") or "*" in value or any(ch.isspace() for ch in value):
        return False
    return True


def normalize_endpoint_path(path: str) -> str:
    """Normalize a client path reference or OpenAPI path for comparison.

    Drops query/fragment and collapses concrete path parameters (``{job_id}``)
    and template interpolations (``{}``) to the same placeholder.
    """
    path = path.split("?", 1)[0].split("#", 1)[0]
    return re.sub(r"\{[^{}/]+\}", "{}", path)


class _PythonPathLiteralVisitor(ast.NodeVisitor):
    """Collect endpoint-like string literals, skipping docstrings.

    F-strings are visited once as a whole so their literal fragments are not
    mistaken for standalone paths; interpolations become ``{}``.
    """

    def __init__(self) -> None:
        self._docstrings: set[int] = set()
        self.references: list[tuple[int, str]] = []

    def _mark_docstring(self, node: ast.AST) -> None:
        body = getattr(node, "body", [])
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            self._docstrings.add(id(body[0].value))

    def visit_Module(self, node: ast.Module) -> None:
        self._mark_docstring(node)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._mark_docstring(node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._mark_docstring(node)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                parts.append("{}")
                # Nested string literals inside the interpolation still count.
                self.visit(value)
        self._record("".join(parts), node.lineno)

    def visit_Constant(self, node: ast.Constant) -> None:
        if id(node) in self._docstrings:
            return
        if isinstance(node.value, str):
            self._record(node.value, node.lineno)

    def _record(self, value: str, line: int) -> None:
        if _is_endpoint_path_literal(value):
            self.references.append((line, value))


def extract_python_path_literals(source: str) -> list[tuple[int, str]]:
    """Return ``(line, path)`` endpoint literals found in Python source."""
    visitor = _PythonPathLiteralVisitor()
    visitor.visit(ast.parse(source))
    return visitor.references


_JS_QUOTES = "'\"`"


def _skip_js_string(source: str, index: int) -> int:
    """Return the index just after the JS string/template literal at ``index``."""
    quote = source[index]
    length = len(source)
    index += 1
    while index < length:
        char = source[index]
        if char == "\\":
            index += 2
            continue
        if (
            quote == "`"
            and char == "$"
            and index + 1 < length
            and source[index + 1] == "{"
        ):
            index = _skip_js_template_expression(source, index + 2)
            continue
        if char == quote:
            return index + 1
        index += 1
    return length


def _skip_js_template_expression(source: str, index: int) -> int:
    """Return the index just after the ``}`` closing a ``${...}`` expression."""
    depth = 1
    length = len(source)
    while index < length and depth:
        char = source[index]
        if char in _JS_QUOTES:
            index = _skip_js_string(source, index)
            continue
        if char == "/" and index + 1 < length:
            if source[index + 1] == "/":
                index += 2
                while index < length and source[index] not in "\r\n":
                    index += 1
                continue
            if source[index + 1] == "*":
                index += 2
                while index + 1 < length and not (
                    source[index] == "*" and source[index + 1] == "/"
                ):
                    index += 1
                index = min(index + 2, length)
                continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        index += 1
    return index


def _js_literal_value(raw: str) -> str:
    """Return a string literal's value with template interpolations as ``{}``."""
    quote = raw[0]
    inner = raw[1:-1] if len(raw) >= 2 and raw.endswith(quote) else raw[1:]
    if quote != "`":
        return inner
    parts: list[str] = []
    index = 0
    length = len(inner)
    while index < length:
        char = inner[index]
        if char == "\\" and index + 1 < length:
            parts.append(inner[index + 1])
            index += 2
            continue
        if char == "$" and index + 1 < length and inner[index + 1] == "{":
            parts.append("{}")
            index = _skip_js_template_expression(inner, index + 2)
            continue
        parts.append(char)
        index += 1
    return "".join(parts)


def extract_typescript_path_literals(source: str) -> list[tuple[int, str]]:
    """Return ``(line, path)`` endpoint literals found in JS/TS source.

    Line and block comments are skipped, single/double-quoted strings are read
    as-is, and template literals normalize ``${...}`` interpolations to ``{}``.
    Regex literals are not recognized; the scanned SDK sources contain none
    today.
    """
    references: list[tuple[int, str]] = []
    index = 0
    length = len(source)
    while index < length:
        char = source[index]
        if char == "/" and index + 1 < length:
            if source[index + 1] == "/":
                index += 2
                while index < length and source[index] not in "\r\n":
                    index += 1
                continue
            if source[index + 1] == "*":
                index += 2
                while index + 1 < length and not (
                    source[index] == "*" and source[index + 1] == "/"
                ):
                    index += 1
                index = min(index + 2, length)
                continue
        if char in _JS_QUOTES:
            start = index
            end = _skip_js_string(source, index)
            value = _js_literal_value(source[start:end])
            if _is_endpoint_path_literal(value):
                line = source.count("\n", 0, start) + 1
                references.append((line, value))
            index = end
            continue
        index += 1
    return references


def collect_endpoint_references(repo_root: Path = REPO_ROOT) -> list[EndpointReference]:
    """Collect endpoint path literals from every agent-facing surface."""
    references: list[EndpointReference] = []
    for surface, (directory, pattern) in SURFACE_GLOBS.items():
        for file_path in sorted((repo_root / directory).glob(pattern)):
            source = file_path.read_text(encoding="utf-8")
            if file_path.suffix == ".py":
                literals = extract_python_path_literals(source)
            else:
                literals = extract_typescript_path_literals(source)
            relative = file_path.relative_to(repo_root).as_posix()
            for line, path in literals:
                references.append(
                    EndpointReference(
                        surface=surface,
                        source=relative,
                        line=line,
                        path=normalize_endpoint_path(path),
                    )
                )
    return references


# ---------------------------------------------------------------------------
# Curated spec / runtime helpers and fixtures
# ---------------------------------------------------------------------------


def _iter_spec_operations(spec: dict):
    """Yield ``(method, path, operation)`` for every operation in the spec."""
    for path, path_item in spec["paths"].items():
        for method, operation in path_item.items():
            if str(method).lower() in HTTP_METHODS and isinstance(operation, dict):
                yield method.lower(), path, operation


def _public_v2_operations(spec: dict) -> list[tuple[str, str]]:
    """Documented ``/v2/`` operations with no effective security requirement."""
    global_security = spec.get("security") or []
    operations = []
    for method, path, operation in _iter_spec_operations(spec):
        if not path.startswith("/v2/"):
            continue
        security = operation.get("security", global_security)
        if not security:
            operations.append((method, path))
    return sorted(operations, key=lambda item: (item[1], item[0]))


def _mentions_operation(text: str, method: str, path: str) -> bool:
    """Return True when docs mention ``METHOD /path`` (line-wrap tolerant).

    The negative lookahead keeps a longer path sharing the prefix (for example
    ``GET /v2/adapters/{id}``) from satisfying the plain operation.
    """
    normalized = " ".join(text.split())
    pattern = re.escape(f"{method.upper()} {path}") + r"(?![\w{/-])"
    return re.search(pattern, normalized) is not None


@pytest.fixture(scope="module")
def spec() -> dict:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def backend_app():
    import app as backend

    return backend.app


@pytest.fixture(scope="module")
def runtime_paths(backend_app) -> dict:
    """Effective FastAPI routes as OpenAPI paths (flattens included routers)."""
    return backend_app.openapi()["paths"]


@pytest.fixture(scope="module")
def runtime_route_paths(backend_app) -> set[str]:
    return {getattr(route, "path", None) for route in backend_app.routes}


@pytest.fixture(scope="module")
def llms_txt_text() -> str:
    from llms_api import LLMS_TXT

    return LLMS_TXT


@pytest.fixture(scope="module")
def contract_doc_text() -> str:
    return CONTRACT_DOC_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def endpoint_references() -> list[EndpointReference]:
    return collect_endpoint_references()


@pytest.fixture(scope="module")
def public_v2_operations(spec) -> list[tuple[str, str]]:
    return _public_v2_operations(spec)


# ---------------------------------------------------------------------------
# 1. Client endpoint references exist in the runtime
# ---------------------------------------------------------------------------


def test_every_surface_yields_endpoint_references(endpoint_references):
    """Guard against extraction silently breaking and passing vacuously."""
    surfaces = {reference.surface for reference in endpoint_references}
    assert surfaces == set(SURFACE_GLOBS), (
        "Endpoint extraction found no references for surface(s): "
        f"{sorted(set(SURFACE_GLOBS) - surfaces)}"
    )


def test_extraction_covers_known_surface_references(endpoint_references):
    """Pin representative literal and template references per surface."""
    by_surface: dict[str, set[str]] = {}
    for reference in endpoint_references:
        by_surface.setdefault(reference.surface, set()).add(reference.path)

    assert "/v2/generate" in by_surface["python-sdk"]
    assert "/api/v1/jobs/{}" in by_surface["python-sdk"]
    assert "/v2/generate" in by_surface["javascript-sdk"]
    assert "/api/v1/jobs/{}/download" in by_surface["javascript-sdk"]
    assert "/v2/catalog" in by_surface["cli"]
    assert "/v2/estimate" in by_surface["mcp-server"]


def test_client_endpoint_references_resolve_to_runtime_paths(
    endpoint_references, runtime_paths
):
    runtime_templates = {normalize_endpoint_path(path) for path in runtime_paths}
    unresolved = [
        f"{reference.surface} {reference.source}:{reference.line} "
        f"references {reference.path!r}"
        for reference in endpoint_references
        if reference.path not in runtime_templates
        and reference.path not in RUNTIME_PATH_ALLOWLIST
    ]
    assert not unresolved, (
        "Agent-facing surface(s) reference API paths that do not resolve to a "
        "runtime OpenAPI path:\n  " + "\n  ".join(unresolved)
    )


def test_runtime_path_allowlist_entries_are_real_runtime_routes(
    runtime_paths, runtime_route_paths
):
    openapi_paths = {normalize_endpoint_path(path) for path in runtime_paths}
    for path, reason in RUNTIME_PATH_ALLOWLIST.items():
        assert reason.strip(), f"Allowlist entry {path!r} needs a documented reason"
        assert path not in openapi_paths, (
            f"{path!r} is in the runtime OpenAPI paths and no longer needs an "
            "allowlist entry"
        )
        assert path in runtime_route_paths, (
            f"Allowlisted path {path!r} is not a real runtime route either; "
            "remove it from the allowlist or fix the reference"
        )


def test_runtime_path_allowlist_entries_are_actually_referenced(endpoint_references):
    referenced = {reference.path for reference in endpoint_references}
    unused = sorted(set(RUNTIME_PATH_ALLOWLIST) - referenced)
    assert not unused, (
        "Stale allowlist entry/entries no longer referenced by any surface: "
        f"{unused}"
    )


# ---------------------------------------------------------------------------
# 2. Public V2 surface is documented
# ---------------------------------------------------------------------------


def _assert_public_v2_operations_documented(
    document: str,
    text: str,
    omissions: dict[tuple[str, str], str],
    public_v2_operations: list[tuple[str, str]],
) -> None:
    assert public_v2_operations, "Curated spec documents no public V2 operations"
    missing = [
        f"{method.upper()} {path}"
        for method, path in public_v2_operations
        if (method, path) not in omissions
        and not _mentions_operation(text, method, path)
    ]
    assert not missing, (
        f"{document} does not mention public V2 operation(s) {missing}; "
        "document them or add an explicit, commented omission with a reason."
    )


def test_llms_txt_documents_every_public_v2_operation(
    llms_txt_text, public_v2_operations
):
    _assert_public_v2_operations_documented(
        "GET /llms.txt (src/backend/llms_api.py)",
        llms_txt_text,
        LLMS_TXT_OMISSIONS,
        public_v2_operations,
    )


def test_api_contract_doc_documents_every_public_v2_operation(
    contract_doc_text, public_v2_operations
):
    _assert_public_v2_operations_documented(
        "docs/API_CONTRACT.md",
        contract_doc_text,
        API_CONTRACT_OMISSIONS,
        public_v2_operations,
    )


@pytest.mark.parametrize(
    "omissions",
    [LLMS_TXT_OMISSIONS, API_CONTRACT_OMISSIONS],
    ids=["llms-txt", "api-contract"],
)
def test_documentation_omission_allowlists_are_minimal(
    omissions, public_v2_operations
):
    stale = sorted(set(omissions) - set(public_v2_operations))
    assert not stale, (
        "Omission allowlist entries are not public V2 operations in the curated "
        f"spec: {stale}"
    )
    for operation, reason in omissions.items():
        assert isinstance(reason, str) and reason.strip(), (
            f"Omission allowlist entry {operation!r} needs a documented reason"
        )


# ---------------------------------------------------------------------------
# 3. Curated spec <-> runtime for the agent-facing V2 surface
# ---------------------------------------------------------------------------


def test_curated_spec_includes_agent_facing_v2_surface(spec):
    for method, path in V2_OPERATIONS:
        path_item = spec["paths"].get(path)
        assert path_item is not None, f"Curated spec is missing path {path}"
        assert method in path_item, (
            f"Curated spec is missing operation {method.upper()} {path}"
        )


def test_agent_facing_v2_surface_resolves_in_runtime(runtime_paths):
    for method, path in V2_OPERATIONS:
        assert path in runtime_paths, (
            f"Agent-facing V2 path {path} is missing from the runtime OpenAPI paths"
        )
        assert method in runtime_paths[path], (
            f"Agent-facing V2 operation {method.upper()} {path} is missing from "
            "the runtime"
        )


def test_every_documented_operation_resolves_in_runtime(spec, runtime_paths):
    missing = [
        f"{method.upper()} {path}"
        for method, path, _operation in _iter_spec_operations(spec)
        if path not in runtime_paths or method not in runtime_paths[path]
    ]
    assert not missing, (
        "Curated spec documents operation(s) that do not resolve in the runtime: "
        + ", ".join(missing)
    )


# ---------------------------------------------------------------------------
# Extraction helper unit tests
# ---------------------------------------------------------------------------


def test_python_extraction_handles_fstrings_docstrings_and_prefixes():
    source = "\n".join(
        [
            '"""Module docstring mentions /v2/missing."""',
            'PREFIX = "/v2/"',
            "",
            "def fetch(client, job_id):",
            '    """Docstring mentions /v2/also-missing."""',
            "    # Comment mentions /v2/commented-out.",
            '    client.get("/v2/adapters")',
            '    client.get(f"/api/v1/jobs/{job_id}")',
            '    client.get(f"/api/v1/jobs/{job_id}/download")',
            '    client.get("/health/deep")',
            '    return "not a path"',
        ]
    )
    assert extract_python_path_literals(source) == [
        (7, "/v2/adapters"),
        (8, "/api/v1/jobs/{}"),
        (9, "/api/v1/jobs/{}/download"),
        (10, "/health/deep"),
    ]


def test_python_extraction_ignores_class_docstrings_and_globs():
    source = "\n".join(
        [
            "class Client:",
            '    """Class docstring mentions /v2/missing."""',
            '    PATTERNS = ("/v2/*", "//host/path")',
            '    PATH = "/v2/catalog"',
        ]
    )
    assert extract_python_path_literals(source) == [(4, "/v2/catalog")]


def test_typescript_extraction_skips_comments_and_normalizes_templates():
    source = "\n".join(
        [
            "// GET /v2/commented-out",
            "/* block comment with /v2/also-missing */",
            'const a = "/v2/adapters";',
            "const b = `/api/v1/jobs/${jobId}/download`;",
            'const c = "/health/deep";',
            "const url = 'https://api.example.test/v2/generate';",
            'const prefix = "/v2/";',
            '// example: app.post("/webhook", ...)',
        ]
    )
    assert extract_typescript_path_literals(source) == [
        (3, "/v2/adapters"),
        (4, "/api/v1/jobs/{}/download"),
        (5, "/health/deep"),
    ]


def test_typescript_extraction_handles_escaped_quotes():
    source = (
        'const escaped = "value with \\"quote\\" and /v2/adapters";\n'
        'const next = "/v2/estimate";\n'
    )
    assert extract_typescript_path_literals(source) == [(2, "/v2/estimate")]


def test_normalize_endpoint_path_collapses_parameters_and_drops_query():
    assert normalize_endpoint_path("/api/v1/jobs/{job_id}") == "/api/v1/jobs/{}"
    assert normalize_endpoint_path("/api/v1/jobs/{}") == "/api/v1/jobs/{}"
    assert normalize_endpoint_path("/v2/catalog?family=ltx#top") == "/v2/catalog"
    assert normalize_endpoint_path("/v2/adapters") == "/v2/adapters"


def test_mentions_operation_is_line_wrap_tolerant():
    assert _mentions_operation("see `GET\n  /v2/adapters` here", "get", "/v2/adapters")
    assert not _mentions_operation("GET /v2/adapters", "post", "/v2/adapters")


def test_mentions_operation_rejects_longer_path_with_same_prefix():
    assert not _mentions_operation(
        "see `GET /v2/adapters/{id}`", "get", "/v2/adapters"
    )
    assert not _mentions_operation(
        "see `GET /v2/adapters/extra`", "get", "/v2/adapters"
    )
    assert _mentions_operation("`GET /v2/adapters` — list", "get", "/v2/adapters")
