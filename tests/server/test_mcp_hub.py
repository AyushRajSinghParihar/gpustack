"""The aggregate hub: namespacing, catalog discovery and call routing.

The handlers read the caller from a ContextVar the transport sets; the tests
set it directly and mock the catalog so the aggregation rules are exercised
without a network or a database. External providers are never proxied by the
hub process: the gateway router rewrites their calls to the provider route.
The built-in assistant is executed in-process because its catalog slug is not
a valid public server slug, so the router leaves it on the hub. The hub is
stateless and serves POST only: a non-POST request is refused before the
transport, and a client-supplied session id is dropped.
"""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.routing import Route

from gpustack.api.exceptions import ForbiddenException, register_handlers
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.mcp_servers import McpServerStateEnum
from gpustack.server import mcp_hub
from gpustack.server.mcp_client import McpClientError


def _server(
    slug,
    builtin=False,
    session_required=False,
    state=McpServerStateEnum.ENABLED,
):
    return SimpleNamespace(
        id=1,
        slug=slug,
        builtin=builtin,
        session_required=session_required,
        state=state,
        owner_principal_id=1,
        endpoint_url="https://mcp.example.com/mcp",
        transport=SimpleNamespace(value="streamable_http"),
    )


def _hub():
    cfg = SimpleNamespace(
        get_trusted_hosts=lambda: ["*"],
        server_external_url=None,
        enable_cors=False,
        allow_origins=None,
    )
    return mcp_hub.McpHub(cfg)


def _scope(method="POST", headers=None):
    base = [
        (b"host", b"localhost"),
        (b"accept", b"application/json, text/event-stream"),
        (b"content-type", b"application/json"),
    ]
    if headers:
        base.extend(headers)
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": "/mcp-hub",
        "raw_path": b"/mcp-hub",
        "query_string": b"",
        "root_path": "",
        "headers": base,
        "client": ("127.0.0.1", 1),
        "server": ("localhost", 80),
    }


def _auth(monkeypatch, api_key=None):
    async def _current_user(request, **kwargs):
        if api_key is not None:
            request.state.api_key = api_key
        return object()

    monkeypatch.setattr(mcp_hub, "get_current_user", _current_user)
    monkeypatch.setattr(mcp_hub, "_system_route_access", AsyncMock())
    monkeypatch.setattr(mcp_hub, "mcp_scope", lambda request, user: None)
    monkeypatch.setattr(
        mcp_hub, "get_tenant_context", AsyncMock(return_value=SimpleNamespace())
    )


async def _receive(body=b""):
    return {"type": "http.request", "body": body, "more_body": False}


def _collector():
    sent = []

    async def send(message):
        sent.append(message)

    return sent, send


def _response(sent):
    start = next(
        message for message in sent if message["type"] == "http.response.start"
    )
    body = b"".join(
        message.get("body", b"")
        for message in sent
        if message["type"] == "http.response.body"
    )
    return start["status"], start.get("headers", []), body


@asynccontextmanager
async def _fake_session():
    yield SimpleNamespace()


@pytest.fixture
def no_db(monkeypatch):
    """Replace the session factory so handlers open a no-op session."""
    monkeypatch.setattr("gpustack.server.db.async_session", lambda: _fake_session())


def test_split_tool_name():
    assert mcp_hub._split_tool_name("context7___resolve-library-id") == (
        "context7",
        "resolve-library-id",
    )
    # A tool name may itself contain underscores; only the first triple splits.
    assert mcp_hub._split_tool_name("gpustack_helper___get_model_config") == (
        "gpustack_helper",
        "get_model_config",
    )
    assert mcp_hub._split_tool_name("no_namespace") == (None, "no_namespace")


@pytest.mark.asyncio
async def test_discovery_refuses_while_the_gateway_is_disabled(monkeypatch):
    """The route is not mounted in that mode; a direct call still answers
    with the reason instead of listing tools nothing can reach."""
    monkeypatch.setattr(
        mcp_hub,
        "get_global_config",
        lambda: SimpleNamespace(gateway_mode=GatewayModeEnum.disabled),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        with pytest.raises(McpClientError, match="gateway_mode is disabled"):
            await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_list_tools_namespaces_builtin_and_catalog(monkeypatch, no_db):
    builtin = _server("gpustack_helper", True)
    external = _server("context7")
    monkeypatch.setattr(
        mcp_hub, "_callable_servers", AsyncMock(return_value=[builtin, external])
    )
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._builtin_discover",
        AsyncMock(
            return_value=[
                SimpleNamespace(name="search_docs", description="d", input_schema={})
            ]
        ),
    )
    # The governed catalog contributes the hub-enabled provider's tools.
    tool = SimpleNamespace(name="resolve-library-id", description="d", input_schema={})
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[(tool, external)]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    names = {t.name for t in result.tools}
    assert names == {"context7___resolve-library-id", "gpustack_helper___search_docs"}


@pytest.mark.asyncio
async def test_list_tools_omits_a_builtin_server_that_is_not_enabled(
    monkeypatch, no_db
):
    """The built-in assistant follows the same server-level opt-in as an
    external provider: its code-defined tools are not listed while the spec
    says the server is direct or disabled."""
    builtin = _server("gpustack_helper", True, state=McpServerStateEnum.DIRECT)
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[builtin]))
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._builtin_discover",
        AsyncMock(
            return_value=[
                SimpleNamespace(name="search_docs", description="d", input_schema={})
            ]
        ),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    assert result.tools == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", [McpServerStateEnum.DIRECT, McpServerStateEnum.DISABLED]
)
async def test_list_tools_excludes_direct_and_disabled_servers(
    monkeypatch, no_db, state
):
    """Only the ``enabled`` spec state is aggregated. A direct server is
    served on its own path and a disabled one nowhere, so neither may appear
    in the hub's flat catalog."""
    external = _server("context7", state=state)
    monkeypatch.setattr(
        mcp_hub, "_callable_servers", AsyncMock(return_value=[external])
    )
    tool = SimpleNamespace(name="resolve-library-id", description="d", input_schema={})
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[(tool, external)]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    assert result.tools == []


@pytest.mark.asyncio
async def test_list_tools_excludes_a_session_bound_provider(monkeypatch, no_db):
    """A session-bound upstream cannot be aggregated: the stateless hub would
    send calls without the session the upstream requires."""
    external = _server("context7", session_required=True)
    monkeypatch.setattr(
        mcp_hub, "_callable_servers", AsyncMock(return_value=[external])
    )
    tool = SimpleNamespace(name="resolve-library-id", description="d", input_schema={})
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[(tool, external)]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    assert result.tools == []


@pytest.mark.asyncio
async def test_list_tools_carries_a_private_cache_hint(monkeypatch, no_db):
    """The transport serializes with exclude_unset=True, so the hint must be
    set on the model explicitly to reach the wire."""
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)

    wire = result.model_dump(mode="json", by_alias=True, exclude_unset=True)
    assert wire["cacheScope"] == "private"
    assert wire["ttlMs"] == mcp_hub.HUB_TOOLS_CACHE_TTL_MS
    assert wire["ttlMs"] > 0


@pytest.mark.asyncio
async def test_call_tool_routes_builtin_in_process(monkeypatch):
    server = _server("gpustack_helper", builtin=True)
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    builtin = AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]})
    monkeypatch.setattr("gpustack.routes.mcp_servers._builtin_call", builtin)
    request = SimpleNamespace()
    token = mcp_hub._caller.set((request, SimpleNamespace()))
    try:
        params = SimpleNamespace(
            name="gpustack_helper___search_docs", arguments={"q": "x"}
        )
        result = await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)
    builtin.assert_awaited_once()
    assert result.content[0].text == "ok"


@pytest.mark.asyncio
async def test_call_tool_refuses_a_session_bound_provider(monkeypatch):
    server = _server("context7", session_required=True)
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        mcp_hub, "_direct_connect_path", AsyncMock(return_value="/mcp/org-a/context7")
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name="context7___resolve-library-id", arguments={})
        with pytest.raises(McpClientError, match="requires a session"):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_call_tool_does_not_proxy_external_providers(monkeypatch):
    """The gateway router owns external provider calls. If one reaches the
    hub anyway, the hub refuses rather than becoming a second forwarding path
    that bypasses the edge policy."""
    server = _server("context7")
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        mcp_hub, "_direct_connect_path", AsyncMock(return_value="/mcp/org-a/context7")
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name="context7___resolve-library-id", arguments={})
        with pytest.raises(McpClientError, match="routed by the gateway"):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_direct_connect_path_uses_the_owner_name(monkeypatch, no_db):
    from gpustack.schemas.principals import Principal

    server = _server("context7")
    server.owner_principal_id = 42
    monkeypatch.setattr(
        Principal,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(name="org-a")),
    )
    assert await mcp_hub._direct_connect_path(server) == "/mcp/org-a/context7"


@pytest.mark.asyncio
async def test_direct_connect_path_for_builtin_is_the_hub():
    server = _server("gpustack-helper", builtin=True)
    assert await mcp_hub._direct_connect_path(server) == "/mcp"


@pytest.mark.asyncio
async def test_call_tool_rejects_an_unknown_provider(monkeypatch):
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[]))
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name="ghost___tool", arguments={})
        with pytest.raises(McpClientError):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_a_non_post_request_is_refused_with_405(monkeypatch):
    """The hub has no GET stream or DELETE session. Answering 405 keeps it
    stateless instead of opening an SSE stream the caller could hold open."""
    hub = _hub()
    _auth(monkeypatch)
    sent, send = _collector()

    await hub(_scope(method="GET"), _receive, send)

    status, headers, body = _response(sent)
    assert status == 405
    assert (b"allow", b"POST") in headers
    assert json.loads(body) == {
        "error": "method not allowed",
        "allowed_methods": ["POST"],
        "received": "GET",
    }


@pytest.mark.asyncio
async def test_options_is_refused_like_any_other_non_post(monkeypatch):
    """CORS preflight is answered by the app's CORSMiddleware when CORS is
    enabled; a bare OPTIONS reaching the hub is still not an MCP method."""
    hub = _hub()
    _auth(monkeypatch)
    sent, send = _collector()

    await hub(_scope(method="OPTIONS"), _receive, send)

    status, _, body = _response(sent)
    assert status == 405
    assert json.loads(body)["received"] == "OPTIONS"


def test_cors_preflight_is_answered_before_the_hub(config):
    """With CORS enabled the app's middleware answers the preflight, so the
    hub never sees OPTIONS and never has to implement CORS itself."""
    from gpustack.server import app as server_app

    origin = "https://client.example.com"
    cfg = config.model_copy(
        update={
            "gateway_mode": GatewayModeEnum.auto,
            "enable_cors": True,
            "allow_origins": [origin],
        }
    )
    with (
        patch.object(server_app, "patch_docs"),
        patch.object(server_app, "_load_extension_plugins"),
    ):
        app = server_app.create_app(cfg)

    response = TestClient(app).options(
        "/mcp-hub",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


@pytest.mark.asyncio
async def test_authentication_runs_before_the_method_check(monkeypatch):
    """A caller the gateway would have refused still gets the authentication
    failure, not a 405 that reveals the endpoint's method contract."""
    hub = _hub()
    monkeypatch.setattr(
        mcp_hub, "get_current_user", AsyncMock(side_effect=RuntimeError("401"))
    )
    sent, send = _collector()

    with pytest.raises(RuntimeError, match="401"):
        await hub(_scope(method="GET"), _receive, send)

    assert sent == []


@pytest.mark.asyncio
async def test_a_client_session_id_is_dropped_before_the_transport(monkeypatch):
    """The hub is stateless, so a client-supplied session id names nothing and
    must not reach the transport."""
    hub = _hub()
    _auth(monkeypatch)
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()
    scope = _scope(headers=[(b"mcp-session-id", b"not-a-session")])

    await hub(scope, _receive, send)

    passed_scope = hub.session_manager.handle_request.await_args.args[0]
    assert b"mcp-session-id" not in {name for name, _ in passed_scope["headers"]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method",
    ["initialize", "server/discover", "tools/list", "tools/call", "ping"],
)
async def test_allowed_request_methods_reach_the_transport(monkeypatch, method):
    """The allowlist is the gateway MCP gate's old one. Everything on it
    reaches the transport; the transport owns the JSON-RPC response."""
    hub = _hub()
    _auth(monkeypatch)
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method}).encode()

    await hub(_scope(), lambda: _receive(body), send)

    hub.session_manager.handle_request.assert_awaited_once()
    assert sent == []


@pytest.mark.asyncio
async def test_a_notification_reaches_the_transport(monkeypatch):
    """``notifications/initialized`` is fire-and-forget and has no id. It is
    not on the request allowlist, but refusing it would break the handshake."""
    hub = _hub()
    _auth(monkeypatch)
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()
    body = json.dumps(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    ).encode()

    await hub(_scope(), lambda: _receive(body), send)

    hub.session_manager.handle_request.assert_awaited_once()
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method",
    ["resources/list", "resources/read", "prompts/list", "prompts/get"],
)
async def test_resources_and_prompts_are_refused(monkeypatch, method):
    """The hub only aggregates tools. A resource or prompt request gets the
    gateway's old 403 + JSON-RPC Method-not-found contract, with the denied
    method and the allowlist in the message."""
    hub = _hub()
    _auth(monkeypatch)
    sent, send = _collector()
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method}).encode()

    await hub(_scope(), lambda: _receive(body), send)

    status, _, response_body = _response(sent)
    assert status == 403
    payload = json.loads(response_body)
    assert payload["id"] is None
    assert payload["error"]["code"] == -32601
    assert f'method "{method}"' in payload["error"]["message"]
    for allowed in mcp_hub._ALLOWED_JSONRPC_METHODS:
        assert allowed in payload["error"]["message"]


@pytest.mark.asyncio
async def test_a_model_restricted_api_key_is_denied(monkeypatch):
    """A key narrowed to specific models can never satisfy the restriction on
    MCP, so the hub refuses it before the scope check."""
    hub = _hub()
    _auth(
        monkeypatch,
        api_key=SimpleNamespace(allowed_model_names=["other/model"]),
    )
    sent, send = _collector()

    with pytest.raises(ForbiddenException) as raised:
        await hub(_scope(), _receive, send)

    assert raised.value.status_code == 403
    assert raised.value.message == "Not allowed to access the MCP hub"
    assert sent == []


def test_a_model_restricted_api_key_gets_the_old_403_body(monkeypatch):
    """The rendered body is the one /token-auth's hub branch used to return."""
    hub = _hub()
    _auth(
        monkeypatch,
        api_key=SimpleNamespace(allowed_model_names=["other/model"]),
    )
    app = FastAPI()
    register_handlers(app)
    app.router.routes.append(Route("/mcp-hub", endpoint=hub))

    response = TestClient(app).post(
        "/mcp-hub", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}
    )

    assert response.status_code == 403
    assert response.json() == {
        "code": 403,
        "reason": "Forbidden",
        "message": "Not allowed to access the MCP hub",
    }


@pytest.mark.asyncio
async def test_an_unrestricted_api_key_reaches_the_transport(monkeypatch):
    hub = _hub()
    _auth(monkeypatch, api_key=SimpleNamespace(allowed_model_names=None))
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()

    await hub(_scope(), _receive, send)

    hub.session_manager.handle_request.assert_awaited_once()
    assert sent == []


@pytest.mark.asyncio
async def test_a_session_user_reaches_the_transport(monkeypatch):
    hub = _hub()
    _auth(monkeypatch)
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()

    await hub(_scope(), _receive, send)

    hub.session_manager.handle_request.assert_awaited_once()
    assert sent == []


@pytest.mark.asyncio
async def test_a_body_over_the_transport_cap_is_refused(monkeypatch):
    hub = _hub()
    _auth(monkeypatch)
    sent, send = _collector()

    async def _oversized():
        return {
            "type": "http.request",
            "body": b"x" * (mcp_hub._MAX_REQUEST_BODY_BYTES + 1),
            "more_body": False,
        }

    await hub(_scope(), _oversized, send)

    status, _, body = _response(sent)
    assert status == 413
    assert body == b"Request body too large"
