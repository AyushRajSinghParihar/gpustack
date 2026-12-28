from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes.client.rest import ApiException

from gpustack.config.config import GatewayPluginEntry
from gpustack.gateway import (
    generate_mirror_ingress,
    mcp_provider_plugin,
)
from gpustack.gateway.ext_auth import (
    mcp_server_prefix,
    model_route_prefix,
    route_match_regexes,
    route_policy_lists,
)
from gpustack.gateway.utils import (
    MCP_HUB_PATH,
    _is_higress_annotation,
    default_mcp_bridge_name,
    ensure_mcp_server_ingress,
    generate_mcp_server_ingress,
    mcp_server_ingress_names_for_plugins,
    mcp_server_public_path,
    mcp_server_registry,
    mcp_server_registry_name,
    mcp_server_upstream_path,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.server.bus import EventType
from gpustack.server.gateway_auth_reconciler import (
    RouteRule,
    build_skippable_routes,
)


def _cfg(namespace="default", gateway_namespace="higress-system"):
    cfg = MagicMock()
    cfg.get_namespace.return_value = namespace
    cfg.gateway_namespace = gateway_namespace
    cfg.gateway_plugin = {
        "gpustack-ext-auth": GatewayPluginEntry(url="oci://example.com/ext-auth:1"),
        "transformer": GatewayPluginEntry(url="oci://example.com/transformer:1"),
    }
    return cfg


def _server(**overrides):
    fields = {
        "id": 7,
        "slug": "docs",
        "endpoint_url": "https://mcp.example.com/mcp",
        "transport": "streamable_http",
        "auth": None,
        "state": "enabled",
        "access_policy": AccessPolicyEnum.AUTHED,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "owner,slug,expected",
    [
        ("default", "docs", "/mcp/default/docs"),
        ("org1", "docs", "/mcp/org1/docs"),
        (None, "docs", "/mcp/default/docs"),
    ],
)
def test_the_public_path_is_owner_and_slug(owner, slug, expected):
    assert mcp_server_public_path(owner, slug) == expected


def test_a_hostname_registry_is_dns_with_the_real_port():
    registry = mcp_server_registry(_server())
    assert registry.name == "mcp-server-7"
    assert registry.type == "dns"
    assert registry.domain == "mcp.example.com"
    assert registry.port == 443
    assert registry.protocol == "https"


def test_an_ip_registry_is_static_and_carries_the_port_in_the_domain():
    server = _server(endpoint_url="http://10.1.2.3:8080/mcp")
    registry = mcp_server_registry(server)
    assert registry.type == "static"
    assert registry.domain == "10.1.2.3:8080"
    # Higress reaches a static service on 80 and reads the real port out of
    # the domain; the registry's port is the cluster's, not the upstream's.
    assert registry.port == 80


def _ingress(server, public_path="/mcp/default/docs"):
    return generate_mcp_server_ingress(
        ingress_name="mcp-server-7",
        namespace="default",
        server=server,
        public_path=public_path,
        registry=mcp_server_registry(server),
    )


def _path_matches(path, request_path):
    """Whether one Ingress path claims a request path, by Kubernetes semantics."""
    if path.path_type == "Exact" and request_path == path.path:
        return True
    if path.path_type == "Prefix" and (
        request_path == path.path
        or request_path.startswith(path.path.rstrip("/") + "/")
    ):
        return True
    return False


def _matches(rule, request_path):
    """Whether an Ingress rule claims a request path."""
    return any(_path_matches(path, request_path) for path in rule.http.paths)


def _selected_path(rule, request_path):
    """The path a request selects, by Kubernetes precedence: Exact first,
    then the longest Prefix."""
    matches = [path for path in rule.http.paths if _path_matches(path, request_path)]
    exact = [path for path in matches if path.path_type == "Exact"]
    if exact:
        return exact[0]
    return max(matches, key=lambda path: len(path.path.rstrip("/")))


def test_the_ingress_routes_the_public_path_exactly():
    ingress = _ingress(_server())
    annotations = ingress.metadata.annotations
    assert annotations["higress.io/destination"] == "mcp-server-7.dns:443"
    # /token-auth authorizes the path the plugin derives, so the server id
    # does not travel in a header -- and never reaches the external upstream.
    assert "higress.io/request-header-control-update" not in annotations
    assert annotations["higress.io/upstream-vhost"] == "mcp.example.com"
    # A Streamable server's own path is whatever its endpoint URL names.
    assert annotations["higress.io/rewrite-target"] == "/mcp"
    paths = ingress.spec.rules[0].http.paths
    assert [(path.path, path.path_type) for path in paths] == [
        ("/mcp/default/docs", "Exact"),
        ("/mcp/default/docs/", "Exact"),
    ]
    rule = ingress.spec.rules[0]
    assert _matches(rule, "/mcp/default/docs")
    assert _matches(rule, "/mcp/default/docs/")
    # A longer path is not the server's route: it falls through to the mirror
    # route, where the gateway answers 404 rather than proxying upstream.
    assert not _matches(rule, "/mcp/default/docs/xxx")


def test_the_ingress_asks_higress_for_no_mcp_server_handling():
    """v1 serves Streamable HTTP only, so the route is an ordinary prefix
    route: none of Higress' MCP server annotations, which would turn on its
    own session handling and the SSE message endpoint, may appear."""
    annotations = _ingress(_server()).metadata.annotations
    assert not [key for key in annotations if key.startswith("higress.io/mcp-server")]


def test_an_ip_endpoint_carries_no_upstream_vhost():
    ingress = _ingress(_server(endpoint_url="http://10.1.2.3:8080/mcp"))
    # The registry address is already the upstream host; a vhost would be
    # wrong for an IP-routed service.
    assert "higress.io/upstream-vhost" not in ingress.metadata.annotations


def test_a_root_streamable_endpoint_needs_no_rewrite():
    ingress = _ingress(_server(endpoint_url="https://mcp.example.com"))
    assert "higress.io/rewrite-target" not in ingress.metadata.annotations


@pytest.mark.parametrize(
    "key,expected",
    [
        ("higress.io/rewrite-target", True),
        ("higress.io", True),
        ("higress.io.evil.example/rewrite-target", False),
        ("x-higress.io/rewrite-target", False),
        ("kubectl.kubernetes.io/last-applied-configuration", False),
    ],
)
def test_higress_annotations_are_matched_by_domain(key, expected):
    """The rewrite keeps and removes only Higress' own annotations, matched by
    the exact domain before the first ``/`` -- a plain prefix test would also
    treat ``higress.io.evil.example`` as Higress'."""
    assert _is_higress_annotation(key) is expected


@pytest.mark.parametrize(
    "endpoint_url,expected",
    [
        ("https://mcp.example.com/mcp", "/mcp"),
        ("https://mcp.example.com/mcp/", "/mcp/"),
        ("https://mcp.example.com/mcp?api-key=secret", "/mcp"),
        ("https://mcp.example.com/mcp#fragment", "/mcp"),
    ],
    ids=["path", "trailing-slash", "query", "fragment"],
)
def test_the_rewrite_target_is_parsed_from_the_endpoint_url(endpoint_url, expected):
    ingress = _ingress(_server(endpoint_url=endpoint_url))
    assert ingress.metadata.annotations["higress.io/rewrite-target"] == expected


def test_an_endpoint_without_a_path_has_no_upstream_path():
    assert mcp_server_upstream_path("https://mcp.example.com") is None
    assert mcp_server_upstream_path("https://mcp.example.com/") is None


def test_the_plugin_rule_name_is_namespace_qualified_only_across_namespaces():
    assert (
        mcp_server_ingress_names_for_plugins(7, "default", "higress-system")
        == "default/mcp-server-7"
    )
    assert (
        mcp_server_ingress_names_for_plugins(7, "higress-system", "higress-system")
        == "mcp-server-7"
    )


def test_the_provider_cr_is_resident_and_at_the_forwarding_stage():
    spec = mcp_provider_plugin(
        _cfg(),
        [
            (
                "default/mcp-server-7",
                {"type": "bearer", "token": "upstream"},
                [
                    {"name": "weather", "enabled": True, "policy": "authed"},
                    {
                        "name": "admin",
                        "enabled": True,
                        "policy": "allowed_principals",
                        "users": [7, 9],
                    },
                ],
            )
        ],
    )
    # The plugin stays resident so its per-route rules are actually evaluated;
    # a disabled plugin is never invoked and the ingress match cannot wake it.
    assert spec.defaultConfigDisable is False
    # A filter fault must not turn into an unauthenticated passthrough: the
    # plugin strips the caller's credential before adding the upstream one.
    assert spec.failStrategy == "FAIL_CLOSE"
    assert spec.phase == "UNSPECIFIED_PHASE"
    # After AUTHN/AUTHZ, and ahead of ai-proxy (100) so the upstream
    # credential is in place before the forwarding plugin runs.
    assert spec.priority == 115
    # The gate is the only thing in defaultConfig; per-server auth and tools
    # live in the match rules.
    assert spec.defaultConfig == {"route_match_regexes": [r"^default/mcp\-server\-"]}
    rule = spec.matchRules[0]
    assert rule.ingress == ["default/mcp-server-7"]
    assert rule.config["auth"] == {"type": "bearer", "token": "upstream"}
    assert rule.config["tools"] == [
        {"name": "weather", "enabled": True, "policy": "authed"},
        {
            "name": "admin",
            "enabled": True,
            "policy": "allowed_principals",
            "users": [7, 9],
        },
    ]


def test_the_provider_route_gate_covers_the_mcp_family():
    """The gate has to cover the same routes the id lists name, or the plugin
    never reaches them at all."""
    spec = mcp_provider_plugin(_cfg(), [])

    assert spec.defaultConfig["route_match_regexes"] == [r"^default/mcp\-server\-"]


def _mirror_ingress(hostname=None, tls_secret_name=None):
    cfg = MagicMock()
    cfg.gateway_namespace = "higress-system"
    cfg.gateway_ingress_class = "higress"
    registry = SimpleNamespace(get_service_name_with_port=lambda: "gpustack.static:80")
    return generate_mirror_ingress(
        cfg=cfg,
        registry=registry,
        hostname=hostname,
        tls_secret_name=tls_secret_name,
    )


def test_the_mirror_ingress_routes_the_hub_exactly_to_the_control_plane():
    ingress = _mirror_ingress()

    annotations = ingress.metadata.annotations
    assert annotations["higress.io/destination"] == "gpustack.static:80"
    # The server already serves the hub at MCP_HUB_PATH; no rewrite is needed.
    assert "higress.io/rewrite-target" not in annotations
    rule = ingress.spec.rules[0]
    assert [(path.path, path.path_type) for path in rule.http.paths] == [
        (MCP_HUB_PATH, "Exact"),
        (f"{MCP_HUB_PATH}/", "Exact"),
        ("/", "Prefix"),
    ]
    assert _matches(rule, MCP_HUB_PATH)
    assert _selected_path(rule, MCP_HUB_PATH).path == MCP_HUB_PATH
    assert _selected_path(rule, f"{MCP_HUB_PATH}/").path == f"{MCP_HUB_PATH}/"
    # A longer path is not the hub's exact route: it falls to the
    # control-plane catch-all, where the server answers 404.
    assert _selected_path(rule, f"{MCP_HUB_PATH}/xxx").path == "/"
    backend = rule.http.paths[0].backend
    assert backend.resource.kind == "McpBridge"
    assert backend.resource.name == default_mcp_bridge_name


@pytest.mark.parametrize("namespace", ["higress-system", "default"])
def test_the_hub_route_is_outside_the_ext_auth_gate(namespace):
    """The hub lives on the control-plane mirror Ingress, whose name the
    ext-auth ``^mcp-server-`` gate does not claim. That is what leaves the
    session cookie intact for the hub's own authentication."""
    import re

    from gpustack import envs

    cfg = _cfg(namespace=namespace, gateway_namespace="higress-system")
    prefix = "" if namespace == "higress-system" else f"{namespace}/"
    route_name = f"{prefix}{envs.GATEWAY_MIRROR_INGRESS_NAME}"

    assert not any(
        re.match(pattern, route_name) for pattern in route_match_regexes(cfg)
    )
    provider = mcp_provider_plugin(cfg, [])
    assert not any(
        re.match(pattern, route_name)
        for pattern in provider.defaultConfig["route_match_regexes"]
    )


def test_a_server_with_no_credential_renders_an_explicit_none_auth():
    spec = mcp_provider_plugin(_cfg(), [("default/mcp-server-7", {"type": "none"}, [])])

    assert spec.matchRules[0].config == {
        "auth": {"type": "none"},
        "tools": [],
    }


def test_an_empty_rule_set_leaves_the_plugin_inert():
    spec = mcp_provider_plugin(_cfg(), [])

    # Resident but with no per-route rules: the plugin matches no route and so
    # injects nothing and enforces nothing.
    assert spec.defaultConfigDisable is False
    assert spec.matchRules == []


def test_the_gate_covers_the_mcp_family():
    """The gate has to cover the same routes the id lists name, or the plugin
    never reaches them at all."""
    assert route_match_regexes(_cfg()) == [
        r"^default/ai\-route\-route\-",
        r"^default/mcp\-server\-",
    ]


class _FakeSession:
    def __init__(self, model_rows, mcp_rows):
        self._model_rows = model_rows
        self._mcp_rows = mcp_rows

    async def exec(self, statement):
        rows = self._mcp_rows if "mcp_servers" in str(statement) else self._model_rows
        return SimpleNamespace(all=lambda: rows)


@pytest.mark.asyncio
async def test_mcp_servers_render_public_and_authed_but_not_allowed_principals():
    """``authed`` renders into ``authed_mcp_servers``, so it is not free: the
    plugin only skips locally for ids it is given. ``allowed_principals``
    renders nowhere -- its grants live on the server."""
    session = _FakeSession(
        model_rows=[],
        mcp_rows=[
            (7, AccessPolicyEnum.AUTHED),
            (8, AccessPolicyEnum.PUBLIC),
            (9, AccessPolicyEnum.ALLOWED_PRINCIPALS),
        ],
    )

    rules = await build_skippable_routes(session)

    assert rules == [
        RouteRule("mcp_server", 8, "public"),
        RouteRule("mcp_server", 7, "authed_mcp"),
    ]


@pytest.mark.parametrize("namespace", ["default", "higress-system", "other"])
def test_the_mcp_family_names_servers_by_id(namespace):
    """The MCP entry carries its own prefix and its own id lists. The prefix is
    namespace-qualified exactly like the model-route one, and the ids are
    strings because that is what the plugin parses back out of
    ``mcp-server-<id>``."""
    cfg = _cfg(namespace=namespace)

    lists = route_policy_lists(cfg, mcp_authed_ids=[7], mcp_public_ids=[8])

    assert lists == [
        {
            "_match_route_prefix_": [mcp_server_prefix(cfg)],
            "authed_mcp_servers": ["7"],
            "public_mcp_servers": ["8"],
        }
    ]
    assert all(
        isinstance(server_id, str) for server_id in lists[0]["authed_mcp_servers"]
    )
    assert all(
        isinstance(server_id, str) for server_id in lists[0]["public_mcp_servers"]
    )


def test_an_empty_mcp_family_is_not_rendered():
    """A family with no ids at all is omitted rather than left as a
    prefix-only entry, so an MCP-free deployment does not write a rule that
    matches every MCP route and says nothing."""
    assert route_policy_lists(_cfg(), [], [], [], []) is None
    assert route_policy_lists(_cfg(), [42], [], [], []) == [
        {
            "_match_route_prefix_": [model_route_prefix(_cfg())],
            "public_routes": ["42"],
        }
    ]


def test_the_registry_name_is_the_ingress_name():
    assert mcp_server_registry_name(7) == "mcp-server-7"


@pytest.mark.asyncio
async def test_an_ingress_read_failure_is_surfaced_not_swallowed():
    """A non-404 read failure (RBAC, an unavailable API server) leaves the
    route's real state unknown. Returning normally would let the reconcile
    mark the server Ready over an Ingress that was never written, so the error
    has to reach the controller, which records it and retries."""
    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(
        side_effect=ApiException(status=403, reason="Forbidden")
    )
    server = _server()

    # The retry wrapper is bypassed so the raise reaches the caller at once
    # instead of after its backoff; what is under test is that it raises.
    with pytest.raises(ApiException):
        await ensure_mcp_server_ingress.__wrapped__(
            ingress_name="mcp-server-7",
            ingress_class_name="higress",
            namespace="default",
            server=server,
            public_path="/mcp/default/docs",
            registry=mcp_server_registry(server),
            event_type=EventType.UPDATED,
            networking_api=api,
        )

    assert not api.create_namespaced_ingress.called
    assert not api.replace_namespaced_ingress.called


@pytest.mark.asyncio
async def test_registries_skip_builtin_and_disabled_servers(monkeypatch):
    """The built-in assistant is reached through the gateway's mirror route, so
    a registry rendered from its endpoint would point the bridge at the control
    plane's own URL; a disabled server has no ingress to send traffic to its
    registry. Neither belongs in the bridge, matching the controller."""
    from gpustack.gateway import utils as gateway_utils
    from gpustack.schemas.mcp_servers import McpServerStateEnum

    captured = {}

    async def _ensure(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(gateway_utils, "ensure_mcp_bridge", _ensure)
    servers = [
        _server(id=7),
        _server(id=8, builtin=True),
        _server(id=9, state=McpServerStateEnum.DISABLED),
    ]

    await gateway_utils.ensure_mcp_server_registries(
        servers=servers, namespace="higress-system", higress_api=MagicMock()
    )

    assert captured["desired_registries"] == [mcp_server_registry(servers[0])]
