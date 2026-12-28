"""The MCP server controller's gateway write ordering.

Two properties matter more than the writes themselves. A live server's
credential-injecting mcp-provider rule must exist before its Ingress does,
because the Ingress is what exposes the route and the provider rule is what
stops the caller's GPUStack key from reaching the external MCP server. And a
disabled or deleted server loses its Ingress before it loses the rule, for the
same reason in reverse: while the route is still landing, the rule is still
guarding it.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.mcp_servers import (
    McpServerStateEnum,
    McpServerStatusEnum,
    McpServerStatusReasonEnum,
)
from gpustack.server.mcp_server_controller import McpServerController


def _server(**overrides):
    fields = {
        "id": 7,
        "owner_principal_id": 1,
        "slug": "docs",
        "endpoint_url": "https://mcp.example.com/mcp",
        "transport": "streamable_http",
        "auth": None,
        "state": McpServerStateEnum.ENABLED,
        "status": McpServerStatusEnum.PROGRESSING,
        "status_reason": McpServerStatusReasonEnum.ROUTE_PENDING,
        "status_message": None,
        "last_synced_at": datetime.now(timezone.utc).replace(tzinfo=None),
        "deleted_at": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _controller():
    cfg = MagicMock()
    cfg.gateway_mode = GatewayModeEnum.external
    cfg.gateway_namespace = "higress-system"
    cfg.gateway_plugin = {}
    cfg.gateway_plugin_server_url = None
    cfg.get_namespace.return_value = "default"
    controller = McpServerController(cfg)
    controller._networking_api = MagicMock()
    controller._extensions_api = MagicMock()
    controller._higress_api = MagicMock()
    return controller


@pytest.mark.asyncio
async def test_a_live_server_writes_its_provider_rule_before_its_ingress(
    monkeypatch,
):
    calls = []
    controller = _controller()

    async def _ingress(**kwargs):
        calls.append("ingress")

    async def _registries(servers):
        calls.append("registries")

    async def _provider(server):
        calls.append("provider")

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_server_ingress", _ingress
    )
    controller._ensure_registries_for_servers = _registries
    controller._ensure_mcp_provider_rules_for_server = _provider
    controller._owner_name = AsyncMock(return_value="default")
    controller._mark_status = AsyncMock()

    await controller._reconcile_live_server(_server())

    assert calls == ["registries", "provider", "ingress"]


@pytest.mark.asyncio
async def test_a_provider_failure_never_exposes_the_ingress(monkeypatch):
    calls = []
    controller = _controller()

    async def _ingress(**kwargs):
        calls.append("ingress")

    async def _registries(servers):
        calls.append("registries")

    async def _provider(server):
        raise RuntimeError("wasm unavailable")

    async def _mark_status(server, status, reason, message):
        calls.append(("status", status, reason))

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_server_ingress", _ingress
    )
    controller._ensure_registries_for_servers = _registries
    controller._ensure_mcp_provider_rules_for_server = _provider
    controller._mark_status = _mark_status
    controller._owner_name = AsyncMock(return_value="default")

    await controller._reconcile_live_server(_server())

    assert "ingress" not in calls
    assert calls[-1] == (
        "status",
        McpServerStatusEnum.ERROR,
        McpServerStatusReasonEnum.GATEWAY_RECONCILE_FAILED,
    )


@pytest.mark.asyncio
async def test_a_deleted_server_loses_its_ingress_before_its_rule(monkeypatch):
    calls = []
    controller = _controller()

    async def _bridge(**kwargs):
        calls.append("registry")

    async def _prune(server_id):
        calls.append("provider")

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_bridge", _bridge
    )
    controller._prune_mcp_provider_rule = _prune
    controller._networking_api.delete_namespaced_ingress = AsyncMock(
        side_effect=lambda **kwargs: calls.append("ingress")
    )

    await controller._reconcile_deleted_server(7)

    assert calls.index("ingress") < calls.index("provider")


@pytest.mark.asyncio
async def test_the_provider_rules_carry_auth_and_tools(monkeypatch):
    controller = _controller()
    captured = {}

    async def _ensure_wasm_plugin(**kwargs):
        captured["name"] = kwargs["name"]
        captured["spec"] = kwargs["spec_diff"](None)

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _ensure_wasm_plugin,
    )
    controller._mcp_provider_tools = AsyncMock(
        return_value=[{"name": "weather", "enabled": True, "policy": "authed"}]
    )

    await controller._ensure_mcp_provider_rules(
        [_server(auth={"type": "bearer", "token": "upstream"})]
    )

    assert captured["name"] == "gpustack-mcp-provider"
    rule = captured["spec"].matchRules[0]
    assert rule.ingress == ["default/mcp-server-7"]
    assert rule.config["auth"] == {"type": "bearer", "token": "upstream"}
    assert rule.config["tools"] == [
        {"name": "weather", "enabled": True, "policy": "authed"}
    ]


@pytest.mark.asyncio
async def test_a_server_without_a_credential_renders_an_explicit_none(
    monkeypatch,
):
    controller = _controller()
    captured = {}

    async def _ensure_wasm_plugin(**kwargs):
        captured["spec"] = kwargs["spec_diff"](None)

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _ensure_wasm_plugin,
    )
    controller._mcp_provider_tools = AsyncMock(return_value=[])

    await controller._ensure_mcp_provider_rules([_server()])

    assert captured["spec"].matchRules[0].config["auth"] == {"type": "none"}


@pytest.mark.asyncio
async def test_orphan_cleanup_prunes_the_hub_ingress(monkeypatch):
    """The hub is served by the control-plane mirror Ingress, not an MCP
    server Ingress. It is absent from the expected set, so the prefix prune
    retires any ``mcp-server-hub-*`` route."""
    controller = _controller()
    captured = {}

    async def _cleanup(**kwargs):
        captured.update(kwargs)

    async def _no_registries():
        return None

    @asynccontextmanager
    async def _fake_session():
        yield SimpleNamespace()

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.async_session",
        lambda: _fake_session(),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.cleanup_mcp_server_ingresses",
        _cleanup,
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.McpServer.all_by_fields",
        AsyncMock(return_value=[]),
    )
    controller._ensure_registries = _no_registries
    controller._ensure_mcp_provider_rules = AsyncMock()

    await controller._cleanup_orphan_gateway_artifacts()

    assert captured["expected_names"] == []


@pytest.mark.asyncio
async def test_orphan_cleanup_retires_a_disabled_servers_ingress(monkeypatch):
    """A disabled server has no route, so its ingress is not in the expected
    set: the resync prune retires it even when the disable event was lost or
    the ingress delete failed, matching the registry and provider-rule steps."""
    controller = _controller()
    captured = {}

    async def _cleanup(**kwargs):
        captured.update(kwargs)

    @asynccontextmanager
    async def _fake_session():
        yield SimpleNamespace()

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.async_session",
        lambda: _fake_session(),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.cleanup_mcp_server_ingresses",
        _cleanup,
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.McpServer.all_by_fields",
        AsyncMock(
            return_value=[
                _server(id=7, state=McpServerStateEnum.ENABLED),
                _server(id=8, state=McpServerStateEnum.DISABLED),
            ]
        ),
    )
    controller._ensure_registries = AsyncMock()
    controller._ensure_mcp_provider_rules = AsyncMock()

    await controller._cleanup_orphan_gateway_artifacts()

    from gpustack.server.mcp_server_controller import mcp_server_ingress_name

    assert captured["expected_names"] == [mcp_server_ingress_name(7)]


@pytest.mark.asyncio
async def test_a_disabled_server_is_cleaned_up_and_marked_disabled(monkeypatch):
    """Disabling removes the route and the hub entry, and the observed status
    follows the spec rather than the last sync."""
    controller = _controller()
    calls = []
    controller._reconcile_deleted_server = AsyncMock(
        side_effect=lambda server_id: calls.append(("cleanup", server_id))
    )
    controller._mark_status = AsyncMock(
        side_effect=lambda server, status, reason, message: calls.append(
            ("status", status, reason, message)
        )
    )

    @asynccontextmanager
    async def _fake_session():
        yield SimpleNamespace()

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.async_session",
        lambda: _fake_session(),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.McpServer.one_by_id",
        AsyncMock(return_value=_server(state=McpServerStateEnum.DISABLED)),
    )

    await controller._reconcile(
        SimpleNamespace(id=7, data=_server(state=McpServerStateEnum.DISABLED))
    )

    assert ("cleanup", 7) in calls
    assert ("status", McpServerStatusEnum.DISABLED, None, None) in calls


@pytest.mark.asyncio
async def test_a_synced_server_becomes_ready_once_the_route_lands(monkeypatch):
    controller = _controller()
    recorded = []

    async def _noop(*args, **kwargs):
        return None

    async def _mark_status(server, status, reason, message):
        recorded.append((status, reason, message))

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_server_ingress", _noop
    )
    controller._ensure_registries_for_servers = _noop
    controller._ensure_mcp_provider_rules_for_server = _noop
    controller._mark_status = _mark_status
    controller._owner_name = AsyncMock(return_value="default")

    await controller._reconcile_live_server(_server())

    assert recorded == [(McpServerStatusEnum.READY, None, None)]


@pytest.mark.asyncio
async def test_a_failed_sync_stays_an_error_after_the_route_lands(monkeypatch):
    controller = _controller()
    recorded = []

    async def _noop(*args, **kwargs):
        return None

    async def _mark_status(server, status, reason, message):
        recorded.append((status, reason, message))

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_server_ingress", _noop
    )
    controller._ensure_registries_for_servers = _noop
    controller._ensure_mcp_provider_rules_for_server = _noop
    controller._mark_status = _mark_status
    controller._owner_name = AsyncMock(return_value="default")

    await controller._reconcile_live_server(
        _server(
            status=McpServerStatusEnum.ERROR,
            status_reason=McpServerStatusReasonEnum.SYNC_FAILED,
            status_message="down",
        )
    )

    assert recorded == [
        (McpServerStatusEnum.ERROR, McpServerStatusReasonEnum.SYNC_FAILED, "down")
    ]


@pytest.mark.asyncio
async def test_a_disabled_gateway_still_projects_the_sync_result(monkeypatch):
    """With no gateway there is no route to wait for, so a completed sync is
    the whole projection."""
    controller = _controller()
    controller._disable_gateway = True
    recorded = []

    async def _mark_status(server, status, reason, message):
        recorded.append((status, reason, message))

    controller._mark_status = _mark_status

    await controller._reconcile_live_server(_server())

    assert recorded == [(McpServerStatusEnum.READY, None, None)]


@pytest.mark.asyncio
async def test_the_provider_rules_skip_a_disabled_server(monkeypatch):
    controller = _controller()
    captured = {}

    async def _ensure(servers):
        captured["servers"] = servers

    controller._ensure_mcp_provider_rules = _ensure

    @asynccontextmanager
    async def _fake_session():
        yield SimpleNamespace()

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.async_session",
        lambda: _fake_session(),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.McpServer.all_by_fields",
        AsyncMock(
            return_value=[
                _server(),
                _server(state=McpServerStateEnum.DISABLED),
            ]
        ),
    )

    await controller._ensure_mcp_provider_rules_for_server(_server())

    assert [server.state for server in captured["servers"]] == [
        McpServerStateEnum.ENABLED
    ]
