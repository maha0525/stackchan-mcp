"""Tests for dedicated status LED indicator and pulse_leds MCP tool routing."""

from __future__ import annotations

import json
from typing import Any

import pytest
from mcp.types import CallToolRequest, ListToolsRequest

from stackchan_mcp.esp32_client import _hardware_lane
import stackchan_mcp.stdio_server as stdio_server
from stackchan_mcp.stdio_server import create_server


def test_hardware_lanes_for_led_indicator_and_pulse():
    assert _hardware_lane("self.led.pulse") == "led"
    assert _hardware_lane("self.led.get_indicator_config") == "led"
    assert _hardware_lane("self.led.set_indicator_config") == "led"
    assert _hardware_lane("self.led.set_indicator") == "led"


@pytest.mark.asyncio
async def test_stdio_server_exposes_and_routes_led_indicator_tools(monkeypatch):
    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeESP32:
        device_connected = True

        async def call_tool(self, name, arguments, *, device_id=None):
            calls.append((name, dict(arguments)))
            return {
                "content": [{"type": "text", "text": json.dumps({"ok": True})}],
            }, None

    class _FakeGateway:
        esp32 = _FakeESP32()

    monkeypatch.setattr(stdio_server, "get_gateway", lambda: _FakeGateway())
    server = create_server()

    listed = await server.request_handlers[ListToolsRequest](
        ListToolsRequest(method="tools/list")
    )
    by_name = {tool.name: tool for tool in listed.root.tools}
    for name in (
        "pulse_leds",
        "get_led_indicator_config",
        "set_led_indicator_config",
        "set_led_indicator",
    ):
        assert name in by_name
        assert "device_id" in by_name[name].inputSchema["properties"]

    await server.request_handlers[CallToolRequest](
        CallToolRequest(
            method="tools/call",
            params={
                "name": "pulse_leds",
                "arguments": {"r": 0, "g": 32, "b": 48, "duration_ms": 400},
            },
        )
    )
    await stdio_server._dispatch_mcp_tool(
        "pulse_leds",
        {"r": 0, "g": 32, "b": 48, "duration_ms": None},
        _FakeGateway(),
    )
    await server.request_handlers[CallToolRequest](
        CallToolRequest(
            method="tools/call",
            params={"name": "get_led_indicator_config", "arguments": {}},
        )
    )
    await server.request_handlers[CallToolRequest](
        CallToolRequest(
            method="tools/call",
            params={
                "name": "set_led_indicator_config",
                "arguments": {"enabled": True, "mask": 3075},
            },
        )
    )
    await stdio_server._dispatch_mcp_tool(
        "set_led_indicator",
        {
            "pattern": "blink_then_breathe",
            "r": 0,
            "g": 48,
            "b": 64,
            "next_r": 64,
            "next_g": 40,
            "next_b": 0,
            "mask": None,
        },
        _FakeGateway(),
    )

    assert calls == [
        ("self.led.pulse", {"r": 0, "g": 32, "b": 48, "duration_ms": 400}),
        ("self.led.pulse", {"r": 0, "g": 32, "b": 48}),
        ("self.led.get_indicator_config", {}),
        ("self.led.set_indicator_config", {"enabled": True, "mask": 3075}),
        (
            "self.led.set_indicator",
            {
                "pattern": "blink_then_breathe",
                "r": 0,
                "g": 48,
                "b": 64,
                "next_r": 64,
                "next_g": 40,
                "next_b": 0,
            },
        ),
    ]
