"""Tests for vad_gate mode, preemption, X-StackChan-Listen-Mode, probe, and wake_mode MCP tools."""

from __future__ import annotations

import asyncio
import json
import socket
from typing import Any

import pytest
import pytest_asyncio
import websockets
from aiohttp import web
from mcp.types import CallToolRequest, ListToolsRequest

from stackchan_mcp.audio_input_hook import push_audio_capture
from stackchan_mcp.audio_stream import (
    handle_audio_frame,
    is_recording,
    is_vad_gate_recording,
    recording_capture_id,
    recording_mode,
    signal_capture_boundary,
    start_recording,
    stop_recording,
    stop_recording_if_capture,
)
from stackchan_mcp.esp32_client import ESP32Manager, _hardware_lane
import stackchan_mcp.stdio_server as stdio_server
from stackchan_mcp.stdio_server import create_server
import stackchan_mcp.stt.orchestrator as stt_orchestrator
from stackchan_mcp.stt.base import EngineRegistry
from stackchan_mcp.stt.orchestrator import listen_and_transcribe


@pytest.fixture(autouse=True)
def _cleanup_recording_slot():
    yield
    if is_recording():
        stop_recording()


@pytest.fixture
def unused_port():
    def _pick() -> int:
        sock = socket.socket()
        try:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]
        finally:
            sock.close()

    return _pick


async def _complete_handshake(ws) -> None:
    await ws.send(
        json.dumps(
            {
                "type": "hello",
                "version": 1,
                "features": {"mcp": True},
                "transport": "websocket",
            }
        )
    )
    await asyncio.wait_for(ws.recv(), timeout=5.0)
    init_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
    await ws.send(
        json.dumps(
            {
                "session_id": init_msg["session_id"],
                "type": "mcp",
                "payload": {
                    "jsonrpc": "2.0",
                    "id": init_msg["payload"]["id"],
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "test-device", "version": "1.0.0"},
                    },
                },
            }
        )
    )
    tools_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
    await ws.send(
        json.dumps(
            {
                "session_id": tools_msg["session_id"],
                "type": "mcp",
                "payload": {
                    "jsonrpc": "2.0",
                    "id": tools_msg["payload"]["id"],
                    "result": {"tools": [], "nextCursor": ""},
                },
            }
        )
    )
    auto_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
    await ws.send(
        json.dumps(
            {
                "session_id": auto_msg["session_id"],
                "type": "mcp",
                "payload": {
                    "jsonrpc": "2.0",
                    "id": auto_msg["payload"]["id"],
                    "result": {
                        "content": [{"type": "text", "text": "true"}],
                        "isError": False,
                    },
                },
            }
        )
    )


@pytest_asyncio.fixture
async def manager_with_hook(monkeypatch):
    calls: list[dict[str, Any]] = []

    async def _fake_push(
        hook_url,
        token,
        frames,
        *,
        session_id="",
        listen_mode="",
        timeout_s=10.0,
    ):
        calls.append(
            {
                "hook_url": hook_url,
                "token": token,
                "frames": list(frames),
                "session_id": session_id,
                "listen_mode": listen_mode,
                "timeout_s": timeout_s,
            }
        )
        return True

    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_capture", _fake_push)

    mgr = ESP32Manager()
    await mgr.start(
        "127.0.0.1",
        0,
        audio_hook_url="http://test/hook",
        audio_hook_token="test-token",
    )
    port = mgr._server.sockets[0].getsockname()[1]
    try:
        yield mgr, port, calls
    finally:
        await mgr.stop()


# --- audio_input_hook X-StackChan-Listen-Mode header -------------------------


@pytest.mark.asyncio
async def test_push_audio_capture_forwards_listen_mode_header(unused_port):
    received_headers: list[dict[str, str]] = []

    async def handle(request: web.Request) -> web.Response:
        await request.read()
        received_headers.append(dict(request.headers))
        return web.Response(status=204)

    app = web.Application()
    app.router.add_post("/audio", handle)
    port = unused_port()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()

    try:
        ok1 = await push_audio_capture(
            f"http://127.0.0.1:{port}/audio",
            token="tok",
            frames=[b"\x01\x02"],
            session_id="s1",
            listen_mode="vad_gate",
            timeout_s=30.0,
        )
        ok2 = await push_audio_capture(
            f"http://127.0.0.1:{port}/audio",
            token="tok",
            frames=[b"\x03\x04"],
            session_id="s2",
        )
    finally:
        await runner.cleanup()

    assert ok1 is True
    assert ok2 is True
    assert received_headers[0].get("X-StackChan-Listen-Mode") == "vad_gate"
    assert "X-StackChan-Listen-Mode" not in received_headers[1]


# --- ESP32Manager vad_gate lifecycle & preemption ----------------------------


@pytest.mark.asyncio
async def test_vad_gate_stop_pushes_with_mode_and_30s_timeout(manager_with_hook):
    _mgr, port, calls = manager_with_hook

    async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
        await _complete_handshake(ws)
        await ws.send(
            json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"})
        )
        for _ in range(20):
            await asyncio.sleep(0.02)
            if is_vad_gate_recording():
                break
        assert is_vad_gate_recording()
        assert recording_mode() == "vad_gate"

        await ws.send(b"\x10\x20")
        await ws.send(b"\x30\x40")
        await asyncio.sleep(0.05)

        await ws.send(json.dumps({"type": "listen", "state": "stop"}))
        for _ in range(20):
            await asyncio.sleep(0.02)
            if calls:
                break

    assert len(calls) == 1
    assert calls[0]["listen_mode"] == "vad_gate"
    assert calls[0]["timeout_s"] == 30.0
    assert calls[0]["frames"] == [b"\x10\x20", b"\x30\x40"]
    assert not is_recording()


@pytest.mark.asyncio
async def test_vad_gate_abort_discards_without_http_post(manager_with_hook):
    _mgr, port, calls = manager_with_hook

    async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
        await _complete_handshake(ws)
        await ws.send(
            json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"})
        )
        for _ in range(20):
            await asyncio.sleep(0.02)
            if is_vad_gate_recording():
                break
        assert is_vad_gate_recording()

        await ws.send(b"\xaa\xbb")
        await asyncio.sleep(0.05)

        await ws.send(json.dumps({"type": "listen", "state": "abort"}))
        for _ in range(20):
            await asyncio.sleep(0.02)
            if not is_recording():
                break

    assert not is_recording()
    assert calls == []


@pytest.mark.asyncio
async def test_manual_touch_preempts_vad_gate_and_ignores_late_abort(manager_with_hook):
    _mgr, port, calls = manager_with_hook

    async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
        await _complete_handshake(ws)

        # Start passive vad_gate capture and send a partial frame
        await ws.send(
            json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"})
        )
        for _ in range(20):
            await asyncio.sleep(0.02)
            if is_vad_gate_recording():
                break
        old_cid = recording_capture_id()
        await ws.send(b"vad_partial")
        await asyncio.sleep(0.05)

        # Explicit touch listen.start preempts vad_gate without posting it
        await ws.send(
            json.dumps({"type": "listen", "state": "start", "mode": "manual"})
        )
        for _ in range(20):
            await asyncio.sleep(0.02)
            if recording_capture_id() != old_cid and recording_mode() == "manual":
                break
        assert is_recording()
        assert not is_vad_gate_recording()
        assert recording_mode() == "manual"
        new_cid = recording_capture_id()
        assert new_cid > old_cid

        # A late listen.abort from the old vad_gate must NOT close manual slot
        await ws.send(json.dumps({"type": "listen", "state": "abort"}))
        await asyncio.sleep(0.05)
        assert is_recording()
        assert recording_capture_id() == new_cid

        await ws.send(b"manual_frame")
        await asyncio.sleep(0.05)
        await ws.send(json.dumps({"type": "listen", "state": "stop"}))
        for _ in range(20):
            await asyncio.sleep(0.02)
            if calls:
                break

    assert len(calls) == 1
    assert calls[0]["listen_mode"] == "manual"
    assert calls[0]["timeout_s"] == 10.0
    assert calls[0]["frames"] == [b"manual_frame"]


@pytest.mark.asyncio
async def test_vad_gate_start_ignored_when_manual_capture_active(manager_with_hook):
    _mgr, port, calls = manager_with_hook

    async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
        await _complete_handshake(ws)
        await ws.send(
            json.dumps({"type": "listen", "state": "start", "mode": "manual"})
        )
        for _ in range(20):
            await asyncio.sleep(0.02)
            if is_recording():
                break
        manual_cid = recording_capture_id()
        await ws.send(b"manual_1")

        # Passive vad_gate must be ignored while manual capture is active
        await ws.send(
            json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"})
        )
        await asyncio.sleep(0.05)
        assert recording_capture_id() == manual_cid
        assert recording_mode() == "manual"

        await ws.send(b"manual_2")
        await ws.send(json.dumps({"type": "listen", "state": "stop"}))
        for _ in range(20):
            await asyncio.sleep(0.02)
            if calls:
                break

    assert len(calls) == 1
    assert calls[0]["frames"] == [b"manual_1", b"manual_2"]
    assert calls[0]["listen_mode"] == "manual"


# --- MCP listen() preempting vad_gate with event-boundary sync ---------------


class _DummyEngine:
    name = "faster-whisper"

    def __init__(self) -> None:
        self.received_pcm: list[bytes] = []

    async def transcribe(self, pcm: bytes, *, language=None, model=None):
        self.received_pcm.append(pcm)
        return {"text": "preempt ok", "language": language or "ja"}


@pytest.mark.asyncio
async def test_mcp_listen_preempts_vad_gate_with_boundary_sync(monkeypatch):
    """MCP listen() preempts passive vad_gate, drops stale in-flight frames
    until listen.abort boundary arrives, ignores late stop, and buffers real frames."""

    decoded_batches: list[list[bytes]] = []

    def fake_decode(frames: list[bytes]) -> bytes:
        decoded_batches.append(list(frames))
        return b"".join(frames)

    monkeypatch.setattr(stt_orchestrator, "decode_opus_frames", fake_decode)

    cleared_cids: list[int] = []

    class _FakeConn:
        session_id = "sess-preempt"
        protocol_version = 1

    class _FakeESP32:
        device_connected = True
        connection = _FakeConn()
        listen_lock = asyncio.Lock()

        def __init__(self) -> None:
            self.listen_states: list[tuple[str, str | None]] = []

        def connection_for(self, device_id=None):
            return self.connection

        def listen_lock_for(self, device_id=None):
            return self.listen_lock

        def clear_device_driven_if_capture(self, capture_id: int) -> None:
            cleared_cids.append(capture_id)

        async def send_listen_state(self, state: str, mode: str = "manual") -> None:
            self.listen_states.append((state, mode if state == "start" else None))
            if state == "start":
                # Simulate stale vad_gate frame arriving BEFORE listen.abort,
                # then listen.abort signalling capture boundary, then real MCP frame.
                async def _simulate_device() -> None:
                    await asyncio.sleep(0.01)
                    await handle_audio_frame(b"stale_vad_frame", "sess-preempt")
                    signal_capture_boundary("sess-preempt")
                    await handle_audio_frame(b"real_mcp_frame_1", "sess-preempt")
                    # Late stop for the old vad_gate capture_id must NOT close MCP slot
                    assert stop_recording_if_capture(old_vad_cid) is None
                    await handle_audio_frame(b"real_mcp_frame_2", "sess-preempt")

                asyncio.create_task(_simulate_device())

    class _FakeGateway:
        def __init__(self, esp32):
            self.esp32 = esp32

    # Open a passive vad_gate slot first
    old_vad_cid = start_recording("sess-preempt", owner="device", mode="vad_gate")
    await handle_audio_frame(b"old_buffered_vad", "sess-preempt")
    assert is_vad_gate_recording()

    esp32 = _FakeESP32()
    gateway = _FakeGateway(esp32)
    engine = _DummyEngine()
    reg = EngineRegistry()
    reg.register(engine)

    res = await listen_and_transcribe(
        {"duration_ms": 100},
        gateway=gateway,  # type: ignore[arg-type]
        registry=reg,
    )

    assert cleared_cids == [old_vad_cid]
    assert decoded_batches == [[b"real_mcp_frame_1", b"real_mcp_frame_2"]]
    assert res["text"] == "preempt ok"
    assert res["frame_count"] == 2
    assert not is_recording()


@pytest.mark.asyncio
async def test_mcp_listen_preempts_vad_gate_started_during_motion_setup(monkeypatch):
    """P0-2 regression: vad_gate starting mid-_begin_listen_motion must still be
    preempted atomically with boundary sync rather than leaking frames."""

    decoded_batches: list[list[bytes]] = []
    monkeypatch.setattr(
        stt_orchestrator,
        "decode_opus_frames",
        lambda frames: decoded_batches.append(list(frames)) or b"".join(frames),
    )

    cleared_cids: list[int] = []
    started_mid_motion_cid: list[int] = []

    class _FakeConn:
        session_id = "sess-motion"
        protocol_version = 1

    class _FakeESP32:
        device_connected = True
        connection = _FakeConn()
        listen_lock = asyncio.Lock()

        def connection_for(self, device_id=None):
            return self.connection

        def listen_lock_for(self, device_id=None):
            return self.listen_lock

        def clear_device_driven_if_capture(self, capture_id: int) -> None:
            cleared_cids.append(capture_id)

        async def call_tool(self, name: str, arguments: dict[str, Any]):
            if name == "self.display.set_avatar" and arguments.get("face") == "thinking":
                # Simulate a passive vad_gate arriving while motion setup awaits ESP32.
                cid = start_recording("sess-motion", owner="device", mode="vad_gate")
                started_mid_motion_cid.append(cid)
            return {"content": [{"type": "text", "text": "true"}]}, None

        async def send_listen_state(self, state: str, mode: str = "manual") -> None:
            if state == "start":
                async def _sim() -> None:
                    await asyncio.sleep(0.01)
                    await handle_audio_frame(b"stale_mid_motion", "sess-motion")
                    signal_capture_boundary("sess-motion")
                    await handle_audio_frame(b"clean_mcp_frame", "sess-motion")

                asyncio.create_task(_sim())

    class _FakeGateway:
        def __init__(self, esp32):
            self.esp32 = esp32

    esp32 = _FakeESP32()
    reg = EngineRegistry()
    reg.register(_DummyEngine())

    res = await listen_and_transcribe(
        {"duration_ms": 100, "motion": "face-only"},
        gateway=_FakeGateway(esp32),  # type: ignore[arg-type]
        registry=reg,
    )

    assert len(started_mid_motion_cid) == 1
    assert cleared_cids == started_mid_motion_cid
    assert decoded_batches == [[b"clean_mcp_frame"]]
    assert res["frame_count"] == 1
    assert not is_recording()


# --- Hardware lane & stdio_server tool routing -------------------------------


def test_hardware_lanes_for_wake_mode():
    assert _hardware_lane("self.audio.get_wake_mode") == "audio"
    assert _hardware_lane("self.audio.set_wake_mode") == "audio"


@pytest.mark.asyncio
async def test_stdio_server_exposes_and_routes_wake_mode(monkeypatch):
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
    for name in ("get_wake_mode", "set_wake_mode"):
        assert name in by_name
        assert "device_id" in by_name[name].inputSchema["properties"]

    set_wake_props = by_name["set_wake_mode"].inputSchema["properties"]
    assert set_wake_props["silence_timeout_ms"]["minimum"] == 300
    assert set_wake_props["silence_timeout_ms"]["maximum"] == 3000
    assert set_wake_props["max_capture_ms"]["minimum"] == 5000
    assert set_wake_props["max_capture_ms"]["maximum"] == 60000
    assert by_name["set_wake_mode"].inputSchema["required"] == ["mode"]

    await server.request_handlers[CallToolRequest](
        CallToolRequest(
            method="tools/call",
            params={"name": "get_wake_mode", "arguments": {}},
        )
    )
    await server.request_handlers[CallToolRequest](
        CallToolRequest(
            method="tools/call",
            params={"name": "set_wake_mode", "arguments": {"mode": "vad_gate"}},
        )
    )
    await server.request_handlers[CallToolRequest](
        CallToolRequest(
            method="tools/call",
            params={
                "name": "set_wake_mode",
                "arguments": {
                    "mode": "vad_gate",
                    "silence_timeout_ms": 1500,
                    "max_capture_ms": 30000,
                },
            },
        )
    )
    await server.request_handlers[CallToolRequest](
        CallToolRequest(
            method="tools/call",
            params={
                "name": "set_wake_mode",
                "arguments": {
                    "mode": "vad_gate",
                    "silence_timeout_ms": 1500,
                },
            },
        )
    )
    await stdio_server._dispatch_mcp_tool(
        "set_wake_mode",
        {"mode": "vad_gate", "silence_timeout_ms": None, "max_capture_ms": 45000},
        _FakeGateway(),
    )

    assert calls == [
        ("self.audio.get_wake_mode", {}),
        ("self.audio.set_wake_mode", {"mode": "vad_gate"}),
        (
            "self.audio.set_wake_mode",
            {
                "mode": "vad_gate",
                "silence_timeout_ms": 1500,
                "max_capture_ms": 30000,
            },
        ),
        (
            "self.audio.set_wake_mode",
            {"mode": "vad_gate", "silence_timeout_ms": 1500},
        ),
        (
            "self.audio.set_wake_mode",
            {"mode": "vad_gate", "max_capture_ms": 45000},
        ),
    ]


@pytest.mark.asyncio
async def test_vad_gate_probe_disabled_by_default_sends_zero_probes(monkeypatch):
    probes: list[dict[str, Any]] = []
    finals: list[dict[str, Any]] = []

    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_INITIAL_FRAMES", 2)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_STEP_FRAMES", 2)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_MIN_COOLDOWN_S", 0.0)

    async def _fake_probe(*args, **kwargs):
        probes.append(kwargs)
        return {"matched": True}

    async def _fake_push(*args, **kwargs):
        finals.append(kwargs)
        return True

    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_probe", _fake_probe)
    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_capture", _fake_push)

    mgr = ESP32Manager()
    await mgr.start(
        "127.0.0.1",
        0,
        audio_hook_url="http://test/hook",
        audio_hook_token="tok",
        # audio_hook_probe_enabled defaults to False
    )
    port = mgr._server.sockets[0].getsockname()[1]
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _complete_handshake(ws)
            await ws.send(
                json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"})
            )
            for _ in range(20):
                await asyncio.sleep(0.02)
                if is_vad_gate_recording():
                    break
            for i in range(5):
                await ws.send(bytes([i, i + 1]))
            await asyncio.sleep(0.05)
            await ws.send(json.dumps({"type": "listen", "state": "stop"}))
            for _ in range(20):
                await asyncio.sleep(0.02)
                if finals:
                    break
    finally:
        await mgr.stop()

    assert probes == []
    assert len(finals) == 1
    assert "listen_stage" not in finals[0]


@pytest.mark.asyncio
async def test_vad_gate_probe_opt_in_lifecycle_dedup_and_abort(monkeypatch):
    probes: list[dict[str, Any]] = []
    aborts: list[dict[str, Any]] = []
    finals: list[dict[str, Any]] = []
    probe_gate = asyncio.Event()
    probe_result = {"matched": False}

    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_INITIAL_FRAMES", 2)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_STEP_FRAMES", 2)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_MIN_COOLDOWN_S", 0.0)

    async def _fake_probe(url, token, frames, **kwargs):
        probes.append({"frames": list(frames), **kwargs})
        await probe_gate.wait()
        return dict(probe_result)

    async def _fake_abort(url, token, **kwargs):
        aborts.append(kwargs)
        return True

    async def _fake_push(url, token, frames, **kwargs):
        finals.append({"frames": list(frames), **kwargs})
        return True

    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_probe", _fake_probe)
    monkeypatch.setattr("stackchan_mcp.esp32_client.notify_audio_abort", _fake_abort)
    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_capture", _fake_push)

    mgr = ESP32Manager()
    await mgr.start(
        "127.0.0.1",
        0,
        audio_hook_url="http://test/hook",
        audio_hook_token="tok",
        audio_hook_probe_enabled=True,
    )
    port = mgr._server.sockets[0].getsockname()[1]
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _complete_handshake(ws)

            # Capture 1: Probe #1 stays in flight past frame 4 -> Probe #2 MUST NOT stack!
            await ws.send(
                json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"})
            )
            for _ in range(20):
                await asyncio.sleep(0.02)
                if is_vad_gate_recording():
                    break
            cid1 = recording_capture_id()
            for i in range(4):
                await ws.send(bytes([1, i]))
                await asyncio.sleep(0.01)
            assert len(probes) == 1
            assert len(probes[0]["frames"]) == 2
            assert probes[0]["capture_id"] == cid1

            # Release Probe #1 as matched=True -> frame 5 must NOT trigger Probe #2.
            probe_result["matched"] = True
            probe_gate.set()
            await asyncio.sleep(0.05)
            await ws.send(bytes([1, 99]))
            await asyncio.sleep(0.05)
            assert len(probes) == 1

            # listen.stop sends final with same capture_id and listen_stage="final"
            await ws.send(json.dumps({"type": "listen", "state": "stop"}))
            for _ in range(20):
                await asyncio.sleep(0.02)
                if finals:
                    break
            assert len(finals) == 1
            assert finals[0]["capture_id"] == cid1
            assert finals[0]["listen_stage"] == "final"
            assert len(finals[0]["frames"]) == 5

            # Capture 2: Probe #1 sent, then listen.abort -> cancels & notifies abort!
            probe_gate.clear()
            probe_result["matched"] = False
            await ws.send(
                json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"})
            )
            for _ in range(20):
                await asyncio.sleep(0.02)
                if is_vad_gate_recording():
                    break
            cid2 = recording_capture_id()
            await ws.send(bytes([2, 0]))
            await ws.send(bytes([2, 1]))
            await asyncio.sleep(0.05)
            assert len(probes) == 2
            await ws.send(json.dumps({"type": "listen", "state": "abort"}))
            for _ in range(20):
                await asyncio.sleep(0.02)
                if aborts:
                    break
            assert len(aborts) == 1
            assert aborts[0]["capture_id"] == cid2
    finally:
        await mgr.stop()


@pytest.mark.asyncio
async def test_vad_gate_rolling_probe_silence_skip_mid_hit_and_trim(monkeypatch):
    """Rolling probe continues past leading silence, trims matched prefix, and trims unmatched tails."""
    probes: list[dict[str, Any]] = []
    finals: list[dict[str, Any]] = []

    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_INITIAL_FRAMES", 4)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_STEP_FRAMES", 4)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_WINDOW_FRAMES", 6)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_SILENCE_KEEP_FRAMES", 2)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_LEAD_MARGIN_FRAMES", 1)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_MIN_COOLDOWN_S", 0.0)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_FINAL_UNMATCHED_OVERLAP_FRAMES", 3)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_FINAL_UNMATCHED_MAX_FRAMES", 6)

    probe_responses: list[dict[str, Any]] = [
        # Capture 1: 2 nonspeech rejects (like capture_id=480), then Probe #3 hits at offset 0.12s (2 frames)!
        {"matched": False, "nonspeech": True},
        {"matched": False, "nonspeech": True},
        {"matched": True, "wake_offset_sec": 0.12},
        # Capture 2: unmatched continuous livestream -> 3 misses, then listen.stop sends unchecked tail only
        {"matched": False, "nonspeech": False},
        {"matched": False, "nonspeech": False},
        {"matched": False, "nonspeech": False},
    ]

    async def _fake_probe(url, token, frames, **kwargs):
        idx = len(probes)
        probes.append({"frames": list(frames), **kwargs})
        return dict(probe_responses[idx])

    async def _fake_push(url, token, frames, **kwargs):
        finals.append({"frames": list(frames), **kwargs})
        return True

    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_probe", _fake_probe)
    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_capture", _fake_push)

    mgr = ESP32Manager()
    await mgr.start(
        "127.0.0.1",
        0,
        audio_hook_url="http://test/hook",
        audio_hook_token="tok",
        audio_hook_probe_enabled=True,
    )
    port = mgr._server.sockets[0].getsockname()[1]
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _complete_handshake(ws)

            # --- Capture 1: Leading silence -> Probe #1 (0..4), Probe #2 (2..8), Probe #3 (6..12) hits! ---
            await ws.send(json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"}))
            for _ in range(20):
                await asyncio.sleep(0.02)
                if is_vad_gate_recording():
                    break
            for i in range(15):
                await ws.send(bytes([10, i]))
                await asyncio.sleep(0.01)
            await ws.send(json.dumps({"type": "listen", "state": "stop"}))
            for _ in range(30):
                await asyncio.sleep(0.02)
                if len(finals) >= 1:
                    break

            assert len(probes) == 3
            # Probe #1: frames 0..4 (window_start_ms=0)
            assert probes[0]["window_start_ms"] == 0
            assert [f[1] for f in probes[0]["frames"]] == [0, 1, 2, 3]
            # Probe #2: silence_floor advanced to 4-2=2 -> frames 2..8
            assert probes[1]["window_start_ms"] == 120
            assert probes[1]["frames"][0][1] == 2
            # Probe #3: silence_floor advanced to 8-2=6 -> frames 6..12 -> matched at offset 2f - 1f margin = frame 7!
            assert probes[2]["window_start_ms"] == 360
            assert probes[2]["frames"][0][1] == 6
            # Final trimmed to start at frame 7 (frames 7..14) with trimmed=True!
            assert finals[0].get("trimmed") is True
            assert [f[1] for f in finals[0]["frames"]] == list(range(7, 15))

            # --- Capture 2: Unmatched 14-frame capture sends recent unchecked tail ---
            await ws.send(json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"}))
            for _ in range(20):
                await asyncio.sleep(0.02)
                if is_vad_gate_recording():
                    break
            for i in range(14):
                await ws.send(bytes([20, i]))
                await asyncio.sleep(0.01)
            await ws.send(json.dumps({"type": "listen", "state": "stop"}))
            for _ in range(30):
                await asyncio.sleep(0.02)
                if len(finals) >= 2:
                    break

            assert len(probes) == 6
            assert finals[1].get("trimmed") is not True
            assert finals[1].get("window_start_ms", 0) > 0
            assert finals[1]["frames"][-1][1] == 13
            assert len(finals[1]["frames"]) < 14
    finally:
        await mgr.stop()


@pytest.mark.asyncio
async def test_vad_gate_final_awaits_in_flight_probe_and_preserves_full_audio_on_timeout_or_error(
    monkeypatch,
):
    """P1-1 regression: listen.stop awaits in-flight probe; timeout or None probe never chops raw_frames."""
    finals: list[dict[str, Any]] = []
    mode_ref = ["settle_hit"]
    gate = asyncio.Event()

    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_INITIAL_FRAMES", 4)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_STEP_FRAMES", 20)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_LEAD_MARGIN_FRAMES", 1)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_PROBE_MIN_COOLDOWN_S", 0.0)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_FINAL_UNMATCHED_MAX_FRAMES", 4)
    monkeypatch.setattr("stackchan_mcp.esp32_client._VAD_FINAL_PROBE_WAIT_S", 0.15)

    async def _fake_probe(url, token, frames, **kwargs):
        if mode_ref[0] == "settle_hit":
            await asyncio.sleep(0.05)
            return {"matched": True, "wake_offset_sec": 0.18}
        if mode_ref[0] == "hang":
            await gate.wait()
            return {"matched": True, "wake_offset_sec": 0.06}
        return None

    async def _fake_push(url, token, frames, **kwargs):
        finals.append({"frames": list(frames), **kwargs})
        return True

    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_probe", _fake_probe)
    monkeypatch.setattr("stackchan_mcp.esp32_client.push_audio_capture", _fake_push)

    mgr = ESP32Manager()
    await mgr.start(
        "127.0.0.1",
        0,
        audio_hook_url="http://test/hook",
        audio_hook_token="tok",
        audio_hook_probe_enabled=True,
    )
    port = mgr._server.sockets[0].getsockname()[1]
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _complete_handshake(ws)

            # 1. In-flight probe settles as HIT after listen.stop -> trims at frame 3 - 1 = 2!
            mode_ref[0] = "settle_hit"
            await ws.send(json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"}))
            for _ in range(20):
                await asyncio.sleep(0.01)
                if is_vad_gate_recording():
                    break
            for i in range(6):
                await ws.send(bytes([1, i]))
            await ws.send(json.dumps({"type": "listen", "state": "stop"}))
            for _ in range(40):
                await asyncio.sleep(0.02)
                if len(finals) >= 1:
                    break
            assert finals[0].get("trimmed") is True
            assert [f[1] for f in finals[0]["frames"]] == [2, 3, 4, 5]

            # 2. In-flight probe hangs past _VAD_FINAL_PROBE_WAIT_S -> must NOT chop raw_frames!
            mode_ref[0] = "hang"
            await ws.send(json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"}))
            for _ in range(20):
                await asyncio.sleep(0.01)
                if is_vad_gate_recording():
                    break
            for i in range(8):
                await ws.send(bytes([2, i]))
            await ws.send(json.dumps({"type": "listen", "state": "stop"}))
            for _ in range(40):
                await asyncio.sleep(0.02)
                if len(finals) >= 2:
                    break
            gate.set()
            assert finals[1].get("trimmed") is not True
            assert "window_start_ms" not in finals[1]
            assert [f[1] for f in finals[1]["frames"]] == list(range(8))

            # 3. Probe fails (returns None) on 8-frame capture (> MAX_FRAMES=4) -> must NOT chop!
            mode_ref[0] = "error"
            await ws.send(json.dumps({"type": "listen", "state": "start", "mode": "vad_gate"}))
            for _ in range(20):
                await asyncio.sleep(0.01)
                if is_vad_gate_recording():
                    break
            for i in range(8):
                await ws.send(bytes([3, i]))
            await asyncio.sleep(0.05)
            await ws.send(json.dumps({"type": "listen", "state": "stop"}))
            for _ in range(40):
                await asyncio.sleep(0.02)
                if len(finals) >= 3:
                    break
            assert finals[2].get("trimmed") is not True
            assert "window_start_ms" not in finals[2]
            assert [f[1] for f in finals[2]["frames"]] == list(range(8))
    finally:
        gate.set()
        await mgr.stop()
