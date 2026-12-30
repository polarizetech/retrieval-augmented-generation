"""The stdio bridge: local clients reach the one shared HTTP gateway with the local token."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import uvicorn
from mcp.types import CallToolResult

from research_mcp import bridge, gateway

KEY = "correct horse battery staple access key"
LOCAL = "a-local-bridge-token-that-is-long-enough-123"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def shared_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The public-mode HTTP gateway, served for real on a loopback port."""
    monkeypatch.setenv("PIPELINE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MCP_PUBLIC_URL", "https://mcp.example.org/research")
    monkeypatch.setenv("MCP_RESOURCE_PATH", "")
    monkeypatch.setenv("MCP_OAUTH_ACCESS_KEY", KEY)
    monkeypatch.setenv("MCP_OAUTH_STATE", str(tmp_path / "oauth.sqlite"))
    monkeypatch.setenv("MCP_TOKEN", LOCAL)
    config = tmp_path / "gateway.json"
    config.write_text(json.dumps({"upstreams": {}}))
    port = _free_port()
    server, _ = gateway.build_server(config, "127.0.0.1", port, tmp_path / "token", http=True)
    app = gateway.LocalOnly(server.streamable_http_app(), LOCAL)
    running = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    for _ in range(100):
        if running.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/"
    running.should_exit = True
    thread.join(timeout=5)


def test_the_bridge_passes_tools_and_instructions_through(shared_gateway: str) -> None:
    async def go() -> None:
        upstream = bridge.Upstream(shared_gateway, LOCAL)
        info = await upstream.initialize()
        assert "Evidence-first" in info["instructions"]
        names = {t.name for t in await upstream.list_tools()}
        assert {"gateway_status", "rag__retrieve_evidence"} <= names
        status = await upstream.call_tool("gateway_status", {})
        assert not status.isError

    asyncio.run(go())


def test_a_wrong_token_is_reported_not_crashed(shared_gateway: str) -> None:
    async def go() -> None:
        upstream = bridge.Upstream(shared_gateway, LOCAL + "x")
        result = await upstream.call_tool("gateway_status", {})
        assert result.isError
        assert "HTTP 401" in result.content[0].text  # type: ignore[union-attr]

    asyncio.run(go())


def test_a_gateway_that_is_down_fails_one_call_only() -> None:
    async def go() -> None:
        upstream = bridge.Upstream(f"http://127.0.0.1:{_free_port()}/", LOCAL)
        result = await upstream.call_tool("gateway_status", {})
        assert result.isError
        assert "not reachable" in result.content[0].text  # type: ignore[union-attr]

    asyncio.run(go())


def test_the_bridge_names_the_machine_a_remote_gateway_runs_on() -> None:
    remote = bridge.restart_advice("https://research-rag.example.ts.net:8891/token/mcp")
    assert remote == "restart it on research-rag.example.ts.net, where it runs"
    assert bridge.restart_advice("http://127.0.0.1:8891/mcp").startswith("restart it: `")


OLD = "an-old-path-token-that-was-replaced-000000"
NEW = "a-new-path-token-that-replaced-it-11111111"


def _path_token_gateway(seen: list[str]) -> httpx.AsyncClient:
    """A gateway that serves only the path with the new token."""

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.url.path} {request.headers['Authorization']}")
        if request.url.path != f"/{NEW}/mcp":
            return httpx.Response(404, text=f"no route /{OLD}/mcp")
        result = {"content": [{"type": "text", "text": "ok"}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": result})

    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


def _text(result: CallToolResult) -> str:
    return result.content[0].text  # type: ignore[union-attr]


def _stale_upstream(token_file: Path, seen: list[str]) -> bridge.Upstream:
    url = f"https://gateway.example:8891/{OLD}/mcp"
    return bridge.Upstream(url, OLD, _path_token_gateway(seen), token_file=token_file)


def test_a_replaced_token_is_reread_and_the_call_retried_once(tmp_path: Path) -> None:
    token_file = tmp_path / "token"
    token_file.write_text(f"{NEW}\n")
    seen: list[str] = []

    async def go() -> None:
        upstream = _stale_upstream(token_file, seen)
        assert _text(await upstream.call_tool("gateway_status", {})) == "ok"
        assert _text(await upstream.call_tool("gateway_status", {})) == "ok"

    asyncio.run(go())
    fresh = f"/{NEW}/mcp Bearer {NEW}"
    assert seen == [f"/{OLD}/mcp Bearer {OLD}", fresh, fresh]


def test_calls_that_meet_the_old_token_together_both_succeed(tmp_path: Path) -> None:
    token_file = tmp_path / "token"
    token_file.write_text(NEW)

    async def go() -> None:
        upstream = _stale_upstream(token_file, [])
        results = await asyncio.gather(
            upstream.call_tool("gateway_status", {}), upstream.call_tool("gateway_status", {})
        )
        assert [_text(r) for r in results] == ["ok", "ok"]

    asyncio.run(go())


@pytest.mark.parametrize("content", [OLD, "", None])
def test_without_a_new_token_a_404_is_reported_once(tmp_path: Path, content: str | None) -> None:
    token_file = tmp_path / "token"
    if content is not None:
        token_file.write_text(content)
    seen: list[str] = []

    async def go() -> None:
        result = await _stale_upstream(token_file, seen).call_tool("gateway_status", {})
        assert result.isError
        assert "https://gateway.example:8891 answered HTTP 404" in _text(result)
        assert OLD not in _text(result)

    asyncio.run(go())
    assert len(seen) == 1
    assert (token_file.read_text() if token_file.exists() else None) == content


def test_no_error_shows_the_token() -> None:
    url = f"https://gateway.example:8891/{OLD}/mcp"

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    def complain(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"message": f"bad path {request.url.path}"}})

    async def go() -> None:
        for handler in (refuse, complain):
            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            result = await bridge.Upstream(url, OLD, http).call_tool("gateway_status", {})
            assert result.isError
            assert OLD not in result.model_dump_json()
            assert "<token>" in _text(result)

    asyncio.run(go())
