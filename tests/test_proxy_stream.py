"""SSE-level tests for the proxy streaming path (v0.2.0 boundary-flush fixes
plus the v0.3.0 request error paths, passthrough fidelity, and metrics epilogue).

Drives ``create_app`` through ``httpx.ASGITransport`` against a scripted fake
upstream, verifying at the wire level that tool-call chunks flush at MTP
decode-window boundaries (never after ``data: [DONE]``), that the re-framed
stream is spec-conformant SSE, and that scheduler state resets per request.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import time
from contextlib import suppress
from typing import Any

import httpx
import pytest

from mtp_align import proxy as proxy_mod
from fake_upstream import (
    make_config,
    post_completion,
    sse_line,
    tool_call_fragment,
    tool_call_line,
)


def _data_lines(body: str) -> list[str]:
    return [line for line in body.split("\n") if line.startswith("data:")]


def _events(body: str) -> list[str]:
    return [event for event in body.split("\n\n") if event.strip()]


def _error_payload(event: str) -> dict[str, Any]:
    return json.loads(event[len("data:"):].strip())


def _finish_reason_line(reason: str = "tool_calls") -> str:
    return "data: " + json.dumps(
        {"choices": [{"delta": {}, "finish_reason": reason}]}
    )


class _ScriptedUpstreamStream:
    """Async stream context replaying scripted lines, optionally pausing mid-body."""

    def __init__(
        self,
        before: list[str],
        after: list[str] | tuple[str, ...] = (),
        *,
        reached: asyncio.Event | None = None,
        release: asyncio.Event | None = None,
        status_code: int = 200,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {"content-type": "application/json"}
        self._before = list(before)
        self._after = list(after)
        self._reached = reached
        self._release = release
        self._body = body

    async def __aenter__(self) -> "_ScriptedUpstreamStream":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def aread(self) -> bytes:
        return self._body

    async def aiter_lines(self):
        for line in self._before:
            yield line
        if self._release is not None:
            assert self._reached is not None
            self._reached.set()
            await self._release.wait()
        for line in self._after:
            yield line


class _QueueClient:
    """Client context whose stream() returns the next scripted stream."""

    def __init__(self, streams: list[Any]) -> None:
        self._streams = streams

    async def __aenter__(self) -> "_QueueClient":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def stream(self, method: str, url: str, json: Any = None) -> Any:
        return self._streams.pop(0)


class _ScriptedHttpx:
    """Stands in for the httpx module, serving a queue of scripted streams."""

    def __init__(self, streams: list[Any]) -> None:
        self._streams = list(streams)

    def AsyncClient(self, **kwargs: Any) -> _QueueClient:
        return _QueueClient(self._streams)


async def _post_with_shim(
    app: Any, monkeypatch: pytest.MonkeyPatch, shim: Any
) -> httpx.Response:
    monkeypatch.setattr(proxy_mod, "httpx", shim)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [], "stream": True},
        )


async def _get_health(app: Any) -> dict[str, Any]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return (await client.get("/health")).json()


async def test_tool_call_flushes_at_window_boundary_before_done(monkeypatch):
    """A tool call deferred mid-window flushes at the next boundary, before [DONE]."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "ab"}),  # tokens 1-2
        sse_line({"content": "cd"}),  # tokens 3-4 -> window-1 boundary
        tool_call_line(),             # queued at the start of window 2
        sse_line({"content": "e"}),   # token 5
        sse_line({"content": "fgh"}), # tokens 6-8 -> window-2 boundary: flush here
        "data: [DONE]",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    body = resp.text
    out = _data_lines(body)
    tool_idx = next(i for i, line in enumerate(out) if "tool_calls" in line)
    done_idx = out.index("data: [DONE]")
    # the tool call is released at the token-8 boundary: after the token-7/8
    # content chunk, and always before [DONE] where clients stop parsing
    assert out.index(sse_line({"content": "e"})) < tool_idx
    assert tool_idx < out.index(sse_line({"content": "fgh"}))
    assert tool_idx < done_idx


async def test_tool_call_without_later_boundary_drains_before_done(monkeypatch):
    """A tool call whose window never completes still drains before [DONE]."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "abcd"}),  # tokens 1-4 -> boundary
        tool_call_line(),               # token 5, mid-window
        sse_line({"content": "ef"}),    # tokens 6-7, no boundary reached
        "data: [DONE]",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    out = _data_lines(resp.text)
    assert out.index("data: [DONE]") == len(out) - 1
    assert "tool_calls" in out[-2]


async def test_eager_policy_forwards_tool_chunks_immediately(monkeypatch):
    """Eager policy trades alignment for latency: no deferral, in-order passthrough."""
    app = proxy_mod.create_app(make_config(flush_policy="eager"))
    lines = [
        sse_line({"content": "ab"}),
        tool_call_line(),
        sse_line({"content": "cd"}),
        "data: [DONE]",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    out = _data_lines(resp.text)
    assert out[1] == tool_call_line()  # forwarded in place, in original order


async def test_output_frames_sse_events_with_blank_lines(monkeypatch):
    """Every data event is terminated by a blank line (WHATWG SSE)."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "ab"}),
        sse_line({"content": "cd"}),
        tool_call_line(),
        "data: [DONE]",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    events = [event for event in resp.text.split("\n\n") if event.strip()]
    assert len(events) == 4
    assert all(event.startswith("data:") for event in events)
    assert resp.text.endswith("data: [DONE]\n\n")


async def test_scheduler_state_resets_between_requests(monkeypatch):
    """Each request is a fresh decode stream: identical scripts, identical output."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "ab"}),  # tokens 1-2
        sse_line({"content": "cd"}),  # tokens 3-4 -> boundary
        tool_call_line(),             # queued mid window 2
        sse_line({"content": "ef"}),  # tokens 5-6, window left mid-position
        "data: [DONE]",
    ]
    first = (await post_completion(app, monkeypatch, lines)).text
    # ab(2) + cd(2) + tool chunk(1) + ef(2) = 7 decoded tokens, window mid-position
    assert app.state.scheduler.tokens_seen() == 7

    second = (await post_completion(app, monkeypatch, lines)).text
    # without the per-request reset the second stream would inherit the
    # mid-window position and flush the tool call a window early — no drift
    assert second == first
    assert app.state.scheduler.tokens_seen() == 7


async def test_boundary_flush_clears_scheduler_batch(monkeypatch):
    """Draining the buffer also releases the scheduler's queued batch."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "abcd"}),  # tokens 1-4
        tool_call_line(),               # queued
        sse_line({"content": "efgh"}),  # tokens 5-8 -> boundary flush
        "data: [DONE]",
    ]
    await post_completion(app, monkeypatch, lines)
    assert app.state.scheduler.batch.pending == []


async def test_metrics_collector_is_driven_by_decoded_tokens(monkeypatch):
    """The live metrics collector sees one token per decoded content token."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "abcd"}),
        sse_line({"content": "ef"}),
        "data: [DONE]",
    ]
    await post_completion(app, monkeypatch, lines)
    assert app.state.metrics.sample().tokens == 6


# --- v0.3.0: request error paths, passthrough fidelity, metrics epilogue ---


class _UpstreamResp:
    """Minimal stand-in for an httpx.Response in the passthrough path."""

    def __init__(self, status_code: int, content: bytes, headers: dict):
        self.status_code = status_code
        self.content = content
        self.headers = headers


class _PassthroughClient:
    """Client shim whose non-stream request() returns a scripted response."""

    def __init__(self, resp: _UpstreamResp) -> None:
        self._resp = resp

    async def __aenter__(self) -> "_PassthroughClient":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def request(self, method: str, url: str, content=None, headers=None, params=None):
        return self._resp


class _PassthroughShim:
    def __init__(self, resp: _UpstreamResp) -> None:
        self.AsyncClient = lambda **kwargs: _PassthroughClient(resp)  # noqa: E731


async def test_malformed_request_body_returns_400_not_500(monkeypatch):
    """A non-JSON request body answers a plain 400, not a raw 500 traceback."""
    app = proxy_mod.create_app(make_config())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/v1/chat/completions",
            content=b"{not json",
            headers={"content-type": "application/json"},
        )
    assert resp.status_code == 400
    assert "error" in resp.json()


async def test_passthrough_forwards_non_json_upstream_response_verbatim(monkeypatch):
    """Non-JSON upstream bodies pass through with status and content-type kept."""
    app = proxy_mod.create_app(make_config())
    upstream = _UpstreamResp(
        503, b"model loading, try again", {"content-type": "text/plain"}
    )
    monkeypatch.setattr(proxy_mod, "httpx", _PassthroughShim(upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/v1/models")
    assert resp.status_code == 503
    assert resp.text == "model loading, try again"
    assert resp.headers["content-type"].startswith("text/plain")


async def test_final_metrics_line_always_emitted(monkeypatch):
    """Even a completion inside one metrics interval logs one summary line."""
    app = proxy_mod.create_app(make_config())
    stream = io.StringIO()
    app.state.metrics.stream = stream
    await post_completion(app, monkeypatch, [sse_line({"content": "ab"}), "data: [DONE]"])
    assert "tokens=" in stream.getvalue()


class _PausingStreamCtx:
    """Stream shim that pauses after replaying ``lines``, mid-window."""

    status_code = 200
    lines: list[str] = []
    reached: asyncio.Event
    release: asyncio.Event

    async def __aenter__(self) -> "_PausingStreamCtx":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def aread(self) -> bytes:
        return b""

    async def aiter_lines(self):
        for line in type(self).lines:
            yield line
        type(self).reached.set()
        await type(self).release.wait()
        yield "data: [DONE]"


class _PausingClientCtx:
    def __init__(self) -> None:
        self._ctx = _PausingStreamCtx()

    async def __aenter__(self) -> "_PausingClientCtx":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def stream(self, method: str, url: str, json: Any = None) -> _PausingStreamCtx:
        return self._ctx


async def test_health_reports_pending_batch_midstream(monkeypatch):
    """/health exposes the deferred batch while a stream holds it mid-window."""
    app = proxy_mod.create_app(make_config())
    _PausingStreamCtx.lines = [
        sse_line({"content": "ab"}),  # tokens 1-2
        tool_call_line(),             # queued mid window 2
    ]
    _PausingStreamCtx.reached = asyncio.Event()
    _PausingStreamCtx.release = asyncio.Event()

    class _Shim:
        def __init__(self) -> None:
            self.AsyncClient = lambda **kwargs: _PausingClientCtx()  # noqa: E731

    monkeypatch.setattr(proxy_mod, "httpx", _Shim())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        task = asyncio.create_task(
            client.post("/v1/chat/completions", json={"model": "m", "messages": []})
        )
        await asyncio.wait_for(_PausingStreamCtx.reached.wait(), timeout=5)
        health = (await client.get("/health")).json()
        assert health["pending_count"] == 1
        assert health["pending_tool_calls"] == ["search"]
        _PausingStreamCtx.release.set()
        resp = await asyncio.wait_for(task, timeout=5)
        assert resp.status_code == 200
        # the end-of-stream drain releases the batch: /health is empty again
        health = (await client.get("/health")).json()
        assert health["pending_count"] == 0
        assert health["pending_tool_calls"] == []


# --- v0.4.0: fragmented tool calls and upstream stream failures ---


async def test_fragmented_tool_call_is_one_pending_call(monkeypatch):
    """Three SSE deltas of one call report one pending call with its name."""
    app = proxy_mod.create_app(make_config(window_size=16))
    _PausingStreamCtx.lines = [
        sse_line({"content": "ab"}),
        tool_call_fragment("", name="search"),   # fragment 1 carries the name
        tool_call_fragment('{"q":'),             # fragment 2: arguments only
        tool_call_fragment('"x"}'),              # fragment 3: arguments only
    ]
    _PausingStreamCtx.reached = asyncio.Event()
    _PausingStreamCtx.release = asyncio.Event()

    class _Shim:
        def __init__(self) -> None:
            self.AsyncClient = lambda **kwargs: _PausingClientCtx()  # noqa: E731

    monkeypatch.setattr(proxy_mod, "httpx", _Shim())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        task = asyncio.create_task(
            client.post("/v1/chat/completions", json={"model": "m", "messages": []})
        )
        await asyncio.wait_for(_PausingStreamCtx.reached.wait(), timeout=5)
        health = (await client.get("/health")).json()
        assert health["pending_count"] == 1
        assert health["pending_tool_calls"] == ["search"]
        _PausingStreamCtx.release.set()
        resp = await asyncio.wait_for(task, timeout=5)
        assert resp.status_code == 200


async def test_fragmented_tool_call_waits_for_the_window_boundary(monkeypatch):
    """Ten fragments of one call must not trip max_batch into a mid-window flush."""
    app = proxy_mod.create_app(make_config(window_size=16))
    lines = [sse_line({"content": "ab"})]              # tokens 1-2
    lines.append(tool_call_fragment("", name="search"))
    lines += [tool_call_fragment(f'"f{i}"') for i in range(9)]  # tokens 3-12
    lines.append(sse_line({"content": "cd"}))          # tokens 13-14, no boundary
    lines.append("data: [DONE]")

    resp = await post_completion(app, monkeypatch, lines)
    out = _data_lines(resp.text)
    assert out.index(sse_line({"content": "cd"})) < next(
        i for i, line in enumerate(out) if "tool_calls" in line
    )
    assert out.index("data: [DONE]") == len(out) - 1
    assert app.state.scheduler._interrupts == []  # noqa: SLF001


class _ConnectFailingClient:
    """Client shim whose connect fails, as an unreachable upstream does."""

    def __init__(self, **kwargs: Any) -> None:
        pass

    async def __aenter__(self) -> "_ConnectFailingClient":
        raise httpx.ConnectError("All connection attempts failed")

    async def __aexit__(self, *exc: object) -> bool:
        return False


async def test_unreachable_upstream_answers_with_sse_error(monkeypatch):
    """A failed upstream connection becomes one parseable SSE error, not a crash."""
    app = proxy_mod.create_app(make_config())
    stream = io.StringIO()
    app.state.metrics.stream = stream

    class _Shim:
        def __init__(self) -> None:
            self.AsyncClient = lambda **kwargs: _ConnectFailingClient(**kwargs)  # noqa: E731

    monkeypatch.setattr(proxy_mod, "httpx", _Shim())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post("/v1/chat/completions", json={"model": "m", "messages": []})

    events = [event for event in resp.text.split("\n\n") if event.strip()]
    error_events = [event for event in events if '"error"' in event]
    assert len(error_events) == 1
    assert _error_payload(error_events[0])["error"]["upstream_status"] == 502
    assert events[-1] == "data: [DONE]"
    assert "tokens=" in stream.getvalue()  # the metrics epilogue still ran


# --- v0.5.0: finish_reason ordering, isolation, error cleanup, SSE framing,
# timeouts, upstream status fidelity, and malformed payloads ---


async def test_tool_call_flushes_before_finish_reason_chunk(monkeypatch):
    """A terminal finish_reason chunk is a flush point for deferred tool calls."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "a"}),
        tool_call_line(name="lookup"),
        _finish_reason_line("tool_calls"),
        "data: [DONE]",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    out = _data_lines(resp.text)
    assert out == lines
    finish_idx = out.index(_finish_reason_line("tool_calls"))
    tool_idx = next(i for i, line in enumerate(out) if "tool_calls" in line)
    assert tool_idx < finish_idx
    assert out.index("data: [DONE]") == len(out) - 1


async def test_finish_reason_control_at_window_boundary_keeps_order(monkeypatch):
    """With window_size=2 the tool call reaches a boundary and order is unchanged."""
    app = proxy_mod.create_app(make_config(window_size=2))
    lines = [
        sse_line({"content": "a"}),
        tool_call_line(name="lookup"),
        _finish_reason_line("tool_calls"),
        "data: [DONE]",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    assert _data_lines(resp.text) == lines


async def test_finish_reason_with_empty_tool_buffer_emits_once(monkeypatch):
    """No extra empty SSE event is emitted when nothing is buffered."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "ab"}),
        _finish_reason_line("stop"),
        "data: [DONE]",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    assert _events(resp.text) == [
        sse_line({"content": "ab"}),
        _finish_reason_line("stop"),
        "data: [DONE]",
    ]


async def test_overlapping_requests_have_isolated_scheduler_and_metrics(monkeypatch):
    """Starting B while A is paused never resets A's window, batch, or metrics."""
    app = proxy_mod.create_app(make_config())
    summary = io.StringIO()
    app.state.metrics.stream = summary
    reached = asyncio.Event()
    release = asyncio.Event()
    stream_a = _ScriptedUpstreamStream(
        [sse_line({"content": "ab"}), tool_call_line()],
        [sse_line({"content": "cd"}), "data: [DONE]"],
        reached=reached,
        release=release,
    )
    stream_b = _ScriptedUpstreamStream(
        [sse_line({"content": "wxyz"}), "data: [DONE]"]
    )
    monkeypatch.setattr(proxy_mod, "httpx", _ScriptedHttpx([stream_a, stream_b]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        task_a = asyncio.create_task(
            client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [], "stream": True},
            )
        )
        await asyncio.wait_for(reached.wait(), timeout=5)

        # A is paused mid-window: 2 content tokens + 1 tool-chunk token
        health = (await client.get("/health")).json()
        assert health["tokens_seen"] == 3
        assert health["pending_count"] == 1
        assert health["pending_tool_calls"] == ["search"]

        resp_b = await client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [], "stream": True},
        )
        release.set()
        resp_a = await asyncio.wait_for(task_a, timeout=5)

    assert _data_lines(resp_a.text) == [
        sse_line({"content": "ab"}),
        tool_call_line(),
        sse_line({"content": "cd"}),
        "data: [DONE]",
    ]
    assert _data_lines(resp_b.text) == [
        sse_line({"content": "wxyz"}),
        "data: [DONE]",
    ]
    lines = [line for line in summary.getvalue().splitlines() if "tokens=" in line]
    # both requests end with their own forced summary; B finishes first, then A
    assert len(lines) >= 2
    assert "tokens=4 " in lines[-2]
    assert "tokens=5 " in lines[-1]
    assert not any("tokens=9 " in line for line in lines)


class _FailingStreamCtx(_ScriptedUpstreamStream):
    """Yields scripted lines then raises an httpx stream error."""

    def __init__(self, lines: list[str], exc: Exception) -> None:
        super().__init__(lines)
        self._exc = exc

    async def aiter_lines(self):
        for line in self._before:
            yield line
        raise self._exc


async def test_midstream_read_error_drains_tool_call_and_clears_pending(monkeypatch):
    """A mid-stream ReadError yields buffered tool calls before one 502 error frame."""
    app = proxy_mod.create_app(make_config())
    stream = io.StringIO()
    app.state.metrics.stream = stream
    ctx = _FailingStreamCtx(
        [sse_line({"content": "ab"}), tool_call_line()],
        httpx.ReadError("connection reset by peer"),
    )
    resp = await _post_with_shim(app, monkeypatch, _ScriptedHttpx([ctx]))
    out = _data_lines(resp.text)
    error_idx = next(i for i, line in enumerate(out) if '"error"' in line)
    tool_idx = next(i for i, line in enumerate(out) if "tool_calls" in line)
    assert tool_idx < error_idx
    assert not any("tool_calls" in line for line in out[error_idx:])
    assert out[0] == sse_line({"content": "ab"})
    assert out.count("data: [DONE]") == 1
    assert out[-1] == "data: [DONE]"
    assert _error_payload(out[error_idx])["error"]["upstream_status"] == 502

    health = await _get_health(app)
    assert app.state.scheduler.batch.pending == []
    assert health["pending_count"] == 0
    assert health["pending_tool_calls"] == []
    assert "tokens=" in stream.getvalue()


async def test_clean_stream_end_without_done_drains_tool_call_and_clears_pending(monkeypatch):
    """A clean upstream end without [DONE] still emits the tool call and clears state."""
    app = proxy_mod.create_app(make_config())
    ctx = _ScriptedUpstreamStream(
        [sse_line({"content": "ab"}), tool_call_line()]
    )
    resp = await _post_with_shim(app, monkeypatch, _ScriptedHttpx([ctx]))
    assert _data_lines(resp.text) == [
        sse_line({"content": "ab"}),
        tool_call_line(),
    ]
    health = await _get_health(app)
    assert app.state.scheduler.batch.pending == []
    assert health["pending_count"] == 0
    assert health["pending_tool_calls"] == []


async def test_cancelled_stream_clears_pending_without_emitting_frames(monkeypatch):
    """Cancellation discards buffered chunks and leaves no stale pending entry."""
    app = proxy_mod.create_app(make_config())
    reached = asyncio.Event()
    release = asyncio.Event()
    ctx = _ScriptedUpstreamStream(
        [sse_line({"content": "ab"}), tool_call_line()],
        ["data: [DONE]"],
        reached=reached,
        release=release,
    )
    monkeypatch.setattr(proxy_mod, "httpx", _ScriptedHttpx([ctx]))

    messages: list[dict[str, Any]] = []
    request_sent = False
    payload = json.dumps({"model": "m", "messages": [], "stream": True}).encode()

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"host", b"testserver"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(reached.wait(), timeout=5)
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    body = b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )
    assert b"tool_calls" not in body
    assert app.state.scheduler.batch.pending == []


async def test_multiline_sse_event_joined_and_accounted(monkeypatch):
    """A JSON payload split across data lines is one event, joined with LF."""
    app = proxy_mod.create_app(make_config())
    lines = [
        'data: {"choices":',
        'data: [{"delta":{"content":"a"}}]}',
        "",
        "data: [DONE]",
        "",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    events = _events(resp.text)
    assert len(events) == 2
    values = []
    for line in events[0].split("\n"):
        assert line.startswith("data:")
        value = line[5:]
        if value.startswith(" "):
            value = value[1:]
        values.append(value)
    joined = "\n".join(values)
    assert joined == '{"choices":\n[{"delta":{"content":"a"}}]}'
    assert json.loads(joined) == {"choices": [{"delta": {"content": "a"}}]}
    assert events[1] == "data: [DONE]"
    assert app.state.scheduler.tokens_seen() == 1


async def test_single_line_sse_event_framing_unchanged(monkeypatch):
    """A single-line event keeps byte-identical framing."""
    app = proxy_mod.create_app(make_config())
    line = sse_line({"content": "a"})
    lines = [line, "", "data: [DONE]", ""]
    resp = await post_completion(app, monkeypatch, lines)
    assert resp.text == line + "\n\n" + "data: [DONE]\n\n"
    assert app.state.scheduler.tokens_seen() == 1


async def test_multiline_tool_call_event_queues_one_pending_call(monkeypatch):
    """A tool_call split across data lines is one queued call and one event."""
    app = proxy_mod.create_app(make_config())
    reached = asyncio.Event()
    release = asyncio.Event()
    tool_event_lines = [
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,',
        'data: "function":{"name":"search","arguments":"{}"}}]}}]}',
    ]
    ctx = _ScriptedUpstreamStream(
        tool_event_lines,
        ["data: [DONE]"],
        reached=reached,
        release=release,
    )
    monkeypatch.setattr(proxy_mod, "httpx", _ScriptedHttpx([ctx]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        task = asyncio.create_task(
            client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [], "stream": True},
            )
        )
        await asyncio.wait_for(reached.wait(), timeout=5)
        health = (await client.get("/health")).json()
        assert health["pending_count"] == 1
        assert health["pending_tool_calls"] == ["search"]
        release.set()
        resp = await asyncio.wait_for(task, timeout=5)

    events = _events(resp.text)
    assert len(events) == 2
    assert events[0] == "\n".join(tool_event_lines)
    assert events[1] == "data: [DONE]"
    assert app.state.scheduler.tokens_seen() == 1
    assert app.state.scheduler.batch.pending == []


async def test_event_metadata_lines_stay_attached_to_payload(monkeypatch):
    """event/id/retry/comment lines remain part of their single data event."""
    app = proxy_mod.create_app(make_config())
    metadata = [": keepalive", "event: message", "id: 1", "retry: 1000"]
    lines = [*metadata, sse_line({"content": "a"}), "", "data: [DONE]", ""]
    resp = await post_completion(app, monkeypatch, lines)
    events = _events(resp.text)
    assert events[0] == "\n".join([*metadata, sse_line({"content": "a"})])
    assert events[1] == "data: [DONE]"
    assert app.state.scheduler.tokens_seen() == 1


async def test_event_metadata_after_data_stays_in_single_event(monkeypatch):
    """Metadata lines following the data line stay in the same SSE event."""
    app = proxy_mod.create_app(make_config())
    payload = sse_line({"content": "a"})
    trailing = ["id: 7", "retry: 1000", ": note"]
    lines = [payload, *trailing, "", "data: [DONE]", ""]
    resp = await post_completion(app, monkeypatch, lines)
    assert resp.text == (
        "\n".join([payload, *trailing]) + "\n\ndata: [DONE]\n\n"
    )
    assert app.state.scheduler.tokens_seen() == 1


class _CaptureClient:
    """Client context capturing the timeout passed by the proxy."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    async def __aenter__(self) -> "_CaptureClient":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def stream(self, method: str, url: str, json: Any = None) -> Any:
        return self._stream


class _CaptureHttpx:
    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self.timeouts: list[Any] = []

    def AsyncClient(self, **kwargs: Any) -> _CaptureClient:
        self.timeouts.append(kwargs.get("timeout"))
        return _CaptureClient(self._stream)


class _PassthroughCaptureShim:
    def __init__(self, resp: _UpstreamResp) -> None:
        self._resp = resp
        self.timeouts: list[Any] = []

    def AsyncClient(self, **kwargs: Any) -> _PassthroughClient:
        self.timeouts.append(kwargs.get("timeout"))
        return _PassthroughClient(self._resp)


async def test_streaming_client_receives_finite_timeout(monkeypatch):
    """The streaming route passes a finite httpx.Timeout, never timeout=None."""
    app = proxy_mod.create_app(make_config())
    stream = _ScriptedUpstreamStream(
        [sse_line({"content": "ab"}), "data: [DONE]"]
    )
    shim = _CaptureHttpx(stream)
    resp = await _post_with_shim(app, monkeypatch, shim)
    assert resp.status_code == 200
    assert len(shim.timeouts) == 1
    timeout = shim.timeouts[0]
    assert isinstance(timeout, httpx.Timeout)
    for value in (timeout.connect, timeout.read, timeout.write, timeout.pool):
        assert value is not None
        assert math.isfinite(value)
        assert value > 0


async def test_passthrough_keeps_thirty_second_timeout(monkeypatch):
    """GET /v1/models passthrough keeps its explicit 30.0 s timeout."""
    app = proxy_mod.create_app(make_config())
    upstream = _UpstreamResp(
        200, b'{"data":[]}', {"content-type": "application/json"}
    )
    shim = _PassthroughCaptureShim(upstream)
    monkeypatch.setattr(proxy_mod, "httpx", shim)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/v1/models")
    assert resp.status_code == 200
    assert shim.timeouts == [30.0]


async def test_stalled_upstream_times_out_into_sse_error(monkeypatch):
    """A loopback upstream that never sends headers times out into an SSE error."""
    handler_tasks: set[asyncio.Task[Any]] = set()

    async def _stall(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            handler_tasks.add(task)
        try:
            while await reader.read(1024):
                pass
        finally:
            writer.close()
            if task is not None:
                handler_tasks.discard(task)

    server = await asyncio.start_server(_stall, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(proxy_mod, "STREAM_CONNECT_TIMEOUT_S", 0.2)
    monkeypatch.setattr(proxy_mod, "STREAM_READ_TIMEOUT_S", 0.2)
    monkeypatch.setattr(proxy_mod, "STREAM_WRITE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(proxy_mod, "STREAM_POOL_TIMEOUT_S", 0.2)
    app = proxy_mod.create_app(make_config(upstream=f"http://127.0.0.1:{port}"))
    metrics_stream = io.StringIO()
    app.state.metrics.stream = metrics_stream
    try:
        started = time.monotonic()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    json={"model": "m", "messages": [], "stream": True},
                ),
                timeout=2.0,
            )
        elapsed = time.monotonic() - started
    finally:
        server.close()
        for task in list(handler_tasks):
            task.cancel()
        if handler_tasks:
            await asyncio.gather(*handler_tasks, return_exceptions=True)
        await server.wait_closed()

    assert elapsed < 2.0
    events = _events(resp.text)
    assert len(events) == 2
    assert _error_payload(events[0])["error"]["upstream_status"] == 502
    assert events[1] == "data: [DONE]"
    assert "tokens=" in metrics_stream.getvalue()


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadTimeout("read timed out"),
        httpx.ConnectTimeout("connect timed out"),
    ],
)
async def test_shimmed_timeout_mid_request_emits_one_error_frame(monkeypatch, exc):
    """ReadTimeout/ConnectTimeout mid-stream becomes one error frame plus [DONE]."""
    app = proxy_mod.create_app(make_config())
    metrics_stream = io.StringIO()
    app.state.metrics.stream = metrics_stream
    ctx = _FailingStreamCtx([sse_line({"content": "a"})], exc)
    resp = await _post_with_shim(app, monkeypatch, _ScriptedHttpx([ctx]))
    out = _data_lines(resp.text)
    error_lines = [line for line in out if '"error"' in line]
    assert len(error_lines) == 1
    assert _error_payload(error_lines[0])["error"]["upstream_status"] == 502
    assert out[0] == sse_line({"content": "a"})
    assert out[-1] == "data: [DONE]"
    assert "tokens=" in metrics_stream.getvalue()


@pytest.mark.parametrize("status", [503, 400, 401])
async def test_pre_stream_upstream_error_status_passed_through(monkeypatch, status):
    """Upstream 4xx/5xx before the stream keeps its status, bytes, and content-type."""
    app = proxy_mod.create_app(make_config())
    body = b'{"error":{"message":"model loading"}}'
    ctx = _ScriptedUpstreamStream(
        [],
        status_code=status,
        body=body,
        headers={"content-type": "application/json"},
    )
    resp = await _post_with_shim(app, monkeypatch, _ScriptedHttpx([ctx]))
    assert resp.status_code == status
    assert resp.content == body
    assert resp.headers["content-type"].startswith("application/json")
    assert "text/event-stream" not in resp.headers.get("content-type", "")
    assert "data: [DONE]" not in resp.text


@pytest.mark.parametrize(
    "payload", ["[]", "null", "123", "true", '"str"']
)
async def test_non_object_sse_payloads_forwarded_without_crashing(monkeypatch, payload):
    """Non-object JSON SSE payloads are opaque events: framed, no tokens, no crash."""
    app = proxy_mod.create_app(make_config())
    line = f"data: {payload}"
    resp = await post_completion(app, monkeypatch, [line, "data: [DONE]"])
    assert resp.status_code == 200
    assert resp.text == line + "\n\ndata: [DONE]\n\n"
    assert app.state.scheduler.tokens_seen() == 0
    assert app.state.scheduler.batch.pending == []


@pytest.mark.parametrize(
    "payload",
    [
        '{"choices": 5}',
        '{"choices": [1]}',
        '{"choices":[{"delta":{"tool_calls":[1]}}]}',
        '{"choices":[{"delta":{"tool_calls":[{"index":"abc","function":{"name":"search"}}]}}]}',
    ],
)
async def test_wrongly_typed_payload_fields_do_not_crash(monkeypatch, payload):
    """Malformed choices/tool-call fields are forwarded and never raise."""
    app = proxy_mod.create_app(make_config())
    line = f"data: {payload}"
    resp = await post_completion(app, monkeypatch, [line, "data: [DONE]"])
    assert resp.status_code == 200
    assert resp.text == line + "\n\ndata: [DONE]\n\n"
    assert app.state.scheduler.tokens_seen() == 0
    assert app.state.scheduler.batch.pending == []


async def test_malformed_payload_still_drains_pending_tool_call(monkeypatch):
    """A malformed payload before [DONE] still drains buffered tool calls."""
    app = proxy_mod.create_app(make_config())
    lines = [
        sse_line({"content": "ab"}),
        tool_call_line(),
        "data: []",
        "data: [DONE]",
    ]
    resp = await post_completion(app, monkeypatch, lines)
    out = _data_lines(resp.text)
    tool_idx = next(i for i, line in enumerate(out) if "tool_calls" in line)
    done_idx = out.index("data: [DONE]")
    assert tool_idx < done_idx
    assert out[-1] == "data: [DONE]"
    health = await _get_health(app)
    assert app.state.scheduler.batch.pending == []
    assert health["pending_count"] == 0
    assert health["pending_tool_calls"] == []
