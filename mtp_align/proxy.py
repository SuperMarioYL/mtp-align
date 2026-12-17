"""The MTP-Align FastAPI proxy (m2 milestone).

Sits between an OpenAI-compatible agent framework and the llama.cpp server.
It transparently proxies ``/v1/chat/completions`` (streaming SSE) and, when
the model emits a tool-call chunk, defers it to the next MTP decode-window
boundary instead of letting the agent interrupt the stream mid-window — the
core thesis of MTP-Align.

Each completion owns an isolated scheduler and metrics collector. Upstream
SSE events are assembled on their blank-line boundary, inspected as one
payload (tool-call deltas are coalesced per index), and re-framed with
spec-conformant event separators. Upstream status errors before the stream
starts pass through verbatim; failures after a 200 stream has started become
one parseable SSE error event followed by ``[DONE]``.
"""

from __future__ import annotations

import json
from contextlib import AsyncExitStack
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from httpx import HTTPError, Timeout

from . import __version__
from .config import MTPConfig
from .metrics import MetricsCollector
from .scheduler import FlushDecision, MTPScheduler, ToolCall

# Finite upstream timeouts for the streaming route. The passthrough route keeps
# its own 30 s timeout; these bound a stalled llama.cpp stream so it can enter
# the SSE error-frame path instead of blocking forever after 200 headers.
STREAM_CONNECT_TIMEOUT_S = 10.0
STREAM_READ_TIMEOUT_S = 60.0
STREAM_WRITE_TIMEOUT_S = 10.0
STREAM_POOL_TIMEOUT_S = 10.0


def _stream_timeout() -> Timeout:
    return Timeout(
        connect=STREAM_CONNECT_TIMEOUT_S,
        read=STREAM_READ_TIMEOUT_S,
        write=STREAM_WRITE_TIMEOUT_S,
        pool=STREAM_POOL_TIMEOUT_S,
    )


def _sse_headers() -> dict[str, str]:
    return {"Cache-Control": "no-cache", "X-MTP-Align": __version__}


def _response_content_type(resp: Any) -> str | None:
    headers = resp.headers
    content_type = headers.get("content-type")
    if content_type is None:
        for key, value in headers.items():
            if key.lower() == "content-type":
                return value
    return content_type


def create_app(config: MTPConfig | None = None) -> FastAPI:
    """Build the MTP-Align proxy FastAPI application."""
    cfg = config or MTPConfig()
    app = FastAPI(title="MTP-Align", version=__version__)
    app.state.config = cfg
    app.state.scheduler = MTPScheduler(
        window_size=cfg.window_size,
        max_batch=cfg.max_batch,
        flush_policy=cfg.flush_policy,
    )
    app.state.metrics = MetricsCollector(
        scheduler=app.state.scheduler,  # type: ignore[arg-type]
        interval_s=cfg.metrics_interval_s,
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        # snapshot of the most recently started request, never an aggregate
        s: MTPScheduler = app.state.scheduler
        return {
            "status": "ok",
            "upstream": cfg.upstream,
            "window_size": cfg.window_size,
            "flush_policy": cfg.flush_policy,
            "tokens_seen": s.tokens_seen(),
            "windows_completed": s.windows_completed(),
            "continuity_pct": s.continuity_pct(),
            "pending_count": len(s.batch.pending),
            "pending_tool_calls": [call.name for call in s.batch.pending],
        }

    @app.api_route(
        "/v1/chat/completions",
        methods=["POST"],
    )
    async def chat_completions(request: Request) -> Response:
        """Proxy a streaming chat completion with MTP-aware tool-call flushing."""
        try:
            body = await request.json()
        except ValueError:
            # malformed request body: answer before the stream starts, as
            # OpenAI-compatible servers do (plain 400, JSON error body)
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Invalid JSON in request body.",
                        "type": "invalid_request_error",
                    }
                },
            )

        upstream = cfg.upstream
        # Every request owns its scheduler and metrics collector, so starting
        # or advancing one request never resets or blends another in-flight
        # request's window position, pending batch, or token accounting.
        scheduler = MTPScheduler(
            window_size=cfg.window_size,
            max_batch=cfg.max_batch,
            flush_policy=cfg.flush_policy,
        )
        metrics = MetricsCollector(
            scheduler=scheduler,
            interval_s=cfg.metrics_interval_s,
            stream=app.state.metrics.stream,
        )
        app.state.scheduler = scheduler
        app.state.metrics = metrics

        # Open the upstream stream before committing the downstream response so
        # pre-stream 4xx/5xx statuses and bodies pass through verbatim.
        stack = AsyncExitStack()
        try:
            client = await stack.enter_async_context(
                httpx.AsyncClient(timeout=_stream_timeout())
            )
            resp = await stack.enter_async_context(
                client.stream("POST", f"{upstream}/v1/chat/completions", json=body)
            )
        except HTTPError as exc:
            await stack.aclose()
            metrics.final()
            return StreamingResponse(
                _error_stream(502, f"upstream request failed: {exc}".encode()),
                media_type="text/event-stream",
                headers=_sse_headers(),
            )

        if resp.status_code >= 400:
            try:
                error_body = await resp.aread()
            finally:
                await stack.aclose()
            metrics.final()
            return Response(
                content=error_body,
                status_code=resp.status_code,
                media_type=_response_content_type(resp),
            )

        async def stream_and_align() -> AsyncIterator[bytes]:
            tool_buffer: list[str] = []  # buffered tool-call SSE events (aligned)
            # A complete single-line data event is inspected immediately but its
            # bytes are held until the event is known to be terminated, so
            # metadata lines trailing the data line stay in the same frame.
            held_body: str | None = None
            held_is_tool = False

            def finalize_held() -> list[bytes]:
                nonlocal held_body, held_is_tool
                chunks: list[bytes] = []
                if held_body is None:
                    return chunks
                framed = held_body + "\n\n"
                if held_is_tool and cfg.flush_policy == "window_boundary":
                    tool_buffer.append(framed)
                else:
                    chunks.append(framed.encode())
                held_body = None
                held_is_tool = False
                return chunks

            try:
                try:
                    async for event, terminated in _iter_sse_events(
                        resp.aiter_lines()
                    ):
                        if not event:
                            # blank separator after a provisionally emitted event
                            for chunk in finalize_held():
                                yield chunk
                            continue
                        if held_body is not None and not any(
                            line.startswith("data:") for line in event
                        ):
                            # metadata trailing a data line belongs to that event
                            held_body = held_body + "\n" + "\n".join(event)
                            if terminated:
                                for chunk in finalize_held():
                                    yield chunk
                            continue

                        for chunk in finalize_held():
                            yield chunk

                        out_body, is_tool, decision = _inspect_event(
                            event, scheduler, metrics
                        )
                        is_done = _is_done_event(event)
                        # end-of-stream and a terminal finish_reason are flush points
                        flush_now = decision is FlushDecision.FLUSH or is_done
                        if is_tool and cfg.flush_policy == "window_boundary":
                            # defer this tool-call event to the next boundary
                            if flush_now:
                                tool_buffer.append(out_body + "\n\n")
                                for chunk in _drain(tool_buffer, scheduler):
                                    yield chunk
                            else:
                                held_body = out_body
                                held_is_tool = True
                            continue
                        # forward content/role events immediately; buffered tool
                        # calls drain before the boundary-crossing event / finish chunk
                        if flush_now and (tool_buffer or scheduler.batch.pending):
                            for chunk in _drain(tool_buffer, scheduler):
                                yield chunk
                        if terminated:
                            yield (out_body + "\n\n").encode()
                        else:
                            held_body = out_body
                            held_is_tool = False
                    # normal end without a trailing blank line
                    for chunk in finalize_held():
                        yield chunk
                    # drain anything still buffered if the stream ended without [DONE]
                    if tool_buffer or scheduler.batch.pending:
                        for chunk in _drain(tool_buffer, scheduler):
                            yield chunk
                except HTTPError as exc:
                    # a failure after 200 headers was committed: drain received
                    # tool calls, then answer with one parseable SSE error event
                    for chunk in finalize_held():
                        yield chunk
                    if tool_buffer or scheduler.batch.pending:
                        for chunk in _drain(tool_buffer, scheduler):
                            yield chunk
                    yield _sse_error(
                        502, f"upstream request failed: {exc}".encode()
                    )
            finally:
                # normal end, mid-stream error, and cancellation share this path:
                # no received chunk is emitted after termination and no pending
                # entry survives the request.
                held_body = None
                held_is_tool = False
                tool_buffer.clear()
                scheduler.flush()
                metrics.final()
                await stack.aclose()

        return StreamingResponse(
            stream_and_align(),
            media_type="text/event-stream",
            headers=_sse_headers(),
        )

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def passthrough(path: str, request: Request) -> Response:
        """Transparent passthrough for non-chat endpoints (e.g. /v1/models)."""
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.request(
                request.method,
                f"{cfg.upstream}/{path}",
                content=await request.body(),
                headers={k: v for k, v in request.headers.items() if k.lower() != "host"},
                params=request.query_params,
            )
            # forward the upstream bytes, status, and content-type verbatim —
            # re-serializing JSON would 500 on non-JSON bodies (load-time
            # plain-text errors, HTML from a reverse proxy) and lose fidelity
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type"),
            )

    return app


async def _error_stream(status: int, body: bytes) -> AsyncIterator[bytes]:
    yield _sse_error(status, body)


async def _iter_sse_events(
    lines: AsyncIterator[str],
) -> AsyncIterator[tuple[list[str], bool]]:
    """Group upstream SSE lines into events paired with a termination flag.

    Per WHATWG SSE an event ends at a blank line. Scripted test upstreams omit
    separator lines, so an event whose joined data payload is already complete
    JSON (or ``[DONE]``) is emitted as soon as it forms; the flag is then
    ``False`` so the consumer can still attach trailing metadata lines
    (``event:``/``id:``/``retry:``/comments) before framing. A blank line emits
    an empty-event sentinel when nothing is pending so that held events close.
    """
    event: list[str] = []
    async for line in lines:
        if line == "":
            if event:
                yield event, True
                event = []
            else:
                yield [], True
            continue
        event.append(line)
        if _event_complete(event):
            yield event, False
            event = []
    if event:
        yield event, True


def _event_data(event: list[str]) -> str:
    values = [line[5:].strip() for line in event if line.startswith("data:")]
    return "\n".join(values)


def _event_complete(event: list[str]) -> bool:
    data = _event_data(event)
    if not data:
        return False
    if data.strip() == "[DONE]":
        return True
    try:
        json.loads(data)
    except (json.JSONDecodeError, ValueError):
        return False
    return True


def _is_done_event(event: list[str]) -> bool:
    return _event_data(event).strip() == "[DONE]"


def _frame_event(event: list[str]) -> str:
    """One upstream SSE event as its body lines (no trailing blank yet)."""
    return "\n".join(event)


def _drain(tool_buffer: list[str], scheduler: MTPScheduler) -> list[bytes]:
    """Release queued tool-call chunks and clear the scheduler batch."""
    scheduler.flush()
    chunks = [chunk.encode() for chunk in tool_buffer]
    tool_buffer.clear()
    return chunks


def _inspect_event(
    event: list[str], scheduler: MTPScheduler, metrics: MetricsCollector
) -> tuple[str, bool, FlushDecision]:
    """Inspect one upstream SSE event; advance the window and detect tool calls.

    Returns ``(event_body, is_tool_call, flush_decision)`` where ``event_body``
    is the event's lines un-terminated (no trailing blank line). Decoded tokens
    advance the MTP window and the metrics collector; tool-call deltas are
    queued with the scheduler (under ``window_boundary`` policy) so the next
    window boundary — or a terminal ``finish_reason`` chunk — triggers a flush.
    Malformed payloads are forwarded opaque and never abort the stream.
    """
    out = _frame_event(event)
    if not any(line.startswith("data:") for line in event):
        return out, False, FlushDecision.WAIT
    data = _event_data(event)
    if data.strip() == "[DONE]":
        return out, False, FlushDecision.WAIT

    is_tool = False
    decision = FlushDecision.WAIT
    try:
        payload = json.loads(data)
        if not isinstance(payload, dict):
            # non-object payload: opaque event, forward framed without inspecting
            return out, False, FlushDecision.WAIT
        choices = payload.get("choices")
        if not isinstance(choices, list):
            choices = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason") is not None:
                # a terminal chunk is a flush point: deferred tool calls must be
                # delivered before the client finalizes the choice on it
                decision = FlushDecision.FLUSH
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        fn = {}
                    raw_index = tc.get("index")
                    try:
                        index = int(raw_index if raw_index is not None else 0)
                    except (TypeError, ValueError):
                        continue
                    name = fn.get("name", "")
                    if not isinstance(name, str):
                        name = str(name)
                    is_tool = True
                    if scheduler.flush_policy == "window_boundary":
                        # coalesced by index: fragments of one call are one entry
                        scheduler.queue_tool_call(ToolCall(id=index, name=name))
            content = delta.get("content")
            if isinstance(content, str) and content:
                for _ in content:
                    # one token per non-empty content chunk (coarse; m2 refines)
                    if scheduler.on_token() is FlushDecision.FLUSH:
                        decision = FlushDecision.FLUSH
                    metrics.on_token()
            elif is_tool:
                # a tool-call event without content still advances the window once
                if scheduler.on_token() is FlushDecision.FLUSH:
                    decision = FlushDecision.FLUSH
                metrics.on_token()
    except (AttributeError, TypeError, ValueError):
        # malformed upstream payload shape: forward it framed and keep streaming
        pass
    return out, is_tool, decision


def _sse_error(status: int, body: bytes) -> bytes:
    payload = {"error": {"upstream_status": status, "message": body.decode("utf-8", "replace")}}
    return f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode()


__all__ = ["create_app"]
