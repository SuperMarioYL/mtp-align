"""Tests for the benchmark harness — the m1 kill-gate.

The mock engine is deterministic and GPU-free, so these tests exercise the
full naive-vs-aligned A/B end-to-end and assert the methodology:
both modes produce results, continuity is ≤ 100% everywhere, the aligned
arm never interrupts, and the delta is computed and reported.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

import httpx
import pytest

from mtp_align import benchmark as benchmark_mod
from mtp_align.benchmark import (
    BenchmarkHarness,
    HttpEngine,
    MockEngine,
    build_workload,
)
from mtp_align.config import MTPConfig


@pytest.fixture()
def cfg() -> MTPConfig:
    # tiny, fast workload for CI; window_latency dominates so the model is stable
    return MTPConfig(
        window_size=4,
        benchmark_tokens=128,
        benchmark_tool_calls=8,
        benchmark_warmup=8,
        window_latency_s=0.02,
        tool_overhead_s=0.003,
    )


def test_build_workload_is_deterministic_and_inside_windows(cfg: MTPConfig):
    w1 = build_workload(cfg, seed=42)
    w2 = build_workload(cfg, seed=42)
    assert w1.tool_call_offsets == w2.tool_call_offsets
    assert w1.total_tokens == cfg.benchmark_tokens
    # every tool call lands strictly inside a window (not on a boundary token)
    for off in w1.tool_call_offsets:
        assert off % cfg.window_size != 0
        assert 0 < off < cfg.benchmark_tokens


def test_harness_runs_both_modes_and_computes_delta(cfg: MTPConfig):
    harness = BenchmarkHarness(config=cfg)
    naive, aligned = asyncio.run(harness.run())
    assert naive.mode == "naive"
    assert aligned.mode == "aligned"
    assert naive.total_tokens == aligned.total_tokens == cfg.benchmark_tokens - cfg.benchmark_warmup
    # continuity: aligned never interrupts → 100%; naive has interrupts → < 100%
    assert aligned.continuity_pct == 100.0
    assert aligned.interrupts == 0
    assert naive.interrupts == cfg.benchmark_tool_calls
    assert naive.continuity_pct < 100.0
    # delta is computed on the aligned row
    assert aligned.delta_pct is not None
    assert aligned.delta_pct > 0


def test_kill_gate_threshold_is_five_pct():
    harness = BenchmarkHarness(config=MTPConfig())
    assert harness.kill_gate_pct == 5.0


def test_mock_engine_aligned_uses_no_waste_windows(cfg: MTPConfig):
    """Aligned wall == full windows only; naive wall > aligned wall."""
    engine = MockEngine(cfg)
    workload = build_workload(cfg)
    naive = asyncio.run(engine.run(workload, "naive"))
    aligned = asyncio.run(engine.run(workload, "aligned"))
    assert naive.wall_s > aligned.wall_s
    assert aligned.tps > naive.tps
    # delta must clear the 5% kill-gate under the synthetic upper-bound model
    delta = (aligned.tps - naive.tps) / naive.tps * 100.0
    assert delta >= 5.0


def test_zero_tool_calls_means_no_delta() -> None:
    """With no tool calls there is nothing to interrupt → no delta."""
    cfg = MTPConfig(
        window_size=4,
        benchmark_tokens=128,
        benchmark_tool_calls=0,
        benchmark_warmup=8,
    )
    harness = BenchmarkHarness(config=cfg)
    naive, aligned = asyncio.run(harness.run())
    assert naive.interrupts == 0
    assert aligned.interrupts == 0
    assert aligned.delta_pct is not None
    assert abs(aligned.delta_pct) < 1e-6


def test_warmup_prefix_is_decoded_outside_the_timed_region(cfg: MTPConfig):
    """--warmup tokens are discarded before timing, so they are not measured."""
    workload = build_workload(cfg)
    cold = asyncio.run(MockEngine(replace(cfg, benchmark_warmup=0)).run(workload, "aligned"))
    warm = asyncio.run(MockEngine(replace(cfg, benchmark_warmup=64)).run(workload, "aligned"))
    assert cold.total_tokens == cfg.benchmark_tokens
    assert warm.total_tokens == cfg.benchmark_tokens - 64
    # the warmup region's forward passes are not timed
    assert warm.wall_s < cold.wall_s
    assert warm.tps > 0.0


def test_negative_benchmark_inputs_are_rejected():
    with pytest.raises(ValueError, match="benchmark_warmup must be >= 0"):
        MTPConfig(benchmark_warmup=-1)
    with pytest.raises(ValueError, match="benchmark_tool_calls must be >= 0"):
        MTPConfig(benchmark_tool_calls=-1)


# ---------------------------------------------------------------------------
# HttpEngine timing against a scripted SSE upstream
# ---------------------------------------------------------------------------


class _ProbeResponse:
    status_code = 200

    def raise_for_status(self) -> None:
        return None


class _ResponseStream:
    def __init__(self, upstream: "_ScriptedUpstream", max_tokens: int) -> None:
        self._upstream = upstream
        self._max_tokens = max_tokens

    async def __aenter__(self) -> "_ResponseStream":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def raise_for_status(self) -> None:
        return None

    async def aiter_lines(self):
        if self._upstream.frames is not None:
            for line in self._upstream.frames:
                yield line
            return
        n = self._max_tokens
        if self._upstream.cap is not None:
            n = min(n, self._upstream.cap)
        for _ in range(n):
            if self._upstream.delay:
                await asyncio.sleep(self._upstream.delay)
            yield 'data: {"choices":[{"delta":{"content":"x"}}]}'
            yield ""
        yield "data: [DONE]"
        yield ""


class _FakeClient:
    def __init__(self, upstream: "_ScriptedUpstream") -> None:
        self._upstream = upstream

    async def __aenter__(self) -> "_FakeClient":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def get(self, url: str) -> _ProbeResponse:
        return _ProbeResponse()

    def stream(self, method: str, url: str, json: dict | None = None) -> _ResponseStream:
        self._upstream.stream_calls += 1
        return _ResponseStream(self._upstream, int((json or {}).get("max_tokens", 1)))


class _ScriptedUpstream:
    """Minimal ``httpx`` shim: /v1/models succeeds; completions stream token frames."""

    HTTPError = httpx.HTTPError

    def __init__(
        self,
        *,
        delay: float = 0.0,
        cap: int | None = None,
        frames: list[str] | None = None,
    ) -> None:
        self.delay = delay
        self.cap = cap
        self.frames = frames
        self.stream_calls = 0

    def AsyncClient(self, **kwargs: object) -> _FakeClient:  # noqa: N802
        return _FakeClient(self)


def _install_upstream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    delay: float = 0.0,
    cap: int | None = None,
    frames: list[str] | None = None,
) -> _ScriptedUpstream:
    upstream = _ScriptedUpstream(delay=delay, cap=cap, frames=frames)
    monkeypatch.setattr(benchmark_mod, "httpx", upstream)
    return upstream


def test_http_engine_timed_wall_covers_post_warmup_decode(monkeypatch: pytest.MonkeyPatch):
    cfg = MTPConfig(
        window_size=4, benchmark_tokens=512, benchmark_tool_calls=12, benchmark_warmup=32
    )
    workload = build_workload(cfg, seed=42)

    _install_upstream(monkeypatch, delay=0.010)
    slow = asyncio.run(HttpEngine(cfg).run(workload, "aligned"))
    assert slow.total_tokens == 480
    assert 4.0 <= slow.wall_s <= 8.0
    assert slow.tps == pytest.approx(480 / slow.wall_s)

    _install_upstream(monkeypatch, delay=0.002)
    fast = asyncio.run(HttpEngine(cfg).run(workload, "aligned"))
    assert fast.total_tokens == 480
    assert slow.wall_s - fast.wall_s >= 3.0


def test_http_engine_both_arms_exclude_warmup_from_tokens_and_wall(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = MTPConfig(
        window_size=4, benchmark_tokens=128, benchmark_tool_calls=8, benchmark_warmup=32
    )
    workload = build_workload(cfg, seed=42)
    _install_upstream(monkeypatch, delay=0.005)

    started = time.monotonic()
    naive = asyncio.run(HttpEngine(cfg).run(workload, "naive"))
    naive_elapsed = time.monotonic() - started

    started = time.monotonic()
    aligned = asyncio.run(HttpEngine(cfg).run(workload, "aligned"))
    aligned_elapsed = time.monotonic() - started

    assert naive.total_tokens == aligned.total_tokens == 96
    # the warmup decode happens before timed_start, so it is inside external
    # elapsed time but outside the reported wall for both arms
    assert 0.0 < naive.wall_s <= naive_elapsed - 0.08
    assert 0.0 < aligned.wall_s <= aligned_elapsed - 0.08
    # 96 timed tokens span 95 token intervals of post-warmup decode
    assert naive.wall_s >= 95 * 0.005 * 0.8
    assert aligned.wall_s >= 95 * 0.005 * 0.8


def test_harness_delta_uses_corrected_http_results(monkeypatch: pytest.MonkeyPatch):
    cfg = MTPConfig(
        window_size=4, benchmark_tokens=64, benchmark_tool_calls=4, benchmark_warmup=16
    )
    _install_upstream(monkeypatch, delay=0.002)
    harness = BenchmarkHarness(config=cfg, engine=HttpEngine(cfg))

    naive, aligned = asyncio.run(harness.run())

    assert naive.total_tokens == aligned.total_tokens == 48
    assert aligned.delta_pct == pytest.approx((aligned.tps - naive.tps) / naive.tps * 100.0)


def test_http_engine_completes_when_responses_are_capped_below_warmup(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = MTPConfig(
        window_size=4, benchmark_tokens=64, benchmark_tool_calls=0, benchmark_warmup=32
    )
    workload = build_workload(cfg, seed=42)
    upstream = _install_upstream(monkeypatch, delay=0.003, cap=10)

    started = time.monotonic()
    result = asyncio.run(HttpEngine(cfg).run(workload, "aligned"))
    elapsed = time.monotonic() - started

    assert upstream.stream_calls > 1
    assert result.total_tokens == 32
    assert 0.0 < result.wall_s <= elapsed
    # the 31 post-warmup token intervals (tokens 33..64) must be timed
    assert result.wall_s >= 31 * 0.003 * 0.8
    assert result.tps == pytest.approx(32 / result.wall_s)


# ---------------------------------------------------------------------------
# HttpEngine error frames and empty streams
# ---------------------------------------------------------------------------


def test_http_engine_raises_on_streamed_error_frame(monkeypatch: pytest.MonkeyPatch):
    cfg = MTPConfig(
        window_size=4, benchmark_tokens=8, benchmark_tool_calls=0, benchmark_warmup=0
    )
    workload = build_workload(cfg, seed=42)
    _install_upstream(
        monkeypatch,
        frames=['data: {"error": {"message": "model unloaded"}}', "data: [DONE]"],
    )

    with pytest.raises(RuntimeError, match="model unloaded"):
        asyncio.run(HttpEngine(cfg).run(workload, "aligned"))


def test_http_engine_raises_on_done_only_stream(monkeypatch: pytest.MonkeyPatch):
    cfg = MTPConfig(
        window_size=4, benchmark_tokens=8, benchmark_tool_calls=0, benchmark_warmup=0
    )
    workload = build_workload(cfg, seed=42)
    _install_upstream(monkeypatch, frames=["data: [DONE]"])

    with pytest.raises(RuntimeError, match="returned no tokens"):
        asyncio.run(HttpEngine(cfg).run(workload, "naive"))


def test_http_engine_healthy_frames_still_count_tokens(monkeypatch: pytest.MonkeyPatch):
    cfg = MTPConfig(
        window_size=4, benchmark_tokens=8, benchmark_tool_calls=0, benchmark_warmup=0
    )
    workload = build_workload(cfg, seed=42)
    upstream = _install_upstream(
        monkeypatch,
        frames=[
            'data: {"choices":[{"delta":{"content":"x"}}]}' for _ in range(8)
        ]
        + ["data: [DONE]"],
    )

    result = asyncio.run(HttpEngine(cfg).run(workload, "aligned"))

    assert result.total_tokens == 8
    assert upstream.stream_calls == 1
