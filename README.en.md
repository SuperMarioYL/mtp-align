**English** | [简体中文](./README.md)

[Website](https://mtp-align.lei6393.com) · [GitHub](https://github.com/SuperMarioYL/mtp-align)

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=24&pause=1200&color=BD56E6&center=true&vCenter=true&width=820&lines=Batch%20tool%20calls%20to%20MTP%20decode%20windows%3BDeepSeek-V4%20%C2%B7%20llama.cpp%20%C2%B7%20OpenAI-compatible%20proxy" alt="Batch tool calls to MTP decode windows">
</p>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/presentation/hero-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="./assets/presentation/hero-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/presentation/hero-dark.svg">
    <img src="./assets/presentation/hero-light.svg" width="960" alt="MTP-Align brand image: batching agent tool calls to DeepSeek-V4 MTP decode windows">
  </picture>
</p>

# MTP-Align

**An MTP-aware tool-call batching proxy for DeepSeek-V4 agent loops.**

DeepSeek-V4's multi-token prediction (MTP) can decode several tokens in one forward pass — but every agent tool call interrupts the decode stream and drives the MTP gain to zero. MTP-Align tracks the MTP decode window in the proxy and batches tool calls to window boundaries, letting each decode window run to completion.

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/SuperMarioYL/mtp-align?style=flat&color=blue" alt="license"></a>
  <a href="https://github.com/SuperMarioYL/mtp-align/releases"><img src="https://img.shields.io/github/v/release/SuperMarioYL/mtp-align?style=flat&color=blue&label=release" alt="release"></a>
  <img src="https://img.shields.io/github/actions/workflow/status/SuperMarioYL/mtp-align/ci.yml?branch=main&label=CI&style=flat" alt="CI">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/MTP--aware-window%20scheduler-5E5CE6?style=flat" alt="MTP-aware window scheduler">
  <img src="https://img.shields.io/badge/DeepSeek--V4-10A37F?style=flat" alt="DeepSeek-V4">
</p>

<h2><img src="https://api.iconify.design/tabler:bulb.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Why MTP-Align</h2>

DeepSeek-V4's MTP emits multiple tokens per forward pass, **but only while the decode stream stays continuous**. An agent tool-call loop breaks that continuity: every tool call interrupts the stream mid-window and pushes multi-token throughput back to single-token decoding. MTP-Align queues tool calls until a decode-window boundary and flushes them there, avoiding wasted tokens at the tail of an abandoned window.

The current implementation covers the full path, but the throughput claim still has to be verified against your real upstream:

- **Explicit state transitions** — Window progress, the pending tool-call batch, and continuity percentage are inspectable (`/health` exposes `pending_count` and `pending_tool_calls`).
- **Deterministic scheduling** — `MTPScheduler` is a pure state machine that runs and tests without an inference server.
- **Configurable flush policy** — `window_boundary` flushes at window boundaries; `eager` flushes right after the first token of a window, so both behaviors can be compared.
- **Falsifiable benchmark** — `mtp-align bench` prints a tps delta table for naive and aligned modes, and exits with status 1 when the delta falls below 5%.

> **Note**: Whether MTP gain is disrupted by tool calls is the core thesis and must be verified against a real upstream. The default `mtp-align bench` numbers come from a synthetic timing model (a model-based upper bound), not a GPU measurement; the real kill-gate is `mtp-align bench --upstream <your llama.cpp URL>`. If delta < 5%, the project stops here.

<h2><img src="https://api.iconify.design/tabler:topology-star-3.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Architecture</h2>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/presentation/architecture-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="./assets/presentation/architecture-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/presentation/architecture-dark.svg">
    <img src="./assets/presentation/architecture-light.svg" width="960" alt="Architecture: Agent Framework → MTP-Align Proxy → llama.cpp (DeepSeek-V4 + MTP)">
  </picture>
</p>

Three components, and we ship the middle one: the agent framework (OpenCode / Hermes) sends OpenAI-compatible `/v1/chat/completions` requests to the proxy; the MTP-Align proxy (`:8090`) tracks the MTP decode window with `MTPScheduler` and flushes tool calls at window boundaries; the llama.cpp server (`:8080`) runs DeepSeek-V4 + MTP/DSpark. No microservices, containers, or Kubernetes — the proxy is a single ASGI process behind uvicorn.

| Module | Responsibility |
| --- | --- |
| `mtp_align/scheduler.py` | `MTPScheduler` / `MTPWindow` / `ToolCallBatch`: advance window counts, coalesce SSE fragments of one tool call by id, return `WAIT` or `FLUSH` |
| `mtp_align/proxy.py` | FastAPI proxy: stream `/v1/chat/completions` with deferred tool calls, pass other `/v1/*` routes through verbatim, expose state snapshots at `/health` |
| `mtp_align/benchmark.py` | `MockEngine` synthetic model upper bound and `HttpEngine` A/B measurement against a real upstream |
| `mtp_align/metrics.py` | Log tps and window continuity to stderr per `metrics_interval_s`, with one forced summary at stream end |
| `mtp_align/config.py` | Single source of truth `MTPConfig` and argument validation |
| `mtp_align/cli.py` | `mtp-align bench`, `mtp-align serve`, and `--version` entry points |

The core primitive is the **MTP decode window** — a scheduler-level model of DeepSeek-V4's multi-token prediction batch: one forward pass emits `window_size` tokens (4 for DSV4). If the agent interrupts the stream mid-window to fire a tool call, the remaining tokens in that window are wasted. The scheduler tracks the window boundary and defers tool-call flushes to it so the window runs to completion. This is a DeepSeek-specific decode structure — GPT/Claude single-token streams have no window to align against.

<h2><img src="https://api.iconify.design/tabler:rocket.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Quickstart</h2>

Requires Python ≥ 3.12. Install from source and run from the repository root:

```bash
git clone https://github.com/SuperMarioYL/mtp-align.git
cd mtp-align
uv venv .venv
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
```

Run the GPU-free synthetic benchmark (exit code 0 when the kill-gate passes, 1 when it fails):

```bash
.venv/bin/mtp-align bench --tokens 128 --tool-calls 8 --warmup 8
```

Start the proxy and point the agent at it:

```bash
# Replace with your running llama.cpp server (DeepSeek-V4 + MTP/DSpark)
.venv/bin/mtp-align serve --upstream http://localhost:8080 --port 8090 --window 4

# Change one variable in the agent environment to use OpenCode / Hermes or any OpenAI-compatible client
export OPENAI_BASE_URL=http://localhost:8090/v1
```

Inspect the current window and pending calls:

```bash
curl http://localhost:8090/health
```

<h2><img src="https://api.iconify.design/tabler:terminal-2.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Recorded demo</h2>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/presentation/process-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="./assets/presentation/process-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/presentation/process-dark.svg">
    <img src="./assets/presentation/process-light.svg" width="960" alt="Process: queue one tool call, pass three WAIT decisions, then FLUSH at the fourth token boundary">
  </picture>
</p>

Queue one `lookup` tool call and feed four token events to a window-size-four scheduler:

```bash
.venv/bin/python examples/presentation-demo.py
```

```text
token 0: wait
token 1: wait
token 2: wait
token 3: flush
flushed calls: ['lookup']
windows completed: 1
```

Actual output of the default synthetic benchmark (512 tokens, 12 tool calls, 32 warmup tokens, window=4):

```bash
.venv/bin/mtp-align bench --tokens 512 --tool-calls 12 --window 4
```

```text
       MTP-Align benchmark — naive vs. MTP-aligned decode
┏━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━┓
┃ mode    ┃ tokens ┃ wall (s) ┃   tps ┃ continuity % ┃ delta % ┃
┡━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━┩
│ naive   │    480 │   10.612 │ 45.23 │         91.3 │       — │
│ aligned │    480 │    9.732 │ 49.32 │        100.0 │    +9.0 │
└─────────┴────────┴──────────┴───────┴──────────────┴─────────┘

✓ kill-gate PASSED: tps delta +9.0% (gate ≥ 5%). MTP-aligned decode recovers throughput.
```

These numbers come from `MockEngine`'s synthetic timing model (a model-based upper bound), not a GPU measurement. The complete command and output are recorded in [docs/demo-results.json](./docs/demo-results.json).

![Terminal demo: MTP-Align scheduler and benchmark run](./assets/demo.gif)

The committed GIF is the existing terminal recording and can be re-rendered with `docs/demo.tape` (vhs); `.github/workflows/demo.yml` is the manual refresh entry point.

<h2><img src="https://api.iconify.design/tabler:tool.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Usage</h2>

```bash
# 1. Synthetic benchmark (CI / GPU-free environments, always available)
mtp-align bench

# 2. Real kill-gate: target your running llama.cpp (DeepSeek-V4 + MTP/DSpark)
mtp-align bench --upstream http://localhost:8080 --tokens 512 --tool-calls 12

# 3. Wrapper script (defaults to http://localhost:8080)
scripts/run_benchmark.sh http://localhost:8080

# 4. Start the MTP-aware proxy
mtp-align serve --upstream http://localhost:8080 --port 8090 --window 4

# 5. Point an agent at the proxy (one env var, no agent code changes)
OPENAI_BASE_URL=http://localhost:8090/v1 opencode chat

# 6. Programmatic use: run the synthetic benchmark example
python examples/benchmark.py
```

`bench` accepts `--tokens`, `--tool-calls`, `--window`, `--warmup`, and `--upstream`; `serve` accepts `--upstream`, `--host`, `--port`, `--window`, and `--flush`. Invalid arguments print a one-line constraint error and exit with status 2. See `mtp-align --help` for the full CLI.

Proxy behavior in brief:

- Each `/v1/chat/completions` request owns an isolated scheduler and metrics collector; `/health` returns a snapshot of the most recently started request.
- Upstream streams are assembled into SSE events on blank separators; tool-call fragments coalesce by index and flush at window boundaries or before `finish_reason`.
- Upstream 4xx/5xx statuses before the stream starts pass through with the original status and body; failures after the stream starts emit one SSE error event followed by `[DONE]`.
- Malformed request JSON returns 400; non-object or wrongly typed SSE payloads are forwarded as opaque events without aborting the stream.

<h2><img src="https://api.iconify.design/tabler:adjustments.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Configuration</h2>

Key `MTPConfig` fields (`mtp_align/config.py`):

| Field | Type | Default | Meaning |
|---|---|---|---|
| `upstream` | str | `http://localhost:8080` | Upstream llama.cpp base URL |
| `listen_host` | str | `0.0.0.0` | Proxy bind address |
| `listen_port` | int | `8090` | Proxy listen port |
| `window_size` | int | `4` | Tokens per MTP forward pass (DSV4=4); must be ≥ 1 |
| `flush_policy` | str | `window_boundary` | Flush policy: `window_boundary` or `eager` |
| `max_batch` | int | `8` | Pending tool calls that force an early flush |
| `benchmark_tokens` | int | `512` | Total benchmark workload tokens; must exceed `benchmark_warmup` |
| `benchmark_tool_calls` | int | `12` | Interleaved tool calls; must be ≥ 0 |
| `benchmark_warmup` | int | `32` | Warmup tokens discarded before timing; must be ≥ 0 |
| `window_latency_s` | float | `0.08` | Synthetic model: one forward pass wall time (mock only) |
| `tool_overhead_s` | float | `0.012` | Synthetic model: one tool-call round trip (mock only) |
| `metrics_interval_s` | float | `0.5` | Minimum interval between live metric lines (seconds) |

`window_latency_s` and `tool_overhead_s` are synthetic model assumptions only; configuration alone does not prove a server optimization.

<h2><img src="https://api.iconify.design/tabler:plug-connected.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Integrations and responsibilities</h2>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/presentation/integrations-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="./assets/presentation/integrations-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/presentation/integrations-dark.svg">
    <img src="./assets/presentation/integrations-light.svg" width="960" alt="Integrations and capabilities: Python state machine, streaming proxy, config, and synthetic benchmark">
  </picture>
</p>

The following routes are implemented in the source. OpenAI-compatible clients such as OpenCode and Hermes connect by setting `OPENAI_BASE_URL=http://localhost:8090/v1`, with no client code changes; this project does not bundle or officially host those clients.

| Route | Implemented role |
| --- | --- |
| Python state machine | Direct scheduling API over `MTPScheduler` / `ToolCall` |
| Streaming proxy | OpenAI-compatible `/v1/chat/completions` forwarding with tool calls deferred to window boundaries |
| Passthrough and health | `/v1/models` and other routes pass through verbatim; `/health` returns a pending-call snapshot |
| Config | Single source for window, batch, and flush policy |
| Synthetic benchmark | `MockEngine` and `HttpEngine` A/B measurement plus kill-gate exit status |

<h2><img src="https://api.iconify.design/tabler:alert-triangle.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Limits and next steps</h2>

- An SSE content chunk is not necessarily one model token, and proxy counts do not establish actual MTP forward-pass boundaries.
- No GPU throughput benefit is established. The synthetic benchmark uses assumed timing and interruption costs; the real result depends on measuring with `mtp-align bench --upstream`.
- The proxy targets single-user local use: no multi-user auth, multi-node distributed inference, production backpressure, or KV-cache management.
- Streaming boundaries, error paths, and concurrent request isolation are covered with scripted SSE upstreams; run the real kill-gate before adopting a specific llama.cpp build.

The next requirement is matching scheduler events to observed server decode boundaries and measuring end-to-end behavior with real workloads.

<h2><img src="https://api.iconify.design/tabler:map-2.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> Roadmap</h2>

- [x] **m1 — Measure tps delta**: `mtp-align bench` runs end-to-end, prints a falsifiable delta table, and exits 1 when delta < 5%.
- [x] **m2 — Build the MTP proxy**: the FastAPI proxy intercepts `/v1/chat/completions`, tracks the MTP window, flushes tool calls at boundaries or before `finish_reason`, and logs live metrics to stderr.
- [x] **m3 — Integration and demo**: OpenAI-compatible client instructions, a 60-second terminal demo asset, and a bilingual README.
- [x] **v0.5.0 reliability fixes**: flush buffered tool calls before `finish_reason`, isolate scheduler/metrics per request, frame multi-line SSE events, apply finite upstream timeouts, pass upstream error statuses through, harden malformed payload handling, and fix HTTP benchmark timing and error frames.
- [ ] Record a kill-gate measurement on a real DeepSeek-V4 + llama.cpp GPU setup.
- [ ] Support non-DeepSeek MTP models.
- [ ] Commercial fleet telemetry and SLA (outside the current open-source scope).

<h2><img src="https://api.iconify.design/tabler:license.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> License</h2>

<p align="center"><sub><a href="./LICENSE">MIT</a> © 2026 SuperMarioYL</sub></p>
