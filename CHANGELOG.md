# Changelog

All notable changes to MTP-Align are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.5.0] - 2026-12-18

### Fixed

- **Proxy: a terminal `finish_reason` chunk is a flush point.** A tool-call
  delta deferred mid-window was emitted after the terminal chunk, so clients
  that finalize the choice on `finish_reason` never saw the tool call.
  Buffered tool-call deltas now drain before the `finish_reason` chunk.
- **Proxy: each chat completion owns an isolated scheduler and metrics
  collector.** Concurrent requests shared one scheduler and metrics
  collector, so starting request B reset A's window position, pending batch,
  and token accounting. Per-request state is now created inside the handler;
  `/health` reports a snapshot of the most recently started request.
- **Proxy: mid-stream upstream errors drain buffered tool calls and clear
  pending state.** A `ReadError` skipped the post-loop drain, dropping a
  received tool-call chunk and leaving a stale pending batch in `/health`.
  Normal end, HTTP errors, and cancellation now share one cleanup path that
  drains buffered deltas before the 502 error event and clears pending state.
- **Proxy: multi-line SSE events stay one event.** A JSON payload split
  across `data:` lines became malformed downstream events and lost token
  accounting. Upstream lines are buffered to the blank separator, data lines
  are joined with LF per WHATWG SSE, and the whole event is forwarded with
  one trailing blank line.
- **Proxy: streaming applies finite upstream timeouts.** The streaming
  client used `timeout=None`, so a stalled upstream blocked forever after
  committing 200 SSE headers. It now uses bounded connect/read/write/pool
  timeouts, so a timeout enters the existing 502 SSE error path.
- **Proxy: chat completions returns pre-stream upstream statuses.** An
  upstream 400/401/503 was turned into HTTP 200 with an SSE error frame.
  The upstream response is now inspected before the downstream response is
  constructed, and non-streaming error statuses and bodies pass through
  verbatim.
- **Proxy: malformed SSE payloads no longer crash the stream.** Non-object
  payloads (`[]`, `null`, numbers, strings) and wrongly typed `choices` /
  tool-call entries could raise after 200 headers were sent. Non-mapping
  payloads are forwarded as opaque events and nested extraction is guarded,
  so the stream still ends with `[DONE]`.
- **Bench: the HTTP timed region starts when tokens cross warmup.** Both
  arms recorded `timed_start` after the first stream call returned, dividing
  the timed token count by microseconds and reporting tps in the millions.
  Token-arrival timing is now captured inside the stream, and wall time
  covers the post-warmup decode of timed tokens.
- **Bench: streamed error frames and empty streams fail loudly.** The HTTP
  engine counted error payloads as decoded tokens and returned zero-token
  measurements. It now parses each data frame, raises on an upstream error
  object or a budgeted zero-token stream, and lets the CLI exit 1 with a
  one-line error.

### Changed

- Version surfaces bumped in lockstep to 0.5.0: `VERSION`, `pyproject.toml`,
  `mtp_align.__version__`, and `web/site.json` `content_version`.

## [0.4.0] - 2026-11-12

### Fixed

- **Bench: the kill-gate now sets the exit status.** `bench` printed
  `✗ kill-gate FAILED` and then exited 0, so `mtp-align bench && ...`, a CI
  step, or any script reading `$?` treated a falsified thesis as a pass.
  A failed gate now exits 1; the `--help` text states the contract.
- **Bench: `--warmup` is honoured.** The option was parsed, stored, and
  validated but never read by either engine, so `--warmup 400` and
  `--warmup 32` produced identical numbers and the measured tps silently
  included the warmup region. The timed region now starts after the warmup
  prefix in both the mock and the HTTP engine, the reported token count is
  the timed sample, and the bench header prints the warmup size.
- **Bench: negative benchmark inputs are rejected.** `--warmup -1` and
  `--tool-calls -1` were accepted; a negative tool count was silently
  reinterpreted as zero calls. Both now exit 2 with a one-line constraint
  error.
- **Proxy: one streamed tool call is one pending call.** A real tool call
  arrives as many SSE deltas sharing one `index`; the proxy queued each
  delta as a separate pending call. `/health` therefore reported fragments
  (`pending_count 3`, names `['search', '', '']`) and `max_batch` counted
  fragments, so once the window exceeded `max_batch` a single call forced a
  mid-window flush — the exact interrupt the scheduler exists to avoid.
  Fragments now coalesce into one pending entry, keeping the first
  non-empty name.
- **Proxy: an upstream failure mid-stream answers with an SSE error.** A
  connect/read error from the upstream escaped the streaming response, so
  with the 200 headers already sent the agent got a truncated stream and the
  server logged an ASGI traceback. The proxy now emits one `error` event
  followed by `[DONE]`.

### Changed

- Version surfaces bumped in lockstep to 0.4.0: `VERSION`, `pyproject.toml`,
  `mtp_align.__version__`, and `web/site.json` `content_version`.
- The version lockstep test also pins the newest `CHANGELOG.md` heading and
  the exact `mtp-align --version` output, which previously went unguarded.

## [0.3.0] - 2026-10-12

### Fixed

- **Release: artifacts are now attached to the GitHub release.** The release
  workflow built the wheel, sdist, and checksums but uploaded them only as a
  CI artifact — the v0.2.0 release page shipped with zero downloadable
  assets. A release-attach step now publishes `dist/*` on every tag push.
- **Proxy: malformed request bodies answer 400, not 500.** A request body
  that is not valid JSON raised a raw `JSONDecodeError` that surfaced as a
  500 with a traceback. The proxy now returns a plain 400 with an
  OpenAI-style JSON error body before the stream starts.
- **Proxy: the passthrough forwards upstream responses verbatim.** The
  non-chat path re-serialized every response through `resp.json()`, which
  500'd on non-JSON upstream bodies (plain-text load errors, HTML error
  pages) and discarded the upstream content type. It now forwards the
  upstream bytes, status, and content-type unchanged.
- **Proxy: one final metrics summary per request.** `MetricsCollector.final()`
  was never called at stream end, so completions shorter than the metrics
  interval (default 0.5 s) logged no tps/continuity line at all. The stream
  epilogue now emits exactly one forced summary line.

### Changed

- `/health` now reports the pending tool-call batch (`pending_count`,
  `pending_tool_calls`), making the README's "pending calls are inspectable"
  claim concretely true; stale v0.1 docstrings in `mtp_align/__init__.py`
  and `mtp_align/cli.py` were refreshed.
- Version surfaces bumped in lockstep to 0.3.0: `VERSION`, `pyproject.toml`,
  `mtp_align.__version__`, and `web/site.json` `content_version`.

### Added

- `tests/test_release_assets.py` guards the release-attach step, and new
  proxy tests cover the 400 error path, verbatim passthrough, the final
  metrics line, and `/health` pending-batch visibility.

## [0.2.0] - 2026-09-10

### Fixed

- **Proxy: tool calls now actually flush at MTP decode-window boundaries.**
  The proxy never registered tool-call deltas with the scheduler, so the
  boundary flush could never fire and tool-call chunks were withheld until
  end-of-stream and emitted *after* `data: [DONE]` — where conforming OpenAI
  clients stop parsing and never see them. Flush decisions were also dropped
  for content-only lines crossing a boundary. Buffered chunks are now queued
  with the scheduler, released at the next window boundary, and drained
  before `[DONE]` when the stream ends first.
- **Proxy: the re-framed SSE stream is spec-conformant.** Every `data:` event
  is now terminated by a blank line as the SSE spec requires; the previous
  single-newline framing broke strict parsers such as the OpenAI SDK, which
  dispatch events only on a blank line.
- **Proxy: per-request state and live metrics.** Scheduler window state now
  resets per request (each completion is an independent decode stream, so
  boundary alignment no longer drifts between requests), and the metrics
  collector is driven by decoded tokens so live stderr metrics log during
  streaming.
- **CLI: invalid arguments produce clean errors.** `bench --tokens 128
  --warmup 128`, `serve --flush bogus`, and `serve --window 0` now print a
  one-line error and exit with code 2 instead of dumping a raw `ValueError`
  traceback. The missing-dependency hint no longer points at the nonexistent
  `mtp-align[serve]` extra.

### Changed

- Version surfaces bumped in lockstep to 0.2.0: `VERSION`, `pyproject.toml`,
  `mtp_align.__version__`, the FastAPI app version, and the `X-MTP-Align`
  response header (the latter two now derive from `__version__` instead of
  hardcoded literals), plus `web/site.json` `content_version` to `v0.2.0`.

### Added

- `CHANGELOG.md` (this file).
- Test suites for the proxy streaming path (`tests/test_proxy_stream.py`),
  CLI error handling (`tests/test_cli_errors.py`), and version lockstep
  (`tests/test_version.py`).

## [0.1.0] - 2026-08-09

Initial release.

- `mtp-align bench` — before/after decode-tps benchmark (deterministic
  synthetic mock plus a live-upstream engine) with the 5% kill-gate.
- `mtp-align serve` — OpenAI-compatible streaming proxy with the MTP
  decode-window scheduler (`MTPWindow`, `MTPScheduler`).
- Live metrics collector (`tokens / tps / continuity`), bilingual README
  (zh primary + English sibling), 60s demo recording.
