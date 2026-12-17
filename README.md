[English](./README.en.md) | **简体中文**

[Website](https://mtp-align.lei6393.com) · [GitHub](https://github.com/SuperMarioYL/mtp-align)

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=24&pause=1200&color=BD56E6&center=true&vCenter=true&width=820&lines=%E6%8A%8A%E5%B7%A5%E5%85%B7%E8%B0%83%E7%94%A8%E6%89%B9%E5%AF%B9%E9%BD%90%E5%88%B0%20MTP%20%E8%A7%A3%E7%A0%81%E7%AA%97%E5%8F%A3%3BDeepSeek-V4%20%C2%B7%20llama.cpp%20%C2%B7%20OpenAI-compatible" alt="把工具调用批对齐到 MTP 解码窗口">
</p>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/presentation/hero-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="./assets/presentation/hero-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/presentation/hero-dark.svg">
    <img src="./assets/presentation/hero-light.svg" width="960" alt="MTP-Align 品牌图：把 agent 工具调用批对齐到 DeepSeek-V4 的 MTP 解码窗口">
  </picture>
</p>

# MTP-Align

**DeepSeek-V4 MTP 解码感知的 agent 工具调用批调度代理。**

DeepSeek-V4 的 MTP 多 token 预测能在一次前向传播里解码多个 token——但 agent 每次工具调用都会打断解码流，MTP 增益随之归零。MTP-Align 在代理层跟踪 MTP 解码窗口，把工具调用批对齐到窗口边界再刷新，让解码窗口完整跑满。

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/SuperMarioYL/mtp-align?style=flat&color=blue" alt="license"></a>
  <a href="https://github.com/SuperMarioYL/mtp-align/releases"><img src="https://img.shields.io/github/v/release/SuperMarioYL/mtp-align?style=flat&color=blue&label=release" alt="release"></a>
  <img src="https://img.shields.io/github/actions/workflow/status/SuperMarioYL/mtp-align/ci.yml?branch=main&label=CI&style=flat" alt="CI">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/MTP--aware-window%20scheduler-5E5CE6?style=flat" alt="MTP-aware window scheduler">
  <img src="https://img.shields.io/badge/DeepSeek--V4-10A37F?style=flat" alt="DeepSeek-V4">
</p>

<h2><img src="https://api.iconify.design/tabler:bulb.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 为什么需要 MTP-Align</h2>

DeepSeek-V4 的 MTP 让单次前向传播吐出多个 token，**但只在解码流连续时成立**。Agent 的工具调用循环恰恰打破这种连续性：每次工具调用都在窗口中途打断流，把多 token 吞吐压回单 token 解码。MTP-Align 把工具调用排队到解码窗口边界再 flush，避免窗口尾部的 token 被浪费。

当前实现覆盖了完整链路，但推理收益仍需在你的真实上游上验证：

- **明确状态变化** — 窗口进度、待处理工具调用批次和连续性百分比都可检查（`/health` 暴露 `pending_count` 与 `pending_tool_calls`）。
- **确定性调度** — `MTPScheduler` 是纯状态机，不依赖推理服务器即可运行与测试。
- **可配置刷新策略** — `window_boundary` 在窗口边界刷新，`eager` 在窗口首 token 之后立即刷新，便于对比行为。
- **可证伪基准** — `mtp-align bench` 输出 naive 与 aligned 两种模式的 tps delta 表；delta 低于 5% 时命令以状态码 1 退出。

> **说明**：MTP 增益被打断这一核心论点必须用真实上游验证。默认 `mtp-align bench` 的数值来自合成时间模型（模型上界），不是 GPU 实测；真正的 kill-gate 是 `mtp-align bench --upstream <你的 llama.cpp 地址>`。若 delta < 5%，项目到此为止。

<h2><img src="https://api.iconify.design/tabler:topology-star-3.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 架构</h2>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/presentation/architecture-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="./assets/presentation/architecture-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/presentation/architecture-dark.svg">
    <img src="./assets/presentation/architecture-light.svg" width="960" alt="架构：Agent Framework → MTP-Align Proxy → llama.cpp（DeepSeek-V4 + MTP）">
  </picture>
</p>

三个组件，我们交付中间那个：Agent Framework（OpenCode / Hermes）通过 OpenAI 兼容的 `/v1/chat/completions` 把请求打到代理；MTP-Align 代理（`:8090`）用 `MTPScheduler` 跟踪 MTP 解码窗口并在边界刷新工具调用；llama.cpp server（`:8080`）运行 DeepSeek-V4 + MTP/DSpark。没有微服务、容器或 Kubernetes——代理是一个跑在 uvicorn 后面的单 ASGI 进程。

| 模块 | 职责 |
| --- | --- |
| `mtp_align/scheduler.py` | `MTPScheduler` / `MTPWindow` / `ToolCallBatch`：推进窗口计数、按 id 合并同一工具调用的 SSE 分片、返回 `WAIT` 或 `FLUSH` |
| `mtp_align/proxy.py` | FastAPI 代理：`/v1/chat/completions` 流式转发并延后工具调用、其他 `/v1/*` 原样透传、`/health` 暴露状态快照 |
| `mtp_align/benchmark.py` | `MockEngine` 合成模型上界与 `HttpEngine` 真实上游 A/B 测量 |
| `mtp_align/metrics.py` | 按 `metrics_interval_s` 向 stderr 输出 tps 与窗口连续性，并在流结束时强制输出一次汇总 |
| `mtp_align/config.py` | 唯一配置来源 `MTPConfig` 及参数校验 |
| `mtp_align/cli.py` | `mtp-align bench`、`mtp-align serve`、`--version` 命令行入口 |

核心原语是 **MTP 解码窗口**——调度器层面对 DeepSeek-V4 多 token 预测批的建模：一次前向传播吐出 `window_size` 个 token（DSV4 为 4）。如果 agent 在窗口中途打断流去触发工具调用，窗口里剩下的 token 就被浪费。调度器跟踪窗口边界，把工具调用 flush 推迟到边界，让窗口跑满。这是 DeepSeek 特有的解码结构——GPT/Claude 单 token 流没有窗口可对齐。

<h2><img src="https://api.iconify.design/tabler:rocket.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 快速开始</h2>

需要 Python ≥ 3.12。从源码安装并在仓库根目录运行：

```bash
git clone https://github.com/SuperMarioYL/mtp-align.git
cd mtp-align
uv venv .venv
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
```

运行无需 GPU 的合成基准（kill-gate 通过时退出码 0，失败时退出码 1）：

```bash
.venv/bin/mtp-align bench --tokens 128 --tool-calls 8 --warmup 8
```

启动代理并把 agent 指向它：

```bash
# 上游地址换成你正在运行的 llama.cpp（DeepSeek-V4 + MTP/DSpark）
.venv/bin/mtp-align serve --upstream http://localhost:8080 --port 8090 --window 4

# 在 agent 的环境里改一个变量即可接入 OpenCode / Hermes 等 OpenAI 兼容客户端
export OPENAI_BASE_URL=http://localhost:8090/v1
```

查看代理当前窗口与待处理调用：

```bash
curl http://localhost:8090/health
```

<h2><img src="https://api.iconify.design/tabler:terminal-2.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 实际运行示例</h2>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/presentation/process-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="./assets/presentation/process-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/presentation/process-dark.svg">
    <img src="./assets/presentation/process-light.svg" width="960" alt="处理过程：排队一次工具调用，经过三次 WAIT 后在第四次 token 边界 FLUSH">
  </picture>
</p>

排队一次 `lookup` 工具调用，并向窗口大小为 4 的调度器输入四个 token 事件：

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

默认合成基准（512 tokens、12 次工具调用、32 warmup tokens、window=4）的实际输出：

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

上述数值来自 `MockEngine` 的合成时间模型（模型上界），不是 GPU 实测。完整命令与输出记录在 [docs/demo-results.json](./docs/demo-results.json)。

![终端演示：MTP-Align 调度器与基准运行](./assets/demo.gif)

随仓 GIF 是已有终端录制，可用 `docs/demo.tape`（vhs）重渲染；`.github/workflows/demo.yml` 提供手动刷新入口。

<h2><img src="https://api.iconify.design/tabler:tool.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 用法</h2>

```bash
# 1. 合成基准（CI / 无 GPU 环境，永远可跑）
mtp-align bench

# 2. 真实 kill-gate：打到你跑着的 llama.cpp（DeepSeek-V4 + MTP/DSpark）
mtp-align bench --upstream http://localhost:8080 --tokens 512 --tool-calls 12

# 3. 一键封装脚本（默认上游 http://localhost:8080）
scripts/run_benchmark.sh http://localhost:8080

# 4. 启动 MTP 感知代理
mtp-align serve --upstream http://localhost:8080 --port 8090 --window 4

# 5. 让 agent 走代理（改一个环境变量，不改 agent 代码）
OPENAI_BASE_URL=http://localhost:8090/v1 opencode chat

# 6. 编程式调用：直接运行合成基准示例
python examples/benchmark.py
```

`bench` 支持 `--tokens`、`--tool-calls`、`--window`、`--warmup` 与 `--upstream`；`serve` 支持 `--upstream`、`--host`、`--port`、`--window` 与 `--flush`。无效参数会打印一行约束错误并以状态码 2 退出。CLI 全部选项见 `mtp-align --help`。

代理行为要点：

- 每个 `/v1/chat/completions` 请求拥有独立的 scheduler 与 metrics collector；`/health` 返回最近一次启动请求的快照。
- 上游流按 SSE 空白分隔符组装事件，工具调用分片按 index 合并后延后到窗口边界或 `finish_reason` 之前刷新。
- 上游在流开始前返回 4xx/5xx 时，原状态码与响应体透传；流开始后的失败输出一个 SSE error 事件后跟 `[DONE]`。
- 请求体不是合法 JSON 时返回 400；非对象或类型错误的 SSE payload 被当作不透明事件转发，不会中断流。

<h2><img src="https://api.iconify.design/tabler:adjustments.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 配置</h2>

`MTPConfig` 的关键字段（`mtp_align/config.py`）：

| 字段 | 类型 | 默认 | 含义 |
|---|---|---|---|
| `upstream` | str | `http://localhost:8080` | 上游 llama.cpp 基址 |
| `listen_host` | str | `0.0.0.0` | 代理监听地址 |
| `listen_port` | int | `8090` | 代理监听端口 |
| `window_size` | int | `4` | 每次 MTP 前向传播的 token 数（DSV4=4），必须 ≥ 1 |
| `flush_policy` | str | `window_boundary` | flush 策略：`window_boundary` 或 `eager` |
| `max_batch` | int | `8` | 达到上限时强制提前 flush 的工具调用数 |
| `benchmark_tokens` | int | `512` | 基准工作负载总 token 数，必须大于 `benchmark_warmup` |
| `benchmark_tool_calls` | int | `12` | 交错工具调用次数，必须 ≥ 0 |
| `benchmark_warmup` | int | `32` | 计时前丢弃的 warmup token 数，必须 ≥ 0 |
| `window_latency_s` | float | `0.08` | 合成模型：一次前向传播墙钟（仅 mock 用） |
| `tool_overhead_s` | float | `0.012` | 合成模型：单次工具调用往返开销（仅 mock 用） |
| `metrics_interval_s` | float | `0.5` | 实时指标最小输出间隔（秒） |

`window_latency_s` 与 `tool_overhead_s` 只是合成模型假设；配置本身不证明服务器优化。

<h2><img src="https://api.iconify.design/tabler:plug-connected.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 集成与职责分工</h2>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/presentation/integrations-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="./assets/presentation/integrations-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/presentation/integrations-dark.svg">
    <img src="./assets/presentation/integrations-light.svg" width="960" alt="集成与能力：Python 状态机、流式代理、配置与合成基准">
  </picture>
</p>

以下路径已有源码实现。OpenCode、Hermes 等 OpenAI 兼容客户端通过设置 `OPENAI_BASE_URL=http://localhost:8090/v1` 接入代理，无需修改客户端代码；本项目没有捆绑或官方托管这些客户端。

| 路径 | 已实现职责 |
| --- | --- |
| Python 状态机 | `MTPScheduler` / `ToolCall` 直接调度 API |
| 流式代理 | OpenAI 兼容 `/v1/chat/completions` 转发，工具调用延后到窗口边界 |
| 透传与健康检查 | `/v1/models` 等路由原样透传；`/health` 返回待处理调用快照 |
| 配置 | 窗口、批次与 flush 策略的单一配置来源 |
| 合成基准 | `MockEngine` 与 `HttpEngine` 的 A/B 测量及 kill-gate 退出码 |

<h2><img src="https://api.iconify.design/tabler:alert-triangle.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 限制与后续方向</h2>

- SSE 内容片段不一定对应一个模型 token，代理计数也不能确定真实 MTP 前向传播边界。
- 尚未建立 GPU 吞吐收益证据；合成基准使用假设时间与中断成本，真实结论取决于 `mtp-align bench --upstream` 的测量。
- 代理面向单用户本地场景：不做多用户鉴权、多节点分布式推理、生产级背压或 KV-cache 管理。
- 已用脚本化 SSE 上游覆盖流式边界、错误路径与并发请求隔离；接入真实 llama.cpp 版本前请先跑一遍真实 kill-gate。

下一步需要把调度事件对应到实际服务器解码边界，并在真实负载上测量端到端行为。

<h2><img src="https://api.iconify.design/tabler:map-2.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> 路线图</h2>

- [x] **m1 — 测量 tps delta**：`mtp-align bench` 端到端跑通，打印可证伪的 delta 表，并在 delta < 5% 时以状态码 1 退出。
- [x] **m2 — 构建 MTP 代理**：FastAPI 代理拦截 `/v1/chat/completions`，跟踪 MTP 窗口，工具调用在边界或 `finish_reason` 前刷新；实时指标输出到 stderr。
- [x] **m3 — 集成与演示**：提供 OpenAI 兼容客户端接入说明、60 秒终端演示资源与双语 README。
- [x] **v0.5.0 可靠性修复**：`finish_reason` 前刷新缓冲工具调用、每请求独立 scheduler/metrics、多行 SSE 事件框定、有限上游超时、上游错误状态透传、畸形 payload 加固、HTTP 基准计时与错误帧处理。
- [ ] 在真实 DeepSeek-V4 + llama.cpp GPU 环境记录 kill-gate 实测结果。
- [ ] 非 DeepSeek MTP 模型支持。
- [ ] 商业版舰队遥测与 SLA（不在当前开源范围内）。

<h2><img src="https://api.iconify.design/tabler:license.svg?color=%23bd56e6&width=24" height="22" align="absmiddle" alt=""> License</h2>

<p align="center"><sub><a href="./LICENSE">MIT</a> © 2026 SuperMarioYL</sub></p>
