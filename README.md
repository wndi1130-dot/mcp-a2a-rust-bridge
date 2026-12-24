# mcp-a2a-rust-bridge

[![CI](https://github.com/wndi1130-dot/mcp-a2a-rust-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/wndi1130-dot/mcp-a2a-rust-bridge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.78%2B-orange.svg)](Cargo.toml)
[![Unsafe](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](src/lib.rs)

[한국어 문서 (README.ko.md)](README.ko.md)

**One zero-unsafe Rust core engine exposed over both standard agent protocols: Anthropic MCP (JSON-RPC 2.0 stdio) and Google A2A (HTTP/1.1 + Agent Card).**

Modern multi-agent stacks need two distinct interoperability layers:
1. **MCP (Model Context Protocol)** for local, low-latency tool calls over stdio (~1.85 ms p50 round-trip on medium documents; ~22–241 µs in-process diff core) from coding agents, IDEs, and Python/TypeScript orchestrators.
2. **Google A2A (Agent2Agent)** for HTTP service discovery (`/.well-known/agent.json`) and stateful peer-to-peer task delegation (`tasks/send`, `tasks/get`, `message/send`).

`mcp-a2a-rust-bridge` ships both protocols in a **single cross-platform binary** with **zero external HTTP/async runtime crates** (`std::net::TcpListener` + `getrandom`/`serde`/`serde_json`/`similar` — 17 locked Cargo.lock packages total including this crate), wrapping a production-grade **multilingual word-boundary diff and LLM edit-evaluation engine** (Korean eojeol + English words).

![mcp-a2a-rust-bridge architecture](docs/architecture.svg)

---

## Key Features

- **Unified Core Engine (`src/core/`)**
  - `diff_words`: Line-anchored Patience diff + character-level Myers diff + fixed-point word-boundary expansion (`apply_hunks` lossless roundtrip & zero mid-word cuts on Korean spacing edits and English revisions).
  - `evaluate_edit`: Scores an AI candidate revision against a human ground-truth revision on the same base draft — spot precision/recall/F1, exact-edit F1, edit rate, preservation rate, over-edit detection (`candidate_only`), missed edits, and character/word edit distance.
  - `batch_benchmark`: Evaluates multi-document `(draft, candidate, reference)` suites with micro/macro F1 aggregation in a single RPC call.
- **Protocol 1 — MCP JSON-RPC 2.0 over stdio (`mcp-a2a-bridge mcp`)**
  - Supports `initialize`, `notifications/initialized`, `ping`, `tools/list`, and `tools/call`.
  - Auto-detects both standard MCP NDJSON and `Content-Length` framing.
  - Explicit session state machine (`Uninitialized → Initializing → Ready → Closed`), 4 MiB frame cap, and clean EOF shutdown.
- **Protocol 2 — Google A2A over HTTP/1.1 (`mcp-a2a-bridge a2a`)**
  - `GET /.well-known/agent.json` (and `/.well-known/agent-card.json`): Standard Google A2A Agent Card declaring capabilities, input/output modes, and all 3 skills.
  - `POST /`: JSON-RPC 2.0 `tasks/send`, `message/send`, `tasks/get`, and `tasks/cancel`.
  - `GET /health`: Lightweight JSON health and ledger telemetry.
  - Hardened stdlib server: strict read/write timeouts (5s), 16 KiB header limit, 2 MiB body cap (`413` pre-allocation rejection), RAII-bounded concurrent connections (`503` overflow), nonblocking `accept()` with 10ms polling & loopback wake-on-shutdown, optional `--idle-timeout-secs`, and a bounded in-memory `TaskLedger` (`submitted → working → completed | failed | canceled`) that never evicts active in-flight tasks.
- **Verified Cross-Language Interop Clients (Zero Dependencies)**
  - Python 3 stdlib client: [`clients/python/demo_client.py`](clients/python/demo_client.py)
  - Node.js ESM client: [`clients/node/demo_client.mjs`](clients/node/demo_client.mjs)

---

## Quick Start

### 1. Build & Test (Windows / Linux / macOS)

```bash
cargo fmt -- --check
cargo clippy --all-targets -- -D warnings
cargo test -j 2
cargo build --release -j 2
```

### 2. Run as an MCP Server (stdio)

```bash
./target/release/mcp-a2a-bridge mcp
```

Example MCP client config (Claude Desktop / Cursor / MCP hosts):

```json
{
  "mcpServers": {
    "edit-eval-bridge": {
      "command": "/path/to/mcp-a2a-bridge",
      "args": ["mcp"]
    }
  }
}
```

### 3. Run as a Google A2A HTTP Server

```bash
./target/release/mcp-a2a-bridge a2a --bind 127.0.0.1:8787
```

Discover the Agent Card and submit a task:

```bash
curl -s http://127.0.0.1:8787/.well-known/agent.json | jq .

curl -s http://127.0.0.1:8787/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tasks/send",
    "params": {
      "id": "eval-001",
      "message": {
        "role": "user",
        "parts": [{
          "kind": "data",
          "data": {
            "skill": "evaluate_edit",
            "arguments": {
              "draft": "표준프로토콜 적용은 비용이 컸다. Latency was high.",
              "candidate": "표준 프로토콜 적용은 비용이 적었다. Latency dropped.",
              "reference": "표준 프로토콜 적용은 비용이 적었다. Latency dropped."
            }
          }
        }]
      }
    }
  }' | jq .
```

Each task `id` is accepted once: sending the same command again returns `-32602` with `invalid input: duplicate task id: eval-001`. Change the `id`, or leave it out and the server assigns one.

### 4. Run Cross-Language E2E Verification Clients

```bash
python clients/python/demo_client.py
node clients/node/demo_client.mjs
```

Both clients automatically launch the compiled Rust binary, verify the complete MCP stdio lifecycle (`initialize → tools/list → tools/call` on all 3 tools → clean EOF exit), then launch an ephemeral A2A HTTP server (`127.0.0.1:0`) and verify `GET /health → GET /.well-known/agent.json → POST / tasks/send → tasks/get → message/send`.

---

## Measured Benchmarks

All numbers below were measured on real hardware (`Windows 11 AMD64`, `rustc 1.100.1 --release`, `Python 3.13.13`) over the bilingual Korean+English corpus in [`evals/corpus.json`](evals/corpus.json) (300 iterations/tier, `std::hint::black_box`-guarded). Full data and methodology are recorded in [`evals/BENCHMARK_REPORT.md`](evals/BENCHMARK_REPORT.md) and [`evals/results.json`](evals/results.json).

### Rust Core vs Pure Python `difflib` Baseline

| Tier (ko+en) | Chars | `diff_words` Rust p50 | `diff_words` Python p50 | Diff Speedup | `evaluate_edit` Rust p50 | `evaluate_edit` Python p50 | Eval Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short` | 95 | 22.0 µs (41,868 ops/s) | 144.7 µs (6,613 ops/s) | **6.33×** | 69.0 µs (13,341 ops/s) | 359.8 µs (2,632 ops/s) | **5.07×** |
| `medium` | 498 | 152.7 µs (5,969 ops/s) | 2,113.4 µs (445 ops/s) | **13.40×** | 825.9 µs (1,188 ops/s) | 8,031.9 µs (122 ops/s) | **9.75×** |
| `long` | 2,504 | 241.2 µs (3,851 ops/s) | 6,201.6 µs (156 ops/s) | **24.75×** | 1,135.1 µs (852 ops/s) | 99,652.4 µs (10 ops/s) | **87.25×** |

### Live Protocol Round-Trip Latency (Medium Bilingual Doc, 100 Calls)

| Transport | Operation | p50 Latency | p95 Latency | Throughput |
|---|---|---:|---:|---:|
| **MCP stdio (NDJSON)** | `tools/call` (`evaluate_edit`) | **1.850 ms** | **2.710 ms** | 515.1 req/s |
| **Google A2A HTTP/1.1** | `POST /` `tasks/send` (unpooled `urllib`) | **10.883 ms** | **22.923 ms** | 79.7 req/s |

Reproduce locally:

```bash
cargo build --release
python evals/run_benchmark.py --iterations 300 --protocol-calls 100
```

---

## Engineering Guarantees & Documentation

- `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]` on all library and runtime code.
- **101 automated Rust tests** (90 unit tests + 11 live child-process/concurrency integration tests) plus Python & Node E2E suites running in GitHub Actions on both Ubuntu and Windows.
- [`docs/STATE_MACHINE_AUDIT.md`](docs/STATE_MACHINE_AUDIT.md): Complete 7-column audit of all stateful, timed, concurrent, and subprocess flows.
- [`DECISIONS.md`](DECISIONS.md): Architecture Decision Records (ADRs).
- [`AGENTS.md`](AGENTS.md): Invariants and module map for coding agents.

## License

MIT — Copyright (c) 2026 Seokhwan An. See [LICENSE](LICENSE).
