<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/brand/hero-dark.svg">
  <img src=".github/brand/hero-light.svg" alt="mcp-a2a-rust-bridge. One Rust core, served over MCP and A2A. A single core block with two differently shaped plugs, a square MCP plug and a round A2A plug, each fitting its own socket." width="100%">
</picture>

# mcp-a2a-rust-bridge

[![CI](https://github.com/wndi1130-dot/mcp-a2a-rust-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/wndi1130-dot/mcp-a2a-rust-bridge/actions/workflows/ci.yml)

An agent can reach a tool in two ways. With MCP (Model Context Protocol) it starts the tool locally and talks to it over stdin/stdout. With A2A (Agent2Agent) it hands a task to another agent over HTTP. I wanted one Rust engine to answer both, so this is a single binary with no HTTP or async framework. The engine compares a draft with an AI revision and a human revision, word by word in Korean and English, and scores how close the AI edit came to the human one.

[Protocol reference](docs/protocols.md) · [Benchmarks](docs/benchmarks.md) · [Design decisions](DECISIONS.md) · [한국어](README.ko.md)

## At a glance

| | |
|---|---|
| Tools | `diff_words`, `evaluate_edit`, `batch_benchmark` |
| MCP | JSON-RPC 2.0 over stdio, NDJSON or `Content-Length` framing |
| A2A | HTTP/1.1 Agent Card at `/.well-known/agent.json`, `tasks/send`, `tasks/get`, `message/send`, `tasks/cancel` |
| Safety | `#![forbid(unsafe_code)]`; `unwrap`, `expect` and `panic` denied by Clippy |
| Dependencies | `getrandom`, `serde`, `serde_json`, `similar` |
| Tests | 101 Rust tests (90 unit, 11 integration) pass in CI on Ubuntu and Windows, plus Python and Node end-to-end clients |

Speed numbers from a December 2026 run, with the machine and settings they came from, are in [docs/benchmarks.md](docs/benchmarks.md).

## Getting started

You need a Rust toolchain (`Cargo.toml` declares `rust-version = "1.78"`; CI uses stable). Python 3 and Node.js are only needed for the demo clients.

```bash
cargo build --release
```

Run it as an MCP server over stdio:

```bash
./target/release/mcp-a2a-bridge mcp
```

To use it from an MCP host such as Claude Desktop or Cursor:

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

Run it as an A2A HTTP server and read its Agent Card:

```bash
./target/release/mcp-a2a-bridge a2a --bind 127.0.0.1:8787
curl -s http://127.0.0.1:8787/.well-known/agent.json
```

A full `tasks/send` example with curl is in [docs/protocols.md](docs/protocols.md#example-send-a-task-with-curl).

Check both protocols end to end from Python and Node:

```bash
python clients/python/demo_client.py
node clients/node/demo_client.mjs
```

## How it works

```mermaid
flowchart LR
  H[MCP host] -- stdio --> M[src/mcp.rs]
  P[A2A client] -- HTTP --> A[src/a2a]
  M --> T[src/tools.rs]
  A --> T
  T --> C[src/core: diff and scoring]
```

Both servers call the same tool table in `src/tools.rs`. Add a tool there and it shows up in MCP `tools/list` and in the A2A Agent Card at once, and either protocol gives you the same numbers back.

## Limits

- HTTP/2, TLS and chunked request bodies are out of scope. Put a reverse proxy in front if you need them (ADR-001 in [DECISIONS.md](DECISIONS.md)).
- The A2A server binds to loopback by default. It refuses other addresses unless you pass both `--allow-nonlocal` and `--auth-token`.
- Tasks live in memory only and are lost on restart. The ledger keeps 1024 tasks by default and drops the oldest finished ones first.
- Each A2A task `id` is accepted once; a repeated `id` returns `-32602`.
- CI runs on Ubuntu and Windows. Other platforms are not tested.

## Learn more

- [docs/protocols.md](docs/protocols.md): every method, limit and flag, plus the architecture diagram
- [docs/benchmarks.md](docs/benchmarks.md): Rust vs Python `difflib`, and protocol round-trip latency
- [docs/STATE_MACHINE_AUDIT.md](docs/STATE_MACHINE_AUDIT.md): audit of stateful and concurrent flows
- [DECISIONS.md](DECISIONS.md): architecture decision records
- [AGENTS.md](AGENTS.md): invariants and module map for coding agents

## License

MIT. Copyright (c) 2026 Seokhwan An. See [LICENSE](LICENSE).

<sub>Made by [Gwijebi](https://wndi1130-dot.github.io/).</sub>
