# AGENTS.md — Working Guidelines for Coding Agents

This repository (`mcp-a2a-rust-bridge`) provides a single-binary Rust bridge exposing multilingual word-boundary diff and LLM edit evaluation over both **MCP (JSON-RPC 2.0 stdio)** and **Google A2A (HTTP/1.1 + Agent Card)**.

## Non-Negotiable Engineering Invariants

1. **Zero `unsafe` code**: `#![forbid(unsafe_code)]` is enforced at both `Cargo.toml` and crate root levels.
2. **Zero panics on runtime paths**: `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]` is enforced across `src/`. All runtime errors must propagate through `Result<T, BridgeError>`.
3. **Minimal dependency surface**: Keep `Cargo.toml` restricted to `getrandom`, `serde`, `serde_json`, and `similar`. Do not pull in async/HTTP frameworks (`tokio`, `hyper`, `axum`, `reqwest`) unless an ADR in `DECISIONS.md` explicitly supersedes ADR-001.
4. **Pure core vs. I/O boundary**:
   - `src/core/` (`text.rs`, `diff.rs`, `eval.rs`) must remain pure and deterministic (no filesystem, network, or wall-clock calls).
   - `src/clock.rs` provides the injectable `Clock` trait (`SystemClock` / `FakeClock`).
5. **Bounded resources**:
   - MCP stdio frames are bounded (`DEFAULT_MAX_MCP_MESSAGE_BYTES = 4 MiB`).
   - A2A HTTP enforces read/write timeouts (`5s`), header limit (`16 KiB`), body limit (`2 MiB`), concurrent connection cap (`32`), and bounded `TaskLedger` capacity (`1024`, oldest-terminal-first FIFO eviction).
6. **Audit updates**: Whenever you add or modify a state machine, wait loop, lock, timeout, or child process lifecycle, update `docs/STATE_MACHINE_AUDIT.md`.

## Module Map

- `src/core/text.rs`: Lossless tokenization, UTF-8 BOM/CRLF normalization, sentence/paragraph boundary detection.
- `src/core/diff.rs`: Line-anchored Patience + char-level Myers + fixed-point word-boundary expansion (`diff_words`).
- `src/core/eval.rs`: Span-aligned spot/exact precision, recall, F1, edit/preservation rates, and edit distance (`evaluate_edit`, `batch_benchmark`).
- `src/tools.rs`: Shared 3-tool JSON schema catalog and validated dispatcher used by both protocols.
- `src/mcp.rs`: MCP JSON-RPC 2.0 stdio server (`McpSession` + NDJSON / `Content-Length` framing).
- `src/a2a/ledger.rs`: Bounded thread-safe `TaskLedger` with explicit `TaskState` transitions.
- `src/a2a/protocol.rs`: Google A2A Agent Card (`/.well-known/agent.json`) and JSON-RPC 2.0 dispatcher (`tasks/send`, `message/send`, `tasks/get`, `tasks/cancel`).
- `src/a2a/http.rs`: Zero-dependency `std::net::TcpListener` HTTP/1.1 server with cooperative shutdown and idle timeout.
- `src/bench.rs`: Built-in `bench` subcommand.
- `clients/python/demo_client.py` & `clients/node/demo_client.mjs`: Zero-dependency cross-language E2E verification clients.
- `evals/run_benchmark.py` & `evals/corpus.json`: Reproducible Rust vs Python `difflib` and live protocol latency benchmarks.

## Verification Commands

```bash
cargo fmt -- --check
cargo clippy --all-targets -- -D warnings
cargo test -j 2
cargo build --release -j 2
python clients/python/demo_client.py
node clients/node/demo_client.mjs
```
