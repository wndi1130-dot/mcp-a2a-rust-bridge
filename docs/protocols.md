# Protocols and engine reference

This page holds the detailed feature list that used to live in the README. For the short version, see the [README](../README.md).

![mcp-a2a-rust-bridge architecture](architecture.svg)

## Core engine (`src/core/`)

- `diff_words`: line-anchored Patience diff, then character-level Myers diff inside changed blocks, then fixed-point word-boundary expansion. `apply_hunks` rebuilds the edited text losslessly, and edits never cut a word in half, both for Korean spacing fixes (`갈래로나누었다.` → `갈래로 나누었다.`) and English revisions.
- `evaluate_edit`: scores an AI candidate revision against a human reference revision of the same draft. It reports spot precision, recall and F1 (`spot_*`), exact-edit F1 (`exact_*`), edit rate, preservation rate, over-edits (`candidate_only`), missed edits, and character and word edit distance.
- `batch_benchmark`: scores many `(draft, candidate, reference)` samples in one call and returns micro and macro F1 plus the mean preservation rate.

All three tools are defined once in `src/tools.rs` and called the same way by the MCP server (`src/mcp.rs`) and the A2A server (`src/a2a/protocol.rs`). See ADR-003 in [DECISIONS.md](../DECISIONS.md).

## Protocol 1: MCP over stdio (`mcp-a2a-bridge mcp`)

- JSON-RPC 2.0 methods: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`.
- Detects both NDJSON (one JSON message per line) and `Content-Length` framing.
- Explicit session state machine: `Uninitialized → Initializing → Ready → Closed`.
- 4 MiB frame cap by default (`--max-message-bytes BYTES` to change it). Shuts down cleanly on stdin EOF.

## Protocol 2: A2A over HTTP/1.1 (`mcp-a2a-bridge a2a`)

- `GET /.well-known/agent.json` (also `/.well-known/agent-card.json`): the A2A Agent Card, listing capabilities, input and output modes, and the 3 skills.
- `POST /`: JSON-RPC 2.0 `tasks/send`, `message/send`, `tasks/get`, `tasks/cancel`.
- `GET /health`: small JSON health and task-ledger report.
- The server is built on `std::net::TcpListener` only:
  - read and write timeouts of 5 s, 16 KiB header limit, 2 MiB body cap (rejected with `413` before allocating);
  - at most 32 concurrent connections by default, extra ones get `503`;
  - nonblocking `accept()` with 10 ms polling and a loopback wake-up on shutdown;
  - optional `--idle-timeout-secs`;
  - a bounded in-memory `TaskLedger` (`submitted → working → completed | failed | canceled`). When full, it evicts the oldest finished task first and never evicts tasks that are still running (ADR-004).

### A2A command-line flags

From `mcp-a2a-bridge a2a --help`:

```text
mcp-a2a-bridge a2a [--bind 127.0.0.1:8787] [--public-url URL]
  [--max-tasks 1024] [--timeout-ms 5000] [--max-body-bytes 2097152]
  [--max-connections 32] [--idle-timeout-secs SECS]
  [--auth-token TOKEN] [--allow-nonlocal] [--allow-host HOST]
```

Binding to an address other than loopback is refused unless you pass both `--allow-nonlocal` and `--auth-token`.

### Example: send a task with curl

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

## Cross-language demo clients

- Python 3 standard-library client: [`clients/python/demo_client.py`](../clients/python/demo_client.py)
- Node.js ESM client: [`clients/node/demo_client.mjs`](../clients/node/demo_client.mjs)

Both start the compiled Rust binary and walk the full MCP stdio lifecycle (`initialize → tools/list → tools/call` on all 3 tools → clean EOF exit). Then they start an A2A server on an ephemeral port (`127.0.0.1:0`) and check `GET /health → GET /.well-known/agent.json → POST / tasks/send → tasks/get → message/send`.

## Engineering rules

- `#![forbid(unsafe_code)]`, and `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]` on library and runtime code.
- Dependencies: `getrandom`, `serde`, `serde_json`, `similar`. No HTTP or async runtime crate. `Cargo.lock` holds 17 packages, this crate included.
- [STATE_MACHINE_AUDIT.md](STATE_MACHINE_AUDIT.md): 7-column audit of the stateful, timed, concurrent and subprocess flows.
- [DECISIONS.md](../DECISIONS.md): architecture decision records.
- [AGENTS.md](../AGENTS.md): invariants and module map for coding agents.
