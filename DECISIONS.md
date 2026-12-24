# Architecture Decision Records (DECISIONS.md)

## ADR-001: Zero External HTTP/Async Runtime Dependencies

- **Status**: Accepted
- **Context**: Agent bridges are frequently spawned as local MCP subprocesses or lightweight sidecar A2A servers across Windows, Linux, and macOS CI/developer machines. Pulling in `tokio` + `hyper` + `axum` adds 80+ transitive crates, multi-minute cold compiles, and larger binary footprints for a request/response JSON-RPC workload.
- **Decision**: Implement the A2A HTTP/1.1 server directly on `std::net::TcpListener` with explicit `read_timeout`/`write_timeout`, strict header/body caps (`16 KiB` / `2 MiB`), RAII-guarded concurrency permits (`max_concurrent_connections`), and cooperative non-blocking accept shutdown. Keep direct crate dependencies strictly to `getrandom`, `serde`, `serde_json`, and `similar` (17 `Cargo.lock` entries total including `mcp-a2a-bridge`).
- **Consequences**:
  - Fast clean builds (~5–15s) and tiny release binaries across Windows/Linux/macOS.
  - Trade-off: HTTP/2, TLS termination, and `Transfer-Encoding: chunked` are intentionally out of scope; deploy behind a reverse proxy (Caddy/Nginx/Envoy) when exposing over public networks.

## ADR-002: Line-Patience + Character-Myers + Fixed-Point Word-Boundary Expansion

- **Status**: Accepted
- **Context**: Pure word-token diffing breaks alignment on Korean spacing corrections (`갈래로나누었다.` → `갈래로 나누었다.`) because token counts shift and edits drift across sentence boundaries. Pure character diffing splits mid-syllable/mid-word, producing unreadable fragments for LLM edit evaluation.
- **Decision**: Anchor unchanged lines with Patience diff, compute character-level Myers deltas inside changed line blocks (tracking sequential cursors to guard against opposite-side index drift), expand spans symmetrically to word/eojeol boundaries until fixed point, and merge small unchanged gaps without crossing sentence terminators or newlines.
- **Consequences**:
  - Guarantees lossless roundtrip reconstruction (`apply_hunks(base, &hunks) == Some(edited)`) and zero mid-word boundary violations on both Korean and English text.
  - Enables reliable span-overlap scoring (`spot_precision`, `spot_recall`, `spot_f1`) and explicit `spacing_only` classification.

## ADR-003: Single Core Engine Behind Dual MCP + Google A2A Protocols

- **Status**: Accepted
- **Context**: In 2026 multi-agent stacks, local tool execution standardizes on Anthropic MCP (JSON-RPC 2.0 over stdio), while cross-agent delegation and service discovery standardize on Google A2A (`/.well-known/agent.json` + JSON-RPC 2.0 task lifecycle over HTTP). Maintaining separate implementations causes metric drift between local IDE evaluation and remote orchestrator pipelines.
- **Decision**: Place all schema definitions and argument validation in `src/tools.rs`, invoked identically by `src/mcp.rs` (`tools/call`) and `src/a2a/protocol.rs` (`tasks/send`, `message/send`).
- **Consequences**:
  - Identical numerical outputs across MCP and A2A clients (Python, Node/TS, or Rust).
  - Adding a fourth evaluation tool automatically surfaces in both MCP `tools/list` and the A2A Agent Card.

## ADR-004: Bounded In-Memory A2A Task Ledger with Terminal-First FIFO Eviction

- **Status**: Accepted
- **Context**: An unbounded `HashMap<String, TaskRecord>` in an HTTP server leaks memory linearly with request count.
- **Decision**: Cap `TaskLedger` retained capacity at `max_tasks` (default `1024`). When inserting at capacity, evict the oldest task in a terminal state (`completed`, `failed`, or `canceled`) first; if `max_tasks` slots are already live (`submitted` or `working`), never evict live tasks and permit up to `MAX_INFLIGHT_HEADROOM` (`64`) additional concurrent active slots before rejecting new submissions with `BridgeError::Protocol` (`-32600`) until capacity frees. Enforce legal transitions via a pure `can_transition(from, to)` function.
- **Consequences**:
  - Predictable upper bound on heap memory under sustained traffic while preserving full `tasks/get` state transition history (`submitted -> working -> completed|failed`) for recent tasks.
