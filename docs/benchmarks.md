# Benchmarks

These numbers were moved here from the README unchanged. They come from [`evals/BENCHMARK_REPORT.md`](../evals/BENCHMARK_REPORT.md) (generated `2026-12-02T19:19:12Z`) and [`evals/results.json`](../evals/results.json). Later commits changed the diff code, so treat them as a snapshot from that date, not a measurement of the current `main`.

Setup: `Windows 11 AMD64`, `rustc 1.100.1 --release`, `Python 3.13.13`, the Korean and English corpus in [`evals/corpus.json`](../evals/corpus.json), 300 iterations per tier, guarded with `std::hint::black_box`.

## Rust core vs pure Python `difflib`

| Tier (ko+en) | Chars | `diff_words` Rust p50 | `diff_words` Python p50 | Diff Speedup | `evaluate_edit` Rust p50 | `evaluate_edit` Python p50 | Eval Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short` | 95 | 22.0 µs (41,868 ops/s) | 144.7 µs (6,613 ops/s) | **6.33×** | 69.0 µs (13,341 ops/s) | 359.8 µs (2,632 ops/s) | **5.07×** |
| `medium` | 498 | 152.7 µs (5,969 ops/s) | 2,113.4 µs (445 ops/s) | **13.40×** | 825.9 µs (1,188 ops/s) | 8,031.9 µs (122 ops/s) | **9.75×** |
| `long` | 2,504 | 241.2 µs (3,851 ops/s) | 6,201.6 µs (156 ops/s) | **24.75×** | 1,135.1 µs (852 ops/s) | 99,652.4 µs (10 ops/s) | **87.25×** |

## Live protocol round trip (medium bilingual document, 100 calls)

| Transport | Operation | p50 Latency | p95 Latency | Throughput |
|---|---|---:|---:|---:|
| **MCP stdio (NDJSON)** | `tools/call` (`evaluate_edit`) | **1.850 ms** | **2.710 ms** | 515.1 req/s |
| **Google A2A HTTP/1.1** | `POST /` `tasks/send` (unpooled `urllib`) | **10.883 ms** | **22.923 ms** | 79.7 req/s |

The A2A client opens a fresh TCP connection for every request (`Connection: close`), so this is the worst case for an unpooled client on localhost.

## Reproduce

```bash
cargo build --release
python evals/run_benchmark.py --iterations 300 --protocol-calls 100
```

The binary also has a quick built-in benchmark: `mcp-a2a-bridge bench [--corpus PATH] [--iterations 200] [--json]`.
