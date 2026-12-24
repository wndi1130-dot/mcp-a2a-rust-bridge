# Benchmark Report — `mcp-a2a-rust-bridge`

- **Generated (UTC)**: `2026-12-02T19:19:12Z`
- **OS / Arch**: `Windows 11 AMD64`
- **Rust Toolchain**: `rustc 1.100.1 (20ddd0171 2026-11-25)` (`--release` build)
- **Python Baseline**: `3.13.13` (pure stdlib `difflib.SequenceMatcher`)
- **Corpus**: `evals/corpus.json` (Korean + English bilingual documents: short / medium / long)

## 1. Core Engine: Rust (`mcp-a2a-bridge`) vs Pure Python (`difflib`)

### 1a. `diff_words` (Word-Boundary Diff)

| Tier | Chars | Iterations | Rust p50 (us) | Rust p95 (us) | Rust ops/s | Python p50 (us) | Python p95 (us) | Python ops/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short` | 95 | 300 | 22.0 | 30.5 | 41,867.9 | 144.7 | 182.5 | 6,613.1 | **6.3x** |
| `medium` | 498 | 300 | 152.7 | 243.6 | 5,969.3 | 2113.4 | 2758.4 | 445.5 | **13.4x** |
| `long` | 2504 | 300 | 241.2 | 332.6 | 3,850.6 | 6201.6 | 7726.9 | 155.6 | **24.8x** |

### 1b. `evaluate_edit` (Full Edit-Eval: Dual Diff + Span Alignment + Edit Distance)

| Tier | Chars | Iterations | Rust p50 (us) | Rust p95 (us) | Rust ops/s | Python p50 (us) | Python p95 (us) | Python ops/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short` | 95 | 300 | 69.0 | 89.2 | 13,340.9 | 359.8 | 490.4 | 2,631.8 | **5.1x** |
| `medium` | 498 | 300 | 825.9 | 920.9 | 1,188.0 | 8031.9 | 11002.0 | 121.8 | **9.8x** |
| `long` | 2504 | 300 | 1135.1 | 1442.3 | 851.8 | 99652.4 | 130217.3 | 9.8 | **87.2x** |

## 2. Live Protocol Round-Trip Latency (Medium Bilingual Document)

| Transport | Operation | Calls | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (req/s) |
|---|---|---:|---:|---:|---:|---:|
| **MCP stdio (NDJSON)** | `tools/call` (`evaluate_edit`) | 100 | 1.940 | **1.850** | **2.710** | 515.0 |
| **Google A2A HTTP/1.1** | `POST /` `tasks/send` (`evaluate_edit`) | 100 | 12.552 | **10.883** | **22.923** | 79.7 |

## 3. Reproducibility

```bash
cargo build --release
python evals/run_benchmark.py --iterations 300 --protocol-calls 100
```

> Note: A2A HTTP round-trip measurements open a fresh TCP connection per request (`Connection: close`)
> via Python `urllib.request`, representing worst-case non-pooled client overhead on localhost.
