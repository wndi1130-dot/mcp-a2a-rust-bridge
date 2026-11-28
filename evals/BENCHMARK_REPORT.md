# Benchmark Report — `mcp-a2a-rust-bridge`

- **Generated (UTC)**: `2026-11-28T18:30:24Z`
- **OS / Arch**: `Windows 11 AMD64`
- **Rust Toolchain**: `rustc 1.100.1 (20ddd0171 2026-11-25)` (`--release` build)
- **Python Baseline**: `3.13.13` (pure stdlib `difflib.SequenceMatcher`)
- **Corpus**: `evals/corpus.json` (Korean + English bilingual documents: short / medium / long)

## 1. Core Engine: Rust (`mcp-a2a-bridge`) vs Pure Python (`difflib`)

### 1a. `diff_words` (Word-Boundary Diff)

| Tier | Chars | Iterations | Rust p50 (us) | Rust p95 (us) | Rust ops/s | Python p50 (us) | Python p95 (us) | Python ops/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short` | 95 | 300 | 16.4 | 16.9 | 59,826.5 | 112.0 | 128.2 | 8,592.9 | **7.0x** |
| `medium` | 498 | 300 | 112.5 | 124.5 | 8,552.7 | 1497.5 | 1828.7 | 646.5 | **13.2x** |
| `long` | 2504 | 300 | 176.3 | 247.4 | 5,236.3 | 3604.4 | 4284.8 | 271.7 | **19.3x** |

### 1b. `evaluate_edit` (Full Edit-Eval: Dual Diff + Span Alignment + Edit Distance)

| Tier | Chars | Iterations | Rust p50 (us) | Rust p95 (us) | Rust ops/s | Python p50 (us) | Python p95 (us) | Python ops/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short` | 95 | 300 | 37.0 | 39.7 | 26,478.8 | 277.9 | 332.3 | 3,472.1 | **7.6x** |
| `medium` | 498 | 300 | 401.6 | 442.8 | 2,429.8 | 4801.6 | 5405.7 | 204.5 | **11.9x** |
| `long` | 2504 | 300 | 770.0 | 903.4 | 1,261.6 | 65381.1 | 74750.5 | 14.8 | **85.3x** |

## 2. Live Protocol Round-Trip Latency (Medium Bilingual Document)

| Transport | Operation | Calls | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (req/s) |
|---|---|---:|---:|---:|---:|---:|
| **MCP stdio (NDJSON)** | `tools/call` (`evaluate_edit`) | 100 | 0.822 | **0.797** | **1.045** | 1,216.1 |
| **Google A2A HTTP/1.1** | `POST /` `tasks/send` (`evaluate_edit`) | 100 | 13.340 | **15.825** | **18.519** | 75.0 |

## 3. Reproducibility

```bash
cargo build --release
python evals/run_benchmark.py --iterations 300 --protocol-calls 100
```

> Note: A2A HTTP round-trip measurements open a fresh TCP connection per request (`Connection: close`)
> via Python `urllib.request`, representing worst-case non-pooled client overhead on localhost.
