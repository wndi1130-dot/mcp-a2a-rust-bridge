#!/usr/bin/env python3
# rust-exception: platform Baseline comparison against Python stdlib difflib for benchmark
"""Measured benchmark suite comparing:
1. Rust `mcp-a2a-bridge` core engine vs Pure Python stdlib `difflib.SequenceMatcher` baseline
   across short, medium, and long Korean+English bilingual documents.
2. Live MCP stdio JSON-RPC 2.0 round-trip latency (p50/p95/mean ms).
3. Live Google A2A HTTP/1.1 round-trip latency (p50/p95/mean ms).

Writes structured metrics to `evals/results.json` and a human-readable report to
`evals/BENCHMARK_REPORT.md`.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def resolve_binary(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Binary not found: {p}")
        return p
    exe_name = "mcp-a2a-bridge.exe" if os.name == "nt" else "mcp-a2a-bridge"
    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / exe_name)
        candidates.append(Path(cargo_target) / "debug" / exe_name)
    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root / "target" / "release" / exe_name)
    candidates.append(repo_root / "target" / "debug" / exe_name)
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("Could not find compiled mcp-a2a-bridge binary")


def percentile(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, round((len(ordered) - 1) * p))
    return ordered[idx]


# ---- Pure Python stdlib difflib baseline (equivalent word-boundary diff + edit-eval) ----

def py_word_boundary_diff(base: str, edited: str) -> list[tuple[int, int, int, int, str, str]]:
    """Pure Python stdlib `difflib.SequenceMatcher` line-anchored char diff expanded to word boundaries."""
    base_lines = base.splitlines(keepends=True)
    edit_lines = edited.splitlines(keepends=True)
    b_starts = [0]
    for ln in base_lines:
        b_starts.append(b_starts[-1] + len(ln))
    e_starts = [0]
    for ln in edit_lines:
        e_starts.append(e_starts[-1] + len(ln))

    raw_spans: list[list[int]] = []
    line_sm = difflib.SequenceMatcher(None, base_lines, edit_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in line_sm.get_opcodes():
        if tag == "equal":
            continue
        a, b = b_starts[i1], b_starts[i2]
        c, d = e_starts[j1], e_starts[j2]
        char_sm = difflib.SequenceMatcher(None, base[a:b], edited[c:d], autojunk=False)
        for ctag, ci1, ci2, cj1, cj2 in char_sm.get_opcodes():
            if ctag == "equal":
                continue
            os_, oe, ns, ne = a + ci1, a + ci2, c + cj1, c + cj2
            if raw_spans and raw_spans[-1][1] == os_ and raw_spans[-1][3] == ns:
                raw_spans[-1][1] = oe
                raw_spans[-1][3] = ne
            else:
                raw_spans.append([os_, oe, ns, ne])

    # Expand to word boundaries symmetrically.
    blen = len(base)
    elen = len(edited)
    expanded: list[list[int]] = []
    for sp in raw_spans:
        os_, oe, ns, ne = sp
        while os_ > 0 and not base[os_ - 1].isspace() and (
            (oe > os_ and not base[os_].isspace())
            or (ne > ns and not edited[ns].isspace())
        ):
            if expanded and os_ == expanded[-1][1]:
                prev = expanded.pop()
                os_, ns = prev[0], prev[2]
            else:
                os_ -= 1
                ns -= 1
        while oe < blen and not base[oe].isspace() and (
            (oe > os_ and not base[oe - 1].isspace())
            or (ne > ns and not edited[ne - 1].isspace())
        ):
            oe += 1
            ne = min(elen, ne + 1)
        if expanded and os_ <= expanded[-1][1]:
            expanded[-1][1] = max(expanded[-1][1], oe)
            expanded[-1][3] = max(expanded[-1][3], ne)
        else:
            expanded.append([os_, oe, ns, ne])

    return [(os_, oe, ns, ne, base[os_:oe], edited[ns:ne]) for os_, oe, ns, ne in expanded]


def py_spans_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    if a0 == a1 and b0 == b1:
        return a0 == b0
    if a0 == a1:
        return b0 <= a0 < b1
    if b0 == b1:
        return a0 <= b0 < a1
    return a0 < b1 and b0 < a1


def py_evaluate_edit(draft: str, candidate: str, reference: str) -> dict[str, Any]:
    truth = py_word_boundary_diff(draft, reference)
    cand = py_word_boundary_diff(draft, candidate)
    cand_hit = [False] * len(cand)
    spot_hits = 0
    same_edit = 0
    for t0, t1, _tn0, _tn1, _told, tnew in truth:
        matched = False
        exact = False
        tnew_ns = "".join(tnew.split())
        for idx, (c0, c1, _cn0, _cn1, _cold, cnew) in enumerate(cand):
            if py_spans_overlap(t0, t1, c0, c1):
                matched = True
                cand_hit[idx] = True
                if t0 == c0 and t1 == c1 and "".join(cnew.split()) == tnew_ns:
                    exact = True
        if matched:
            spot_hits += 1
        if exact:
            same_edit += 1
    cand_only = sum(1 for h in cand_hit if not h)
    # Approximate char distance via difflib SequenceMatcher on candidate vs reference.
    sm = difflib.SequenceMatcher(None, candidate, reference, autojunk=False)
    char_dist = sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
    )
    return {
        "truth_hunks": len(truth),
        "cand_hunks": len(cand),
        "spot_hits": spot_hits,
        "same_edit": same_edit,
        "cand_only": cand_only,
        "char_dist": char_dist,
    }


def benchmark_python_baseline(corpus: list[dict[str, Any]], iterations: int) -> list[dict[str, Any]]:
    warmup = min(5, iterations)
    tiers: list[dict[str, Any]] = []
    for entry in corpus:
        draft = entry["draft"]
        candidate = entry["candidate"]
        reference = entry["reference"]
        for _ in range(warmup):
            py_word_boundary_diff(draft, reference)
            py_evaluate_edit(draft, candidate, reference)

        diff_us: list[float] = []
        t_start = time.perf_counter()
        for _ in range(iterations):
            t0 = time.perf_counter()
            py_word_boundary_diff(draft, reference)
            diff_us.append((time.perf_counter() - t0) * 1_000_000.0)
        diff_total_ms = (time.perf_counter() - t_start) * 1000.0

        eval_us: list[float] = []
        t_start = time.perf_counter()
        for _ in range(iterations):
            t0 = time.perf_counter()
            py_evaluate_edit(draft, candidate, reference)
            eval_us.append((time.perf_counter() - t0) * 1_000_000.0)
        eval_total_ms = (time.perf_counter() - t_start) * 1000.0

        tiers.append(
            {
                "tier": entry["tier"],
                "language": entry["language"],
                "draft_chars": len(draft),
                "iterations": iterations,
                "diff_total_ms": round(diff_total_ms, 3),
                "diff_ops_per_sec": round(iterations / max(diff_total_ms / 1000.0, 1e-9), 2),
                "diff_p50_us": round(percentile(diff_us, 0.50), 2),
                "diff_p95_us": round(percentile(diff_us, 0.95), 2),
                "eval_total_ms": round(eval_total_ms, 3),
                "eval_ops_per_sec": round(iterations / max(eval_total_ms / 1000.0, 1e-9), 2),
                "eval_p50_us": round(percentile(eval_us, 0.50), 2),
                "eval_p95_us": round(percentile(eval_us, 0.95), 2),
            }
        )
    return tiers


def benchmark_rust_core(binary: Path, corpus_path: Path, iterations: int) -> dict[str, Any]:
    out = subprocess.check_output(
        [str(binary), "bench", "--corpus", str(corpus_path), "--iterations", str(iterations), "--json"],
        text=True,
        encoding="utf-8",
    )
    return json.loads(out)


def benchmark_mcp_stdio(binary: Path, sample: dict[str, Any], calls: int) -> dict[str, Any]:
    proc = subprocess.Popen(
        [str(binary), "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None

        def rpc(obj: dict[str, Any]) -> dict[str, Any]:
            proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        rpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "bench", "version": "1"}},
            }
        )
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        # Warmup
        for i in range(10):
            rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 10 + i,
                    "method": "tools/call",
                    "params": {
                        "name": "evaluate_edit",
                        "arguments": {
                            "draft": sample["draft"],
                            "candidate": sample["candidate"],
                            "reference": sample["reference"],
                        },
                    },
                }
            )

        lat_ms: list[float] = []
        t_all = time.perf_counter()
        for i in range(calls):
            t0 = time.perf_counter()
            resp = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 1000 + i,
                    "method": "tools/call",
                    "params": {
                        "name": "evaluate_edit",
                        "arguments": {
                            "draft": sample["draft"],
                            "candidate": sample["candidate"],
                            "reference": sample["reference"],
                        },
                    },
                }
            )
            dt = (time.perf_counter() - t0) * 1000.0
            assert resp["result"]["isError"] is False
            lat_ms.append(dt)
        total_ms = (time.perf_counter() - t_all) * 1000.0

        proc.stdin.close()
        proc.wait(timeout=5)
        return {
            "transport": "mcp_stdio_ndjson",
            "tool": "evaluate_edit",
            "tier": sample["tier"],
            "calls": calls,
            "total_ms": round(total_ms, 2),
            "ops_per_sec": round(calls / max(total_ms / 1000.0, 1e-9), 2),
            "mean_ms": round(sum(lat_ms) / len(lat_ms), 3),
            "p50_ms": round(percentile(lat_ms, 0.50), 3),
            "p95_ms": round(percentile(lat_ms, 0.95), 3),
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3)


def benchmark_a2a_http(binary: Path, sample: dict[str, Any], calls: int) -> dict[str, Any]:
    proc = subprocess.Popen(
        [str(binary), "a2a", "--bind", "127.0.0.1:0", "--max-tasks", "256", "--idle-timeout-secs", "60"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        assert proc.stderr is not None
        ready = proc.stderr.readline().strip()
        assert ready.startswith("LISTENING "), ready
        base_url = ready.removeprefix("LISTENING ").strip()

        def post_rpc(payload: dict[str, Any]) -> dict[str, Any]:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/",
                data=raw,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        # Warmup
        for i in range(5):
            post_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": i,
                    "method": "tasks/send",
                    "params": {
                        "message": {
                            "role": "user",
                            "parts": [
                                {
                                    "kind": "data",
                                    "data": {
                                        "skill": "evaluate_edit",
                                        "arguments": {
                                            "draft": sample["draft"],
                                            "candidate": sample["candidate"],
                                            "reference": sample["reference"],
                                        },
                                    },
                                }
                            ],
                        }
                    },
                }
            )

        lat_ms: list[float] = []
        t_all = time.perf_counter()
        for i in range(calls):
            t0 = time.perf_counter()
            resp = post_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 2000 + i,
                    "method": "tasks/send",
                    "params": {
                        "message": {
                            "role": "user",
                            "parts": [
                                {
                                    "kind": "data",
                                    "data": {
                                        "skill": "evaluate_edit",
                                        "arguments": {
                                            "draft": sample["draft"],
                                            "candidate": sample["candidate"],
                                            "reference": sample["reference"],
                                        },
                                    },
                                }
                            ],
                        }
                    },
                }
            )
            dt = (time.perf_counter() - t0) * 1000.0
            assert resp["result"]["status"]["state"] == "completed"
            lat_ms.append(dt)
        total_ms = (time.perf_counter() - t_all) * 1000.0

        return {
            "transport": "a2a_http_localhost",
            "method": "tasks/send (evaluate_edit)",
            "tier": sample["tier"],
            "calls": calls,
            "total_ms": round(total_ms, 2),
            "ops_per_sec": round(calls / max(total_ms / 1000.0, 1e-9), 2),
            "mean_ms": round(sum(lat_ms) / len(lat_ms), 3),
            "p50_ms": round(percentile(lat_ms, 0.50), 3),
            "p95_ms": round(percentile(lat_ms, 0.95), 3),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def render_markdown_report(results: dict[str, Any]) -> str:
    env = results["environment"]
    lines = [
        "# Benchmark Report — `mcp-a2a-rust-bridge`",
        "",
        f"- **Generated (UTC)**: `{results['generated_at_utc']}`",
        f"- **OS / Arch**: `{env['os']} {env['machine']}`",
        f"- **Rust Toolchain**: `{env['rustc_version']}` (`--release` build)",
        f"- **Python Baseline**: `{env['python_version']}` (pure stdlib `difflib.SequenceMatcher`)",
        f"- **Corpus**: `evals/corpus.json` (Korean + English bilingual documents: short / medium / long)",
        "",
        "## 1. Core Engine: Rust (`mcp-a2a-bridge`) vs Pure Python (`difflib`)",
        "",
        "### 1a. `diff_words` (Word-Boundary Diff)",
        "",
        "| Tier | Chars | Iterations | Rust p50 (us) | Rust p95 (us) | Rust ops/s | Python p50 (us) | Python p95 (us) | Python ops/s | Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in results["core_comparison"]:
        lines.append(
            f"| `{c['tier']}` | {c['draft_chars']} | {c['iterations']} | "
            f"{c['rust']['diff_p50_us']:.1f} | {c['rust']['diff_p95_us']:.1f} | {c['rust']['diff_ops_per_sec']:,.1f} | "
            f"{c['python']['diff_p50_us']:.1f} | {c['python']['diff_p95_us']:.1f} | {c['python']['diff_ops_per_sec']:,.1f} | "
            f"**{c['diff_speedup_x']:.1f}x** |"
        )

    lines.extend(
        [
            "",
            "### 1b. `evaluate_edit` (Full Edit-Eval: Dual Diff + Span Alignment + Edit Distance)",
            "",
            "| Tier | Chars | Iterations | Rust p50 (us) | Rust p95 (us) | Rust ops/s | Python p50 (us) | Python p95 (us) | Python ops/s | Speedup |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in results["core_comparison"]:
        lines.append(
            f"| `{c['tier']}` | {c['draft_chars']} | {c['iterations']} | "
            f"{c['rust']['eval_p50_us']:.1f} | {c['rust']['eval_p95_us']:.1f} | {c['rust']['eval_ops_per_sec']:,.1f} | "
            f"{c['python']['eval_p50_us']:.1f} | {c['python']['eval_p95_us']:.1f} | {c['python']['eval_ops_per_sec']:,.1f} | "
            f"**{c['eval_speedup_x']:.1f}x** |"
        )

    mcp = results["mcp_stdio_roundtrip"]
    a2a = results["a2a_http_roundtrip"]
    lines.extend(
        [
            "",
            "## 2. Live Protocol Round-Trip Latency (Medium Bilingual Document)",
            "",
            "| Transport | Operation | Calls | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (req/s) |",
            "|---|---|---:|---:|---:|---:|---:|",
            f"| **MCP stdio (NDJSON)** | `tools/call` (`evaluate_edit`) | {mcp['calls']} | {mcp['mean_ms']:.3f} | **{mcp['p50_ms']:.3f}** | **{mcp['p95_ms']:.3f}** | {mcp['ops_per_sec']:,.1f} |",
            f"| **Google A2A HTTP/1.1** | `POST /` `tasks/send` (`evaluate_edit`) | {a2a['calls']} | {a2a['mean_ms']:.3f} | **{a2a['p50_ms']:.3f}** | **{a2a['p95_ms']:.3f}** | {a2a['ops_per_sec']:,.1f} |",
            "",
            "## 3. Reproducibility",
            "",
            "```bash",
            "cargo build --release",
            "python evals/run_benchmark.py --iterations 300 --protocol-calls 100",
            "```",
            "",
            "> Note: A2A HTTP round-trip measurements open a fresh TCP connection per request (`Connection: close`)",
            "> via Python `urllib.request`, representing worst-case non-pooled client overhead on localhost.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Rust vs Python & protocol round-trip benchmarks")
    parser.add_argument("--bin", dest="binary", help="Path to release mcp-a2a-bridge binary")
    parser.add_argument("--iterations", type=int, default=300, help="Core iterations per tier")
    parser.add_argument("--protocol-calls", type=int, default=100, help="Live RPC calls per protocol")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    corpus_path = repo_root / "evals" / "corpus.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    binary = resolve_binary(args.binary)

    rustc_ver = "unknown"
    try:
        rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    except OSError:
        pass

    rust_report = benchmark_rust_core(binary, corpus_path, args.iterations)
    py_tiers = benchmark_python_baseline(corpus, args.iterations)

    comparison = []
    for r, p in zip(rust_report["tiers"], py_tiers):
        diff_speedup = p["diff_total_ms"] / max(r["diff_total_ms"], 1e-6)
        eval_speedup = p["eval_total_ms"] / max(r["eval_total_ms"], 1e-6)
        comparison.append(
            {
                "tier": r["tier"],
                "language": r["language"],
                "draft_chars": r["draft_chars"],
                "iterations": r["iterations"],
                "rust": r,
                "python": p,
                "diff_speedup_x": round(diff_speedup, 2),
                "eval_speedup_x": round(eval_speedup, 2),
            }
        )

    medium_sample = next((c for c in corpus if c["tier"] == "medium"), corpus[0])
    mcp_rt = benchmark_mcp_stdio(binary, medium_sample, args.protocol_calls)
    a2a_rt = benchmark_a2a_http(binary, medium_sample, args.protocol_calls)

    results = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "python_version": sys.version.split()[0],
            "rustc_version": rustc_ver,
        },
        "core_comparison": comparison,
        "mcp_stdio_roundtrip": mcp_rt,
        "a2a_http_roundtrip": a2a_rt,
    }

    (repo_root / "evals" / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (repo_root / "evals" / "BENCHMARK_REPORT.md").write_text(
        render_markdown_report(results), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
