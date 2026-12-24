#!/usr/bin/env python3
# rust-exception: platform Cross-language Python client for MCP+A2A interop demo
"""Zero-dependency Python 3 E2E client verifying both MCP stdio and Google A2A HTTP
against the compiled Rust `mcp-a2a-bridge` binary.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Hard deadline (seconds) for any single blocking read from a subprocess pipe.
READ_DEADLINE_SECS = 10.0


class _LineReader:
    """Reads newline-delimited lines from a pipe on a daemon thread.

    This gives every read a deadline (``readline`` on a pipe has none) and keeps the pipe
    drained so a chatty child can never block on a full stderr/stdout buffer.
    """

    def __init__(self, pipe: Any, name: str) -> None:
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._lines: list[str] = []
        self._thread = threading.Thread(target=self._pump, args=(pipe,), name=name, daemon=True)
        self._thread.start()

    def _pump(self, pipe: Any) -> None:
        try:
            for line in pipe:
                self._queue.put(line)
        finally:
            self._queue.put(None)

    def readline(self, deadline: float = READ_DEADLINE_SECS) -> str:
        try:
            line = self._queue.get(timeout=deadline)
        except queue.Empty as exc:
            raise TimeoutError(f"{self._thread.name} read exceeded {deadline}s") from exc
        if line is None:
            return ""
        self._lines.append(line)
        return line

    def tail(self, limit: int = 20) -> str:
        return "".join(self._lines[-limit:])


def terminate_process(proc: subprocess.Popen[Any], grace: float = 3.0) -> None:
    """Terminate (escalating to kill) a child process and always reap it."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Failed to reap child process pid={proc.pid} within {grace}s after kill"
            ) from exc


def _write_line_bounded(stream: Any, payload_line: str, deadline: float | None = None) -> None:
    effective_deadline = READ_DEADLINE_SECS if deadline is None else deadline
    done = threading.Event()
    err_box: list[BaseException] = []

    def _writer() -> None:
        try:
            stream.write(payload_line)
            stream.flush()
        except BaseException as exc:
            err_box.append(exc)
        finally:
            done.set()

    writer = threading.Thread(target=_writer, daemon=True)
    writer.start()
    if not done.wait(timeout=effective_deadline):
        raise TimeoutError(f"MCP stdin write/flush exceeded {effective_deadline}s")
    if err_box:
        raise err_box[0]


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
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "target" / "release" / exe_name)
    candidates.append(repo_root / "target" / "debug" / exe_name)

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Could not locate mcp-a2a-bridge binary. Build with `cargo build --release` "
        "or pass `--bin <path>`."
    )


def send_mcp_notification(
    proc: subprocess.Popen[str],
    payload: dict[str, Any],
    deadline: float | None = None,
) -> None:
    assert proc.stdin is not None
    _write_line_bounded(
        proc.stdin,
        json.dumps(payload, ensure_ascii=False) + "\n",
        deadline=deadline,
    )


def send_mcp_request(
    proc: subprocess.Popen[str],
    reader: _LineReader,
    stderr_reader: _LineReader,
    payload: dict[str, Any],
    deadline: float | None = None,
) -> dict[str, Any]:
    send_mcp_notification(proc, payload, deadline=deadline)
    line = reader.readline()
    if not line:
        raise RuntimeError(
            "MCP server closed stdout unexpectedly. "
            f"stderr={stderr_reader.tail()!r}"
        )
    return json.loads(line)


def verify_mcp_stdio(binary: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(binary), "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdout is not None and proc.stderr is not None
    reader = _LineReader(proc.stdout, "mcp-stdout")
    stderr_reader = _LineReader(proc.stderr, "mcp-stderr")
    try:
        # 1. initialize
        init_resp = send_mcp_request(
            proc,
            reader,
            stderr_reader,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "python-demo-client", "version": "0.1.0"},
                },
            },
        )
        assert init_resp["result"]["serverInfo"]["name"] == "mcp-a2a-bridge"

        # 2. notifications/initialized (no response expected)
        send_mcp_notification(
            proc,
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
        )

        # 3. ping
        ping_resp = send_mcp_request(
            proc, reader, stderr_reader, {"jsonrpc": "2.0", "id": 2, "method": "ping"}
        )
        assert ping_resp["result"] == {}

        # 4. tools/list
        list_resp = send_mcp_request(
            proc, reader, stderr_reader, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}
        )
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        assert tool_names == ["diff_words", "evaluate_edit", "batch_benchmark"], tool_names

        # 5. tools/call -> diff_words
        diff_resp = send_mcp_request(
            proc,
            reader,
            stderr_reader,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "diff_words",
                    "arguments": {
                        "base": "분산 브리지는 프로토콜변환 지연이 길었다. Latency was high.",
                        "edited": "분산 브리지는 프로토콜 변환 지연이 짧았다. Latency stayed low.",
                    },
                },
            },
        )
        diff_data = diff_resp["result"]["structuredContent"]
        assert diff_data["summary"]["roundtrip_ok"] is True
        assert diff_data["summary"]["boundary_violation_count"] == 0
        assert diff_data["summary"]["hunk_count"] >= 2

        # 6. tools/call -> evaluate_edit
        eval_resp = send_mcp_request(
            proc,
            reader,
            stderr_reader,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "evaluate_edit",
                    "arguments": {
                        "draft": "자료를 세 갈래로 나누었다. 8건이 모두 같았다.",
                        "candidate": "자료를 세 갈래로 분류하였다. 8건이 모두 동일하였다.",
                        "reference": "자료를 세 갈래로 분류하였다. 8건이 모두 동일하였다.",
                    },
                },
            },
        )
        eval_data = eval_resp["result"]["structuredContent"]
        assert eval_data["summary"]["spot_f1"] == 1.0
        assert eval_data["summary"]["exact_f1"] == 1.0

        # 7. tools/call -> batch_benchmark
        batch_resp = send_mcp_request(
            proc,
            reader,
            stderr_reader,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "batch_benchmark",
                    "arguments": {
                        "samples": [
                            {
                                "id": "py-1",
                                "draft": "The build was slow.",
                                "candidate": "The build was fast.",
                                "reference": "The build was fast.",
                            },
                            {
                                "id": "py-2",
                                "draft": "결과를 잰다.",
                                "candidate": "결과를 측정한다.",
                                "reference": "결과를 측정한다.",
                            },
                        ]
                    },
                },
            },
        )
        batch_data = batch_resp["result"]["structuredContent"]
        assert batch_data["aggregate"]["sample_count"] == 2
        assert batch_data["aggregate"]["micro_spot_f1"] == 1.0

        # Close stdin and verify graceful exit.
        proc.stdin.close()
        rc = proc.wait(timeout=5)
        assert rc == 0, f"Expected exit 0, got {rc}"
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "passed",
            "tools": tool_names,
            "diff_hunks": diff_data["summary"]["hunk_count"],
            "eval_spot_f1": eval_data["summary"]["spot_f1"],
            "batch_micro_f1": batch_data["aggregate"]["micro_spot_f1"],
            "elapsed_ms": elapsed_ms,
        }
    finally:
        # Always terminate + reap, even on assertion failures, so no child outlives the client.
        terminate_process(proc)


def http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        return json.loads(resp.read().decode("utf-8"))


def verify_a2a_http(binary: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(binary), "a2a", "--bind", "127.0.0.1:0", "--idle-timeout-secs", "30"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        assert proc.stderr is not None
        # Drain stderr on a thread so the readiness line and any later diagnostics are captured
        # without ever blocking the child on a full pipe.
        stderr_reader = _LineReader(proc.stderr, "a2a-stderr")
        ready = stderr_reader.readline().strip()
        if not ready.startswith("LISTENING "):
            raise RuntimeError(
                f"Unexpected A2A readiness line: {ready!r} (stderr={stderr_reader.tail()!r})"
            )
        base_url = ready.removeprefix("LISTENING ").strip()

        # 1. GET /health
        health = http_json(f"{base_url}/health")
        assert health["status"] == "ok"

        # 2. GET /.well-known/agent.json (Google A2A Agent Card)
        card = http_json(f"{base_url}/.well-known/agent.json")
        assert card["name"] == "mcp-a2a-bridge"
        skill_ids = [s["id"] for s in card["skills"]]
        assert skill_ids == ["diff_words", "evaluate_edit", "batch_benchmark"], skill_ids

        # 3. POST / tasks/send
        task_id = "py-a2a-task-001"
        send_resp = http_json(
            f"{base_url}/",
            {
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tasks/send",
                "params": {
                    "id": task_id,
                    "sessionId": "py-session-1",
                    "message": {
                        "role": "user",
                        "parts": [
                            {
                                "kind": "data",
                                "data": {
                                    "skill": "evaluate_edit",
                                    "arguments": {
                                        "draft": "표준프로토콜 적용은 비용이 컸다. Setup took hours.",
                                        "candidate": "표준 프로토콜 적용은 비용이 적었다. Setup took minutes.",
                                        "reference": "표준 프로토콜 적용은 비용이 적었다. Setup took minutes.",
                                    },
                                },
                            }
                        ],
                    },
                },
            },
        )
        task = send_resp["result"]
        assert task["id"] == task_id
        assert task["status"]["state"] == "completed"
        artifact_data = task["artifacts"][0]["parts"][0]["data"]
        assert artifact_data["summary"]["spot_f1"] == 1.0

        # 4. POST / tasks/get
        get_resp = http_json(
            f"{base_url}/",
            {
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tasks/get",
                "params": {"id": task_id},
            },
        )
        fetched = get_resp["result"]
        assert fetched["status"]["state"] == "completed"
        states = [ev["metadata"]["state"] for ev in fetched["history"]]
        assert states == ["submitted", "working", "completed"], states

        # 5. POST / message/send compatibility check
        msg_resp = http_json(
            f"{base_url}/",
            {
                "jsonrpc": "2.0",
                "id": 103,
                "method": "message/send",
                "params": {
                    "message": {
                        "role": "user",
                        "parts": [
                            {
                                "kind": "data",
                                "data": {
                                    "skill": "diff_words",
                                    "arguments": {
                                        "base": "갈래로나누었다.",
                                        "edited": "갈래로 나누었다.",
                                    },
                                },
                            }
                        ],
                    }
                },
            },
        )
        assert msg_resp["result"]["status"]["state"] == "completed"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "passed",
            "agent_name": card["name"],
            "skills": skill_ids,
            "task_states": states,
            "eval_spot_f1": artifact_data["summary"]["spot_f1"],
            "elapsed_ms": elapsed_ms,
        }
    finally:
        terminate_process(proc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Python E2E interop client for mcp-a2a-bridge")
    parser.add_argument("--bin", dest="binary", help="Path to compiled mcp-a2a-bridge binary")
    args = parser.parse_args()

    binary = resolve_binary(args.binary)
    mcp_res = verify_mcp_stdio(binary)
    a2a_res = verify_a2a_http(binary)

    summary = {
        "client": "python-stdlib",
        "python_version": sys.version.split()[0],
        "mcp_stdio": mcp_res,
        "a2a_http": a2a_res,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
