#!/usr/bin/env node
/**
 * Zero-dependency Node.js ESM E2E client verifying both MCP stdio (JSON-RPC 2.0)
 * and Google A2A HTTP (Agent Card + tasks/send + tasks/get + message/send)
 * against the compiled Rust `mcp-a2a-bridge` binary.
 */

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

function resolveBinary(explicit) {
  if (explicit) {
    if (!fs.existsSync(explicit)) {
      throw new Error(`Binary not found: ${explicit}`);
    }
    return explicit;
  }

  const exeName = process.platform === "win32" ? "mcp-a2a-bridge.exe" : "mcp-a2a-bridge";
  const here = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(here, "..", "..");
  const candidates = [];
  if (process.env.CARGO_TARGET_DIR) {
    candidates.push(path.join(process.env.CARGO_TARGET_DIR, "release", exeName));
    candidates.push(path.join(process.env.CARGO_TARGET_DIR, "debug", exeName));
  }
  candidates.push(path.join(repoRoot, "target", "release", exeName));
  candidates.push(path.join(repoRoot, "target", "debug", exeName));

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(
    "Could not locate mcp-a2a-bridge binary. Build with `cargo build --release` or pass `--bin <path>`."
  );
}

function parseBinArg(argv) {
  const idx = argv.indexOf("--bin");
  return idx >= 0 && idx + 1 < argv.length ? argv[idx + 1] : null;
}

async function verifyMcpStdio(binary) {
  const t0 = performance.now();
  const child = spawn(binary, ["mcp"], { stdio: ["pipe", "pipe", "pipe"] });
  const rl = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
  const lineIter = rl[Symbol.asyncIterator]();

  async function rpc(payload) {
    child.stdin.write(JSON.stringify(payload) + "\n");
    const next = await lineIter.next();
    if (next.done) {
      throw new Error("MCP server closed stdout unexpectedly");
    }
    return JSON.parse(next.value);
  }

  try {
    // 1. initialize
    const initResp = await rpc({
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-03-26",
        capabilities: {},
        clientInfo: { name: "node-demo-client", version: "0.1.0" },
      },
    });
    assert.equal(initResp.result.serverInfo.name, "mcp-a2a-bridge");

    // 2. notifications/initialized (no reply)
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");

    // 3. ping
    const pingResp = await rpc({ jsonrpc: "2.0", id: 2, method: "ping" });
    assert.deepEqual(pingResp.result, {});

    // 4. tools/list
    const listResp = await rpc({ jsonrpc: "2.0", id: 3, method: "tools/list" });
    const toolNames = listResp.result.tools.map((t) => t.name);
    assert.deepEqual(toolNames, ["diff_words", "evaluate_edit", "batch_benchmark"]);

    // 5. tools/call -> diff_words
    const diffResp = await rpc({
      jsonrpc: "2.0",
      id: 4,
      method: "tools/call",
      params: {
        name: "diff_words",
        arguments: {
          base: "표준프로토콜 통합으로 지연이 줄었다. Errors dropped.",
          edited: "표준 프로토콜 통합으로 지연이 크게 줄었다. Errors vanished.",
        },
      },
    });
    const diffData = diffResp.result.structuredContent;
    assert.equal(diffData.summary.roundtrip_ok, true);
    assert.equal(diffData.summary.boundary_violation_count, 0);

    // 6. tools/call -> evaluate_edit
    const evalResp = await rpc({
      jsonrpc: "2.0",
      id: 5,
      method: "tools/call",
      params: {
        name: "evaluate_edit",
        arguments: {
          draft: "자료를 세 갈래로 나누었다. 8건이 모두 같았다.",
          candidate: "자료를 세 갈래로 분류하였다. 8건이 모두 동일하였다.",
          reference: "자료를 세 갈래로 분류하였다. 8건이 모두 동일하였다.",
        },
      },
    });
    const evalData = evalResp.result.structuredContent;
    assert.equal(evalData.summary.spot_f1, 1.0);
    assert.equal(evalData.summary.exact_f1, 1.0);

    // 7. tools/call -> batch_benchmark
    const batchResp = await rpc({
      jsonrpc: "2.0",
      id: 6,
      method: "tools/call",
      params: {
        name: "batch_benchmark",
        arguments: {
          samples: [
            {
              id: "node-1",
              draft: "Cache miss rate was high.",
              candidate: "Cache miss rate was low.",
              reference: "Cache miss rate was low.",
            },
          ],
        },
      },
    });
    const batchData = batchResp.result.structuredContent;
    assert.equal(batchData.aggregate.sample_count, 1);
    assert.equal(batchData.aggregate.micro_spot_f1, 1.0);

    child.stdin.end();
    const exitCode = await new Promise((resolve) => child.once("close", resolve));
    assert.equal(exitCode, 0);

    return {
      status: "passed",
      tools: toolNames,
      diff_hunks: diffData.summary.hunk_count,
      eval_spot_f1: evalData.summary.spot_f1,
      batch_micro_f1: batchData.aggregate.micro_spot_f1,
      elapsed_ms: Number((performance.now() - t0).toFixed(2)),
    };
  } finally {
    rl.close();
    if (child.exitCode === null) {
      child.kill();
    }
  }
}

async function verifyA2aHttp(binary) {
  const t0 = performance.now();
  const child = spawn(binary, ["a2a", "--bind", "127.0.0.1:0", "--idle-timeout-secs", "30"], {
    stdio: ["ignore", "ignore", "pipe"],
  });
  const errRl = readline.createInterface({ input: child.stderr, crlfDelay: Infinity });

  try {
    const readyLine = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("Timed out waiting for A2A server")), 5000);
      errRl.once("line", (line) => {
        clearTimeout(timer);
        resolve(line.trim());
      });
    });
    assert.ok(readyLine.startsWith("LISTENING "), `Unexpected readiness line: ${readyLine}`);
    const baseUrl = readyLine.slice("LISTENING ".length).trim();

    // 1. GET /health
    const healthRes = await fetch(`${baseUrl}/health`);
    assert.equal(healthRes.status, 200);
    const health = await healthRes.json();
    assert.equal(health.status, "ok");

    // 2. GET /.well-known/agent.json
    const cardRes = await fetch(`${baseUrl}/.well-known/agent.json`);
    assert.equal(cardRes.status, 200);
    const card = await cardRes.json();
    const skillIds = card.skills.map((s) => s.id);
    assert.deepEqual(skillIds, ["diff_words", "evaluate_edit", "batch_benchmark"]);

    // 3. POST / tasks/send
    const taskId = "node-a2a-task-001";
    const sendRes = await fetch(`${baseUrl}/`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 201,
        method: "tasks/send",
        params: {
          id: taskId,
          contextId: "node-ctx-1",
          message: {
            role: "user",
            parts: [
              {
                kind: "data",
                data: {
                  skill: "evaluate_edit",
                  arguments: {
                    draft: "에이전트 브리지 응답이 느렸다. Throughput was low.",
                    candidate: "에이전트 브리지 응답이 빨랐다. Throughput was high.",
                    reference: "에이전트 브리지 응답이 빨랐다. Throughput was high.",
                  },
                },
              },
            ],
          },
        },
      }),
    });
    assert.equal(sendRes.status, 200);
    const sendBody = await sendRes.json();
    assert.equal(sendBody.result.id, taskId);
    assert.equal(sendBody.result.status.state, "completed");
    const evalSummary = sendBody.result.artifacts[0].parts[0].data.summary;
    assert.equal(evalSummary.spot_f1, 1.0);

    // 4. POST / tasks/get
    const getRes = await fetch(`${baseUrl}/`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 202,
        method: "tasks/get",
        params: { id: taskId },
      }),
    });
    assert.equal(getRes.status, 200);
    const getBody = await getRes.json();
    const states = getBody.result.history.map((e) => e.state);
    assert.deepEqual(states, ["submitted", "working", "completed"]);

    // 5. POST / message/send
    const msgRes = await fetch(`${baseUrl}/`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 203,
        method: "message/send",
        params: {
          message: {
            role: "user",
            parts: [
              {
                kind: "data",
                data: {
                  skill: "diff_words",
                  arguments: {
                    base: "띄어쓰기오류를 잡는다.",
                    edited: "띄어쓰기 오류를 잡는다.",
                  },
                },
              },
            ],
          },
        },
      }),
    });
    assert.equal(msgRes.status, 200);
    const msgBody = await msgRes.json();
    assert.equal(msgBody.result.status.state, "completed");

    return {
      status: "passed",
      agent_name: card.name,
      skills: skillIds,
      task_states: states,
      eval_spot_f1: evalSummary.spot_f1,
      elapsed_ms: Number((performance.now() - t0).toFixed(2)),
    };
  } finally {
    errRl.close();
    if (child.exitCode === null) {
      child.kill();
    }
  }
}

async function main() {
  const binary = resolveBinary(parseBinArg(process.argv.slice(2)));
  const mcpStdio = await verifyMcpStdio(binary);
  const a2aHttp = await verifyA2aHttp(binary);

  console.log(
    JSON.stringify(
      {
        client: "node-esm-stdlib",
        node_version: process.version,
        mcp_stdio: mcpStdio,
        a2a_http: a2aHttp,
      },
      null,
      2
    )
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
