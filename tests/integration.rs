#![forbid(unsafe_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use mcp_a2a_bridge::a2a::{A2aConfig, A2aServer};
use mcp_a2a_bridge::clock::SystemClock;
use serde_json::{json, Value};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_mcp-a2a-bridge")
}

/// RAII wrapper ensuring spawned child processes are always terminated and reaped on drop.
struct ChildGuard {
    child: Child,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn http_exchange(addr: &str, req: &str) -> (String, Value) {
    let mut stream = TcpStream::connect(addr).expect("connect to a2a server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("set write timeout");
    stream.write_all(req.as_bytes()).expect("write request");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read response");
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .expect("HTTP response must contain CRLF header separator");
    let status_line = head.lines().next().unwrap_or("").to_string();
    let json_body: Value = serde_json::from_str(body).expect("JSON response body");
    (status_line, json_body)
}

#[test]
fn mcp_child_process_full_roundtrip_and_clean_eof_exit() {
    let mut child = Command::new(bin_path())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mcp-a2a-bridge mcp");

    let mut stdin = child.stdin.take().expect("stdin");
    let stdout = child.stdout.take().expect("stdout");
    let mut guard = ChildGuard::new(child);

    let messages = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "rust-it", "version": "0.1.0" }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "ping"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/list"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "diff_words",
                "arguments": {
                    "base": "성능을 개선하기위해 구조를 바꿨다. Latency was high.",
                    "edited": "성능을 개선하기 위해 구조를 변경했다. Latency dropped."
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "evaluate_edit",
                "arguments": {
                    "draft": "자료를 세 갈래로 나누었다. 8건이 모두 같았다.",
                    "candidate": "자료를 세 갈래로 분류하였다. 8건이 모두 동일하였다.",
                    "reference": "자료를 세 갈래로 분류하였다. 8건이 모두 동일하였다."
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "batch_benchmark",
                "arguments": {
                    "samples": [
                        {
                            "id": "b1",
                            "draft": "alpha beta",
                            "candidate": "alpha gamma",
                            "reference": "alpha gamma"
                        },
                        {
                            "id": "b2",
                            "draft": "결과를 잰다.",
                            "candidate": "결과를 측정한다.",
                            "reference": "결과를 측정한다."
                        }
                    ]
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "unknown_tool",
                "arguments": {}
            }
        }),
    ];

    for m in &messages {
        writeln!(stdin, "{m}").expect("write json line");
    }
    stdin.flush().expect("flush stdin");
    // Drop stdin so server hits EOF and exits cleanly.
    drop(stdin);

    let reader = BufReader::new(stdout);
    let replies: Vec<Value> = reader
        .lines()
        .map(|l| serde_json::from_str(&l.expect("read line")).expect("valid json"))
        .collect();

    let status = guard.child.wait().expect("wait for mcp child");
    assert!(status.success(), "mcp server should exit 0 on stdin EOF");

    // 7 requests + 1 notification -> 7 replies.
    assert_eq!(replies.len(), 7);
    assert_eq!(replies[0]["result"]["serverInfo"]["name"], "mcp-a2a-bridge");
    assert_eq!(replies[1]["result"], json!({}));
    assert_eq!(replies[2]["result"]["tools"].as_array().unwrap().len(), 3);
    assert_eq!(
        replies[3]["result"]["structuredContent"]["summary"]["roundtrip_ok"],
        true
    );
    assert_eq!(
        replies[3]["result"]["structuredContent"]["summary"]["boundary_violation_count"],
        0
    );
    assert_eq!(
        replies[4]["result"]["structuredContent"]["summary"]["spot_f1"],
        1.0
    );
    assert_eq!(
        replies[5]["result"]["structuredContent"]["aggregate"]["sample_count"],
        2
    );
    assert_eq!(
        replies[5]["result"]["structuredContent"]["aggregate"]["micro_spot_f1"],
        1.0
    );
    assert_eq!(replies[6]["error"]["code"], -32602);
}

#[test]
fn a2a_child_process_discovers_ephemeral_port_handles_rpc_and_auto_exits_on_idle() {
    let mut child = Command::new(bin_path())
        .args(["a2a", "--bind", "127.0.0.1:0", "--idle-timeout-secs", "1"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mcp-a2a-bridge a2a");

    let stderr = child.stderr.take().expect("stderr");
    let mut guard = ChildGuard::new(child);

    let mut stderr_reader = BufReader::new(stderr);
    let mut ready_line = String::new();
    stderr_reader
        .read_line(&mut ready_line)
        .expect("read readiness line");
    let url = ready_line
        .trim()
        .strip_prefix("LISTENING ")
        .expect("expected LISTENING <url>")
        .to_string();
    let addr = url.strip_prefix("http://").expect("http url");

    // 1. Agent Card
    let (status, card) = http_exchange(
        addr,
        "GET /.well-known/agent.json HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(card["name"], "mcp-a2a-bridge");
    assert_eq!(card["skills"].as_array().unwrap().len(), 3);

    // 2. tasks/send
    let rpc = json!({
        "jsonrpc": "2.0",
        "id": "req-1",
        "method": "tasks/send",
        "params": {
            "id": "it-task-100",
            "message": {
                "role": "user",
                "parts": [{
                    "kind": "data",
                    "data": {
                        "skill": "evaluate_edit",
                        "arguments": {
                            "draft": "표준프로토콜 적용이 느렸다.",
                            "candidate": "표준 프로토콜 적용이 빨랐다.",
                            "reference": "표준 프로토콜 적용이 빨랐다."
                        }
                    }
                }]
            }
        }
    })
    .to_string();
    let req = format!(
        "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        rpc.len(),
        rpc
    );
    let (status, send_res) = http_exchange(addr, &req);
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(send_res["result"]["status"]["state"], "completed");

    // 3. tasks/get
    let get_rpc = json!({
        "jsonrpc": "2.0",
        "id": "req-2",
        "method": "tasks/get",
        "params": { "id": "it-task-100" }
    })
    .to_string();
    let get_req = format!(
        "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        get_rpc.len(),
        get_rpc
    );
    let (status, get_res) = http_exchange(addr, &get_req);
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(get_res["result"]["id"], "it-task-100");
    assert_eq!(get_res["result"]["history"].as_array().unwrap().len(), 3);

    // 4. Verify idle-timeout self-termination (no orphan process).
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut exited = None;
    while Instant::now() < deadline {
        if let Some(st) = guard.child.try_wait().expect("try_wait") {
            exited = Some(st);
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    let exit_status = exited.expect("a2a server must auto-exit after idle timeout");
    assert!(exit_status.success());
}

#[test]
fn a2a_handles_concurrent_requests_and_bounded_ledger_eviction() {
    let cfg = A2aConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        max_tasks: 4,
        ..A2aConfig::default()
    };
    let handle = A2aServer::start(cfg, Arc::new(SystemClock)).expect("start server");
    let addr = handle.local_addr().to_string();

    let mut threads = Vec::new();
    for i in 0..8 {
        let addr_clone = addr.clone();
        threads.push(thread::spawn(move || {
            let body = json!({
                "jsonrpc": "2.0",
                "id": i,
                "method": "message/send",
                "params": {
                    "id": format!("conc-{i}"),
                    "message": {
                        "role": "user",
                        "parts": [{
                            "kind": "data",
                            "data": {
                                "skill": "diff_words",
                                "arguments": {
                                    "base": format!("문서 {i} 초안입니다."),
                                    "edited": format!("문서 {i} 수정본입니다.")
                                }
                            }
                        }]
                    }
                }
            })
            .to_string();
            let req = format!(
                "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let (status, resp) = http_exchange(&addr_clone, &req);
            assert_eq!(status, "HTTP/1.1 200 OK");
            assert_eq!(resp["result"]["status"]["state"], "completed");
        }));
    }

    for t in threads {
        t.join().expect("worker thread join");
    }

    let (status, health) = http_exchange(&addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(health["tasks_stored"], 4);
    assert_eq!(health["tasks_capacity"], 4);
    assert_eq!(health["tasks_evicted"], 4);

    handle.shutdown().expect("shutdown server");
}

#[test]
fn bench_cli_outputs_valid_json_report() {
    let output = Command::new(bin_path())
        .args(["bench", "--iterations", "5", "--json"])
        .output()
        .expect("run bench subcommand");
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).expect("valid bench json");
    assert_eq!(report["engine"], "rust-mcp-a2a-bridge");
    assert_eq!(report["tiers"].as_array().unwrap().len(), 3);
    assert_eq!(report["tiers"][0]["roundtrip_ok"], true);
}
