#![forbid(unsafe_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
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

/// Terminates and reaps a child process within a bounded 3-second polling window.
fn reap_killed_child(child: &mut Child) {
    let _ = child.kill();
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => return,
            Ok(None) => thread::sleep(Duration::from_millis(10)),
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        reap_killed_child(&mut self.child);
    }
}

/// Reads a single line from `rx` bounded by an explicit wall-clock deadline.
fn recv_line_bounded(
    rx: &mpsc::Receiver<Option<String>>,
    deadline: Instant,
    label: &str,
) -> Option<String> {
    let rem = deadline.saturating_duration_since(Instant::now());
    assert!(!rem.is_zero(), "{label}: deadline expired before read");
    rx.recv_timeout(rem)
        .unwrap_or_else(|e| panic!("{label}: timed out waiting for pipe line ({e})"))
}

/// Spawns a daemon reader thread streaming JSON/text lines so tests never block unboundedly on a pipe.
fn spawn_line_reader<R: Read + Send + 'static>(reader: R) -> mpsc::Receiver<Option<String>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut br = BufReader::new(reader);
        loop {
            let mut line = String::new();
            match br.read_line(&mut line) {
                Ok(0) | Err(_) => {
                    let _ = tx.send(None);
                    break;
                }
                Ok(_) => {
                    if tx.send(Some(line)).is_err() {
                        break;
                    }
                }
            }
        }
    });
    rx
}

/// Waits for child process exit under a hard deadline, killing and reaping on timeout.
fn wait_child_bounded(guard: &mut ChildGuard, timeout: Duration, label: &str) -> ExitStatus {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = guard.child.try_wait().expect("try_wait child") {
            return status;
        }
        if Instant::now() >= deadline {
            reap_killed_child(&mut guard.child);
            panic!("{label}: child did not exit within {timeout:?}");
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// Joins a stderr drain thread bounded by a deadline after stdout/child exit.
fn join_drain_bounded(
    handle: thread::JoinHandle<Vec<u8>>,
    timeout: Duration,
    label: &str,
) -> Vec<u8> {
    let deadline = Instant::now() + timeout;
    while !handle.is_finished() {
        assert!(
            Instant::now() < deadline,
            "{label}: stderr drain did not finish within {timeout:?}"
        );
        thread::sleep(Duration::from_millis(5));
    }
    handle.join().expect("stderr drain thread")
}

/// Reads a response in bounded chunks until it is complete, EOF, or the deadline.
///
/// A peer that answers early and then tears the connection down can surface a
/// `ConnectionReset`/`ConnectionAborted` after the response bytes were already delivered. Bytes
/// read before the error are kept, so the caller can still inspect a complete response; the error
/// is only fatal if nothing arrived. Reading also stops as soon as the declared body is complete,
/// so a still-lingering server never extends the wait.
fn read_response(stream: &mut TcpStream, deadline: Instant) -> std::io::Result<String> {
    let mut raw = Vec::new();
    let mut chunk = [0u8; 2048];
    loop {
        if response_complete(&raw) {
            break;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        stream.set_read_timeout(Some(remaining))?;
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                break;
            }
            // The peer reset/aborted after writing the response: keep whatever already arrived.
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
                ) && !raw.is_empty() =>
            {
                break
            }
            Err(err) => return Err(err),
        }
    }
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

/// True once `raw` holds a complete HTTP response (header terminator plus the declared body).
fn response_complete(raw: &[u8]) -> bool {
    let Some(header_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return false;
    };
    let head = String::from_utf8_lossy(&raw[..header_end]);
    let mut content_length = 0usize;
    for line in head.split("\r\n").skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    raw.len() >= header_end + 4 + content_length
}

/// Sends `req` under one overall deadline covering timeouts and reads, returning status + body.
fn http_raw(addr: &str, req: &str) -> (String, String) {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut stream = TcpStream::connect(addr).expect("connect to a2a server");
    let timeout = deadline.saturating_duration_since(Instant::now());
    stream
        .set_read_timeout(Some(timeout))
        .expect("set read timeout");
    stream
        .set_write_timeout(Some(timeout))
        .expect("set write timeout");
    stream.write_all(req.as_bytes()).expect("write request");
    let raw = read_response(&mut stream, deadline).expect("read bounded response");
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .expect("HTTP response must contain CRLF header separator");
    let status_line = head.lines().next().unwrap_or("").to_string();
    (status_line, body.to_string())
}

fn http_exchange(addr: &str, req: &str) -> (String, Value) {
    let (status_line, body) = http_raw(addr, req);
    let json_body: Value = serde_json::from_str(&body).expect("JSON response body");
    (status_line, json_body)
}

/// Builds a JSON-RPC POST with `Host: localhost` and `Content-Type: application/json`.
fn rpc_request(body: &str) -> String {
    format!(
        "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
}

/// Same as [`rpc_request`] but attaches an `Authorization: Bearer <token>` header.
fn rpc_request_with_token(body: &str, token: &str) -> String {
    format!(
        "POST / HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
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
    let stderr = child.stderr.take().expect("stderr");
    let mut guard = ChildGuard::new(child);
    // Drain stderr on a background thread so a chatty child can never deadlock on a full pipe.
    let stderr_drain = thread::spawn(move || {
        let mut sink = Vec::new();
        let _ = BufReader::new(stderr).read_to_end(&mut sink);
        sink
    });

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

    let stdout_rx = spawn_line_reader(stdout);
    let io_deadline = Instant::now() + Duration::from_secs(10);
    let mut replies: Vec<Value> = Vec::new();
    while let Some(line) = recv_line_bounded(&stdout_rx, io_deadline, "mcp stdout replies") {
        replies.push(serde_json::from_str(&line).expect("valid json"));
    }

    let status = wait_child_bounded(&mut guard, Duration::from_secs(10), "mcp child eof exit");
    let stderr_output =
        join_drain_bounded(stderr_drain, Duration::from_secs(5), "mcp stderr drain");
    assert!(
        status.success(),
        "mcp server should exit 0 on stdin EOF; stderr={}",
        String::from_utf8_lossy(&stderr_output)
    );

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

    let stderr_rx = spawn_line_reader(stderr);
    let ready_line = recv_line_bounded(
        &stderr_rx,
        Instant::now() + Duration::from_secs(10),
        "a2a readiness",
    )
    .expect("readiness line before EOF");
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
            let req = rpc_request(&body);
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
    let mut child = Command::new(bin_path())
        .args(["bench", "--iterations", "5", "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bench subcommand");
    let stdout = child.stdout.take().expect("stdout");
    let stderr = child.stderr.take().expect("stderr");
    let mut guard = ChildGuard::new(child);

    let stdout_drain = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = BufReader::new(stdout).read_to_end(&mut buf);
        buf
    });
    let stderr_drain = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = BufReader::new(stderr).read_to_end(&mut buf);
        buf
    });

    let status = wait_child_bounded(&mut guard, Duration::from_secs(15), "bench cli");
    let stdout_bytes = join_drain_bounded(stdout_drain, Duration::from_secs(2), "bench stdout");
    let stderr_bytes = join_drain_bounded(stderr_drain, Duration::from_secs(2), "bench stderr");
    assert!(
        status.success(),
        "bench CLI failed ({status:?}): stderr={}",
        String::from_utf8_lossy(&stderr_bytes)
    );
    let report: Value = serde_json::from_slice(&stdout_bytes).expect("valid bench json");
    assert_eq!(report["engine"], "rust-mcp-a2a-bridge");
    assert_eq!(report["tiers"].as_array().unwrap().len(), 3);
    assert_eq!(report["tiers"][0]["roundtrip_ok"], true);
}

#[test]
fn mcp_requires_initialized_before_tools_call() {
    let mut child = Command::new(bin_path())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mcp server");
    let mut stdin = child.stdin.take().expect("stdin");
    let stdout = child.stdout.take().expect("stdout");
    let stderr = child.stderr.take().expect("stderr");
    let mut guard = ChildGuard::new(child);
    let stdout_rx = spawn_line_reader(stdout);
    // Drain stderr concurrently so the child can never block writing diagnostics.
    let stderr_drain = thread::spawn(move || {
        let mut sink = Vec::new();
        let _ = BufReader::new(stderr).read_to_end(&mut sink);
        sink
    });

    fn roundtrip(
        stdin: &mut impl Write,
        stdout_rx: &mpsc::Receiver<Option<String>>,
        payload: &Value,
    ) -> Value {
        writeln!(stdin, "{payload}").expect("write request");
        stdin.flush().expect("flush");
        let line = recv_line_bounded(
            stdout_rx,
            Instant::now() + Duration::from_secs(10),
            "mcp roundtrip reply",
        )
        .expect("reply line before EOF");
        serde_json::from_str(&line).expect("valid json reply")
    }

    // 1. initialize succeeds.
    let init = roundtrip(
        &mut stdin,
        &stdout_rx,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "it", "version": "0"} }
        }),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "mcp-a2a-bridge");

    // 2. tools/call before `notifications/initialized` -> -32002.
    let early = roundtrip(
        &mut stdin,
        &stdout_rx,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": { "name": "diff_words", "arguments": { "base": "a", "edited": "b" } }
        }),
    );
    assert_eq!(early["error"]["code"], -32002);

    // 3. tools/list before `notifications/initialized` -> -32002.
    let early_list = roundtrip(
        &mut stdin,
        &stdout_rx,
        &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
    );
    assert_eq!(early_list["error"]["code"], -32002);

    // 4. Send the notification (no reply expected), then tools/call succeeds.
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .expect("write notification");
    stdin.flush().expect("flush");
    let after = roundtrip(
        &mut stdin,
        &stdout_rx,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "diff_words", "arguments": { "base": "a b", "edited": "a c" } }
        }),
    );
    assert_eq!(after["result"]["isError"], false, "{after}");

    drop(stdin);
    let status = wait_child_bounded(
        &mut guard,
        Duration::from_secs(10),
        "mcp initialized test exit",
    );
    let stderr_output =
        join_drain_bounded(stderr_drain, Duration::from_secs(5), "mcp stderr drain 2");
    assert!(
        status.success(),
        "mcp server should exit 0 on stdin EOF; stderr={}",
        String::from_utf8_lossy(&stderr_output)
    );
}

#[test]
fn http_enforces_absolute_request_deadline() {
    // Per-read timeout is generous, but the absolute request budget is tiny: a slow-drip client
    // that sends headers in pieces must still be cut off by the absolute deadline.
    let cfg = A2aConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        read_timeout: Duration::from_secs(30),
        request_timeout: Duration::from_millis(300),
        ..A2aConfig::default()
    };
    let handle = A2aServer::start(cfg, Arc::new(SystemClock)).expect("start server");
    let addr = handle.local_addr().to_string();

    let stream = TcpStream::connect(&addr).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    let mut writer = stream.try_clone().expect("clone tcp stream");
    let mut reader = stream;

    let started = Instant::now();
    // Drip on a background thread while the reader listens from t=0 so scheduler delays on
    // loaded systems cannot overshoot CLOSE_LINGER_GRACE before read_response starts.
    let drip_handle = thread::spawn(move || {
        for byte in b"POST / HTTP/1.1\r\nHost: local" {
            if writer.write_all(&[*byte]).is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
    });

    let raw = read_response(&mut reader, Instant::now() + Duration::from_secs(5))
        .expect("read 408 response");
    let elapsed = started.elapsed();
    let _ = drip_handle.join();
    assert!(
        raw.starts_with("HTTP/1.1 408 Request Timeout"),
        "expected 408, got: {raw:?}"
    );
    assert!(
        elapsed < Duration::from_secs(4),
        "absolute deadline not enforced: {elapsed:?}"
    );

    handle.shutdown().expect("shutdown server");
}

#[test]
fn http_rejects_foreign_origin_and_non_json() {
    let cfg = A2aConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        ..A2aConfig::default()
    };
    let handle = A2aServer::start(cfg, Arc::new(SystemClock)).expect("start server");
    let addr = handle.local_addr().to_string();
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "x"}})
        .to_string();

    // Foreign browser Origin -> 403.
    let foreign = format!(
        "POST / HTTP/1.1\r\nHost: localhost\r\nOrigin: https://attacker.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    assert!(http_raw(&addr, &foreign).0.starts_with("HTTP/1.1 403"));

    // A same-origin request is accepted.
    let same = format!(
        "POST / HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    assert!(http_raw(&addr, &same).0.starts_with("HTTP/1.1 200"));

    // text/plain POST to a JSON-RPC endpoint -> 415.
    let non_json = format!(
        "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    assert!(http_raw(&addr, &non_json).0.starts_with("HTTP/1.1 415"));

    // Foreign Host header -> 403.
    let foreign_host = format!(
        "POST / HTTP/1.1\r\nHost: evil.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    assert!(http_raw(&addr, &foreign_host).0.starts_with("HTTP/1.1 403"));

    handle.shutdown().expect("shutdown server");
}

#[test]
fn http_notification_returns_no_id() {
    let cfg = A2aConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        ..A2aConfig::default()
    };
    let handle = A2aServer::start(cfg, Arc::new(SystemClock)).expect("start server");
    let addr = handle.local_addr().to_string();

    let notification = json!({
        "jsonrpc": "2.0",
        "method": "tasks/get",
        "params": {"id": "anything"}
    })
    .to_string();
    let (status, body) = http_raw(&addr, &rpc_request(&notification));
    assert_eq!(status, "HTTP/1.1 204 No Content");
    assert!(
        body.is_empty(),
        "notification response must have no body: {body:?}"
    );

    // An explicit `"id": null` is a request (not a notification) and receives a JSON-RPC reply,
    // proving the two cases are distinguished.
    let null_id = json!({
        "jsonrpc": "2.0",
        "id": null,
        "method": "tasks/get",
        "params": {"id": "anything"}
    })
    .to_string();
    let (status, body) = http_raw(&addr, &rpc_request(&null_id));
    assert_eq!(status, "HTTP/1.1 200 OK");
    let val: Value = serde_json::from_str(&body).expect("json body");
    assert!(val.get("id").is_some());

    handle.shutdown().expect("shutdown server");
}

#[test]
fn task_access_requires_valid_token_or_owner() {
    let cfg = A2aConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        auth_token: Some("server-token".to_string()),
        ..A2aConfig::default()
    };
    let handle = A2aServer::start(cfg, Arc::new(SystemClock)).expect("start server");
    let addr = handle.local_addr().to_string();

    let send = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tasks/send",
        "params": {
            "id": "secured-task",
            "message": {
                "role": "user",
                "parts": [{
                    "kind": "data",
                    "data": { "skill": "diff_words", "arguments": { "base": "a b", "edited": "a c" } }
                }]
            }
        }
    })
    .to_string();

    // No bearer token -> 401 before reaching the dispatcher.
    assert!(http_raw(&addr, &rpc_request(&send))
        .0
        .starts_with("HTTP/1.1 401"));

    // Verified bearer token -> task created.
    let (status, created) = http_exchange(&addr, &rpc_request_with_token(&send, "server-token"));
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(created["result"]["status"]["state"], "completed");

    // The task is bound to the verified bearer token. The HTTP layer authenticates the server
    // token; the ledger still rejects a caller supplying a different capability token.
    let wrong = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tasks/get",
        "params": { "id": "secured-task", "authToken": "other-token" }
    })
    .to_string();
    let (status, resp) = http_exchange(&addr, &rpc_request_with_token(&wrong, "server-token"));
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(resp["error"]["code"], -32007);

    let get = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tasks/get",
        "params": { "id": "secured-task" }
    })
    .to_string();
    let (_, ok) = http_exchange(&addr, &rpc_request_with_token(&get, "server-token"));
    assert_eq!(ok["result"]["id"], "secured-task");

    handle.shutdown().expect("shutdown server");
}

#[test]
fn generated_task_id_never_overwrites_existing() {
    let handle = A2aServer::start(
        A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            ..A2aConfig::default()
        },
        Arc::new(SystemClock),
    )
    .expect("start server");
    let addr = handle.local_addr().to_string();

    let payload = |id: Option<&str>, rpc_id: i64| {
        json!({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "method": "tasks/send",
            "params": {
                "id": id,
                "message": {
                    "role": "user",
                    "parts": [{
                        "kind": "data",
                        "data": { "skill": "diff_words", "arguments": { "base": "x y", "edited": "x z" } }
                    }]
                }
            }
        })
        .to_string()
    };

    // Claim the first auto-generated ID explicitly, then request two generated ones.
    let first = payload(Some("task-000001"), 1);
    let (_, resp) = http_exchange(&addr, &rpc_request(&first));
    assert_eq!(resp["result"]["id"], "task-000001");

    let second = payload(None, 2);
    let (_, r2) = http_exchange(&addr, &rpc_request(&second));
    let generated = r2["result"]["id"]
        .as_str()
        .expect("generated id")
        .to_string();
    assert_ne!(generated, "task-000001");

    let third = payload(None, 3);
    let (_, r3) = http_exchange(&addr, &rpc_request(&third));
    let generated2 = r3["result"]["id"].as_str().expect("generated id");
    assert_ne!(generated2, generated);

    // The original task still exists untouched.
    let get = json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tasks/get",
        "params": { "id": "task-000001" }
    })
    .to_string();
    let (_, fetched) = http_exchange(&addr, &rpc_request(&get));
    assert_eq!(fetched["result"]["id"], "task-000001");
    assert_eq!(fetched["result"]["status"]["state"], "completed");

    handle.shutdown().expect("shutdown server");
}

#[test]
fn canceled_task_aborts_work() {
    use std::sync::{Condvar, Mutex};

    let gate = Arc::new((Mutex::new((0usize, false)), Condvar::new()));
    let hook = {
        let gate = Arc::clone(&gate);
        Arc::new(move |processed: usize| {
            let (lock, cv) = &*gate;
            let mut g = lock.lock().unwrap();
            g.0 = processed;
            cv.notify_all();
            while !g.1 {
                g = cv.wait(g).unwrap();
            }
        })
    };

    let handle = A2aServer::start_with_batch_hook(
        A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            ..A2aConfig::default()
        },
        Arc::new(SystemClock),
        Some(hook),
    )
    .expect("start server");
    let addr = handle.local_addr().to_string();

    // Deterministic barrier stops worker right after sample #1 of 16 so `tasks/cancel` aborts
    // mid-batch on both debug and --release builds without timing sensitivity (`TEST-02`).
    let send = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tasks/send",
        "params": {
            "id": "cancel-me",
            "message": {
                "role": "user",
                "parts": [{
                    "kind": "data",
                    "data": {
                        "skill": "batch_benchmark",
                        "arguments": {
                            "samples": (0..16).map(|i| json!({
                                "id": format!("s{i}"),
                                "draft": "원고 단어0 하나 둘 단어1 셋 넷 다섯.",
                                "candidate": "수정 단어0 하나 둘 변경1 셋 넷 다섯 여섯.",
                                "reference": "정답 단어0 하나 둘 기준1 셋 넷 다섯 일곱."
                            })).collect::<Vec<_>>()
                        }
                    }
                }]
            }
        }
    })
    .to_string();

    let addr_send = addr.clone();
    let sender = thread::spawn(move || http_exchange(&addr_send, &rpc_request(&send)));

    // Wait deterministically for sample #1 to complete while task is still in `Working`.
    {
        let (lock, cv) = &*gate;
        let (g, wait_res) = cv
            .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(5), |(seen, _)| {
                *seen == 0
            })
            .unwrap();
        assert!(!wait_res.timed_out(), "worker never finished sample #1");
        assert_eq!(g.0, 1);
    }

    let get = json!({
        "jsonrpc": "2.0",
        "id": 20,
        "method": "tasks/get",
        "params": { "id": "cancel-me", "historyLength": 10 }
    })
    .to_string();
    let (get_status, get_working_resp) = http_exchange(&addr, &rpc_request(&get));
    assert_eq!(get_status, "HTTP/1.1 200 OK");
    assert_eq!(
        get_working_resp["result"]["status"]["state"], "working",
        "task should be actively Working before cancel: {get_working_resp}"
    );

    let cancel = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tasks/cancel",
        "params": { "id": "cancel-me" }
    })
    .to_string();
    let (cancel_status, cancel_resp) = http_exchange(&addr, &rpc_request(&cancel));
    assert_eq!(cancel_status, "HTTP/1.1 200 OK");
    assert_eq!(
        cancel_resp["result"]["status"]["state"], "canceled",
        "expected tasks/cancel to transition working task to canceled (resp: {cancel_resp})"
    );

    // Unblock worker so loop hits `limits.check()?` before sample #2.
    {
        let (lock, cv) = &*gate;
        lock.lock().unwrap().1 = true;
        cv.notify_all();
    }

    let (send_status, send_resp) = sender.join().expect("sender thread");
    assert_eq!(send_status, "HTTP/1.1 200 OK");
    assert_eq!(
        send_resp["result"]["status"]["state"], "canceled",
        "canceled tasks/send response must reflect canceled state, never completed: {send_resp}"
    );
    match send_resp["result"].get("artifacts") {
        None => {}
        Some(Value::Array(a)) => {
            assert!(a.is_empty(), "expected empty artifacts: {send_resp}");
        }
        Some(other) => panic!("expected absent or empty array artifacts, got {other}"),
    }
    assert_eq!(
        gate.0.lock().unwrap().0,
        1,
        "batch execution must stop after sample #1 instead of running all 16 samples"
    );

    let (_, fetched) = http_exchange(
        &addr,
        &rpc_request(
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tasks/get",
                "params": { "id": "cancel-me", "historyLength": 10 }
            })
            .to_string(),
        ),
    );
    assert_eq!(
        fetched["result"]["status"]["state"], "canceled",
        "ledger final state must be canceled (fetched: {fetched})"
    );
    let hist_states: Vec<&str> = fetched["result"]["history"]
        .as_array()
        .expect("history array")
        .iter()
        .map(|h| h["metadata"]["state"].as_str().expect("history state str"))
        .collect();
    assert_eq!(hist_states, vec!["submitted", "working", "canceled"]);
    match fetched["result"].get("artifacts") {
        None => {}
        Some(Value::Array(a)) => {
            assert!(a.is_empty(), "expected empty artifacts: {fetched}");
        }
        Some(other) => panic!("expected absent or empty array artifacts, got {other}"),
    }

    handle.shutdown().expect("shutdown server");
}
