//! Zero-external-dependency HTTP/1.1 server for Google A2A built on `std::net::TcpListener`.
//!
//! Safety & operational invariants:
//! - Strict `read_timeout` and `write_timeout` on every accepted TCP socket.
//! - Bounded header size (`MAX_HEADER_BYTES`), bounded request body (`max_body_bytes`),
//!   and bounded concurrent connections (`max_concurrent_connections`) with RAII permit release.
//! - Clean cooperative shutdown via `AtomicBool` with non-blocking accept polling and worker drain.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::a2a::ledger::{TaskLedger, DEFAULT_MAX_TASKS};
use crate::a2a::protocol::{agent_card, handle_jsonrpc_request};
use crate::clock::Clock;
use crate::error::BridgeError;

pub const DEFAULT_HEADER_LIMIT_BYTES: usize = 16 * 1024;
pub const DEFAULT_BODY_LIMIT_BYTES: usize = 2 * 1024 * 1024;
pub const DEFAULT_IO_TIMEOUT_MS: u64 = 5_000;
pub const DEFAULT_MAX_CONCURRENT_CONNECTIONS: usize = 32;

/// Configuration for the stdlib Google A2A HTTP server.
#[derive(Debug, Clone)]
pub struct A2aConfig {
    pub bind_addr: String,
    pub public_url: Option<String>,
    pub max_tasks: usize,
    pub read_timeout: Duration,
    pub write_timeout: Duration,
    pub max_header_bytes: usize,
    pub max_body_bytes: usize,
    pub max_concurrent_connections: usize,
    pub idle_timeout: Option<Duration>,
}

impl Default for A2aConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8787".to_string(),
            public_url: None,
            max_tasks: DEFAULT_MAX_TASKS,
            read_timeout: Duration::from_millis(DEFAULT_IO_TIMEOUT_MS),
            write_timeout: Duration::from_millis(DEFAULT_IO_TIMEOUT_MS),
            max_header_bytes: DEFAULT_HEADER_LIMIT_BYTES,
            max_body_bytes: DEFAULT_BODY_LIMIT_BYTES,
            max_concurrent_connections: DEFAULT_MAX_CONCURRENT_CONNECTIONS,
            idle_timeout: None,
        }
    }
}

struct SharedState {
    ledger: TaskLedger,
    public_url: String,
    read_timeout: Duration,
    write_timeout: Duration,
    max_header_bytes: usize,
    max_body_bytes: usize,
    max_concurrent: usize,
    active_connections: AtomicUsize,
    last_activity_ms: AtomicU64,
    started_at: Instant,
}

impl SharedState {
    fn touch_activity(&self) {
        let elapsed = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_activity_ms.store(elapsed, Ordering::Relaxed);
    }

    fn idle_elapsed(&self) -> Duration {
        let now = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let last = self.last_activity_ms.load(Ordering::Relaxed);
        Duration::from_millis(now.saturating_sub(last))
    }
}

/// RAII guard guaranteeing `active_connections` is always decremented on exit.
struct ConnectionPermit {
    state: Arc<SharedState>,
}

impl ConnectionPermit {
    fn try_acquire(state: Arc<SharedState>) -> Option<Self> {
        let mut current = state.active_connections.load(Ordering::Acquire);
        loop {
            if current >= state.max_concurrent {
                return None;
            }
            match state.active_connections.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self { state }),
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        self.state.active_connections.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Entrypoint for spawning a Google A2A HTTP/1.1 server.
pub struct A2aServer;

/// Handle owning a running A2A HTTP server background accept loop.
/// Dropping the handle triggers cooperative shutdown and joins background threads.
pub struct A2aServerHandle {
    local_addr: SocketAddr,
    public_url: String,
    shutdown: Arc<AtomicBool>,
    state: Arc<SharedState>,
    accept_thread: Option<JoinHandle<()>>,
    idle_thread: Option<JoinHandle<()>>,
}

impl A2aServerHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn base_url(&self) -> &str {
        &self.public_url
    }

    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    pub fn is_running(&self) -> bool {
        !self.shutdown.load(Ordering::Acquire)
    }

    /// Blocks until the server terminates (via shutdown flag or idle timeout).
    pub fn wait(mut self) -> Result<(), BridgeError> {
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.idle_thread.take() {
            let _ = handle.join();
        }
        self.drain_active_connections(Duration::from_secs(2));
        Ok(())
    }

    /// Signals graceful shutdown, wakes the blocking listener, and drains active handlers.
    pub fn shutdown(mut self) -> Result<(), BridgeError> {
        self.signal_and_join();
        self.drain_active_connections(Duration::from_secs(2));
        Ok(())
    }

    fn signal_and_join(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        wake_accept(self.local_addr);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.idle_thread.take() {
            let _ = handle.join();
        }
    }

    fn drain_active_connections(&self, max_wait: Duration) {
        let deadline = Instant::now() + max_wait;
        while self.state.active_connections.load(Ordering::Acquire) > 0 && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for A2aServerHandle {
    fn drop(&mut self) {
        self.signal_and_join();
    }
}

impl A2aServer {
    /// Binds the TCP socket immediately and starts serving requests on a background thread.
    pub fn start(config: A2aConfig, clock: Arc<dyn Clock>) -> Result<A2aServerHandle, BridgeError> {
        let listener = TcpListener::bind(&config.bind_addr)?;
        let local_addr = listener.local_addr()?;

        let public_url = config
            .public_url
            .unwrap_or_else(|| format!("http://{local_addr}"));
        let shutdown = Arc::new(AtomicBool::new(false));
        let state = Arc::new(SharedState {
            ledger: TaskLedger::new(config.max_tasks, clock),
            public_url: public_url.clone(),
            read_timeout: config.read_timeout,
            write_timeout: config.write_timeout,
            max_header_bytes: config.max_header_bytes.max(1024),
            max_body_bytes: config.max_body_bytes.max(1024),
            max_concurrent: config.max_concurrent_connections.max(1),
            active_connections: AtomicUsize::new(0),
            last_activity_ms: AtomicU64::new(0),
            started_at: Instant::now(),
        });

        let accept_shutdown = Arc::clone(&shutdown);
        let accept_state = Arc::clone(&state);

        let accept_thread = thread::Builder::new()
            .name("a2a-accept".to_string())
            .spawn(move || {
                accept_loop(listener, accept_state, accept_shutdown);
            })?;

        let idle_thread = if let Some(limit) = config.idle_timeout {
            let watch_shutdown = Arc::clone(&shutdown);
            let watch_state = Arc::clone(&state);
            Some(
                thread::Builder::new()
                    .name("a2a-idle-watch".to_string())
                    .spawn(move || {
                        idle_watch_loop(local_addr, watch_state, watch_shutdown, limit);
                    })?,
            )
        } else {
            None
        };

        Ok(A2aServerHandle {
            local_addr,
            public_url,
            shutdown,
            state,
            accept_thread: Some(accept_thread),
            idle_thread,
        })
    }
}

fn wake_accept(local_addr: SocketAddr) {
    let target = if local_addr.ip().is_unspecified() {
        let ip = match local_addr.ip() {
            IpAddr::V4(_) => IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::LOCALHOST),
        };
        SocketAddr::new(ip, local_addr.port())
    } else {
        local_addr
    };
    let _ = TcpStream::connect_timeout(&target, Duration::from_millis(200));
}

fn idle_watch_loop(
    local_addr: SocketAddr,
    state: Arc<SharedState>,
    shutdown: Arc<AtomicBool>,
    limit: Duration,
) {
    while !shutdown.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(50));
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        if state.active_connections.load(Ordering::Acquire) == 0 && state.idle_elapsed() >= limit {
            shutdown.store(true, Ordering::Release);
            wake_accept(local_addr);
            break;
        }
    }
}

fn accept_loop(listener: TcpListener, state: Arc<SharedState>, shutdown: Arc<AtomicBool>) {
    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                state.touch_activity();
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(state.read_timeout));
                let _ = stream.set_write_timeout(Some(state.write_timeout));

                let Some(permit) = ConnectionPermit::try_acquire(Arc::clone(&state)) else {
                    let body = json!({ "error": "too many concurrent connections" }).to_string();
                    let _ = write_http_response(&mut stream, 503, "Service Unavailable", &body);
                    continue;
                };

                let conn_state = Arc::clone(&state);
                let spawn_res =
                    thread::Builder::new()
                        .name("a2a-worker".to_string())
                        .spawn(move || {
                            let _permit = permit;
                            handle_connection(stream, &conn_state);
                        });
                if spawn_res.is_err() {
                    // Permit dropped automatically when spawn fails.
                }
            }
            Err(_) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

struct HttpRequest {
    method: String,
    path: String,
    body: String,
}

enum ParseFailure {
    BadRequest(String),
    HeadersTooLarge,
    PayloadTooLarge(usize),
    NotImplemented(String),
    Timeout,
}

fn handle_connection(mut stream: TcpStream, state: &SharedState) {
    let req = match read_http_request(&mut stream, state.max_header_bytes, state.max_body_bytes) {
        Ok(r) => r,
        Err(ParseFailure::BadRequest(msg)) => {
            let body = json!({ "error": msg }).to_string();
            let _ = write_http_response(&mut stream, 400, "Bad Request", &body);
            return;
        }
        Err(ParseFailure::HeadersTooLarge) => {
            let body = json!({ "error": "request headers exceed limit" }).to_string();
            let _ = write_http_response(&mut stream, 431, "Request Header Fields Too Large", &body);
            return;
        }
        Err(ParseFailure::PayloadTooLarge(limit)) => {
            let body = json!({ "error": format!("request body exceeds limit of {limit} bytes") })
                .to_string();
            let _ = write_http_response(&mut stream, 413, "Payload Too Large", &body);
            return;
        }
        Err(ParseFailure::NotImplemented(msg)) => {
            let body = json!({ "error": msg }).to_string();
            let _ = write_http_response(&mut stream, 501, "Not Implemented", &body);
            return;
        }
        Err(ParseFailure::Timeout) => {
            let body = json!({ "error": "request read timeout" }).to_string();
            let _ = write_http_response(&mut stream, 408, "Request Timeout", &body);
            return;
        }
    };

    state.touch_activity();

    let clean_path = req.path.split('?').next().unwrap_or(&req.path);
    match (req.method.as_str(), clean_path) {
        ("GET", "/.well-known/agent.json" | "/.well-known/agent-card.json") => {
            let card = agent_card(&state.public_url);
            let body = serde_json::to_string(&card).unwrap_or_else(|_| "{}".to_string());
            let _ = write_http_response(&mut stream, 200, "OK", &body);
        }
        ("GET", "/health") => {
            let health = json!({
                "status": "ok",
                "service": "mcp-a2a-bridge",
                "version": env!("CARGO_PKG_VERSION"),
                "tasks_stored": state.ledger.len(),
                "tasks_capacity": state.ledger.capacity(),
                "tasks_evicted": state.ledger.evicted_count(),
                "active_connections": state.active_connections.load(Ordering::Relaxed)
            });
            let _ = write_http_response(&mut stream, 200, "OK", &health.to_string());
        }
        ("POST", "/") => {
            let rpc_resp = handle_jsonrpc_request(&req.body, &state.ledger);
            let _ = write_http_response(&mut stream, 200, "OK", &rpc_resp.to_string());
        }
        (_, "/.well-known/agent.json" | "/.well-known/agent-card.json" | "/health" | "/") => {
            let body = json!({ "error": "method not allowed" }).to_string();
            let _ = write_http_response(&mut stream, 405, "Method Not Allowed", &body);
        }
        _ => {
            let body = json!({ "error": "not found", "path": clean_path }).to_string();
            let _ = write_http_response(&mut stream, 404, "Not Found", &body);
        }
    }
}

fn read_http_request<R: Read>(
    reader: &mut R,
    max_header_bytes: usize,
    max_body_bytes: usize,
) -> Result<HttpRequest, ParseFailure> {
    let mut raw = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
    let header_end = loop {
        if let Some(pos) = find_header_end(&raw) {
            break pos;
        }
        if raw.len() > max_header_bytes {
            return Err(ParseFailure::HeadersTooLarge);
        }
        match reader.read(&mut chunk) {
            Ok(0) => {
                return Err(ParseFailure::BadRequest(
                    "unexpected EOF before HTTP headers completed".to_string(),
                ));
            }
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if let Some(pos) = find_header_end(&raw) {
                    if pos > max_header_bytes {
                        return Err(ParseFailure::HeadersTooLarge);
                    }
                    break pos;
                }
                if raw.len() > max_header_bytes {
                    return Err(ParseFailure::HeadersTooLarge);
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(ParseFailure::Timeout);
            }
            Err(err) => {
                return Err(ParseFailure::BadRequest(format!("read error: {err}")));
            }
        }
    };

    let header_bytes = &raw[..header_end];
    let header_text = std::str::from_utf8(header_bytes)
        .map_err(|_| ParseFailure::BadRequest("non-UTF-8 HTTP headers".to_string()))?;

    let mut lines = header_text.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| ParseFailure::BadRequest("empty HTTP request".to_string()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ParseFailure::BadRequest("missing HTTP method".to_string()))?
        .to_string();
    let path = parts
        .next()
        .ok_or_else(|| ParseFailure::BadRequest("missing HTTP request target".to_string()))?
        .to_string();
    let version = parts
        .next()
        .ok_or_else(|| ParseFailure::BadRequest("missing HTTP version".to_string()))?;
    if !version.starts_with("HTTP/1.") {
        return Err(ParseFailure::BadRequest(format!(
            "unsupported HTTP version: {version}"
        )));
    }

    let mut content_length: Option<usize> = None;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ParseFailure::BadRequest(format!(
                "malformed header line: {line}"
            )));
        };
        let key = name.trim();
        let val = value.trim();
        if key.eq_ignore_ascii_case("transfer-encoding") {
            return Err(ParseFailure::NotImplemented(
                "Transfer-Encoding is not supported; send Content-Length".to_string(),
            ));
        }
        if key.eq_ignore_ascii_case("content-length") {
            let parsed: usize = val.parse().map_err(|_| {
                ParseFailure::BadRequest(format!("invalid Content-Length value: {val}"))
            })?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(ParseFailure::BadRequest(
                        "conflicting duplicate Content-Length headers".to_string(),
                    ));
                }
            }
            content_length = Some(parsed);
        }
    }

    let expected_len = content_length.unwrap_or(0);
    if expected_len > max_body_bytes {
        return Err(ParseFailure::PayloadTooLarge(max_body_bytes));
    }

    let body_start = header_end + 4;
    let mut body_bytes = Vec::with_capacity(expected_len);
    if body_start < raw.len() {
        let already = &raw[body_start..];
        let take = already.len().min(expected_len);
        body_bytes.extend_from_slice(&already[..take]);
    }

    while body_bytes.len() < expected_len {
        let remaining = expected_len - body_bytes.len();
        let to_read = remaining.min(chunk.len());
        match reader.read(&mut chunk[..to_read]) {
            Ok(0) => {
                return Err(ParseFailure::BadRequest(
                    "unexpected EOF before request body completed".to_string(),
                ));
            }
            Ok(n) => body_bytes.extend_from_slice(&chunk[..n]),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(ParseFailure::Timeout);
            }
            Err(err) => return Err(ParseFailure::BadRequest(format!("body read error: {err}"))),
        }
    }

    let body = String::from_utf8(body_bytes)
        .map_err(|_| ParseFailure::BadRequest("request body is not valid UTF-8".to_string()))?;

    Ok(HttpRequest { method, path, body })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn write_http_response<W: Write>(
    writer: &mut W,
    status: u16,
    reason: &str,
    body: &str,
) -> Result<(), BridgeError> {
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         X-Content-Type-Options: nosniff\r\n\
         \r\n\
         {body}",
        body.len()
    );
    writer.write_all(response.as_bytes())?;
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::clock::SystemClock;

    fn send_raw_http(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn http_server_serves_health_agent_card_rpc_and_enforces_body_limit() {
        let cfg = A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            max_body_bytes: 1024,
            read_timeout: Duration::from_millis(500),
            write_timeout: Duration::from_millis(500),
            ..A2aConfig::default()
        };
        let handle = A2aServer::start(cfg, Arc::new(SystemClock)).unwrap();
        let addr = handle.local_addr();

        let health = send_raw_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"status\":\"ok\""));

        let card = send_raw_http(
            addr,
            "GET /.well-known/agent.json HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(card.starts_with("HTTP/1.1 200 OK"));
        assert!(card.contains("\"diff_words\""));

        let rpc_body = json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tasks/send",
            "params": {
                "id": "http-task-1",
                "message": {
                    "role": "user",
                    "parts": [{
                        "kind": "data",
                        "data": {
                            "skill": "diff_words",
                            "arguments": {
                                "base": "hello world",
                                "edited": "hello rust"
                            }
                        }
                    }]
                }
            }
        })
        .to_string();
        let post = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            rpc_body.len(),
            rpc_body
        );
        let post_resp = send_raw_http(addr, &post);
        assert!(post_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(post_resp.contains("\"state\":\"completed\""));

        // Oversize Content-Length rejected immediately with 413.
        let oversize = "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999\r\n\r\n";
        let too_large = send_raw_http(addr, oversize);
        assert!(too_large.starts_with("HTTP/1.1 413 Payload Too Large"));

        handle.shutdown().unwrap();
    }

    #[test]
    fn http_server_times_out_stalled_client() {
        let cfg = A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            read_timeout: Duration::from_millis(120),
            write_timeout: Duration::from_millis(500),
            ..A2aConfig::default()
        };
        let handle = A2aServer::start(cfg, Arc::new(SystemClock)).unwrap();
        let addr = handle.local_addr();

        // Send incomplete headers and stall.
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream.write_all(b"POST / HTTP/1.1\r\nHost: loc").unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 408 Request Timeout"));

        handle.shutdown().unwrap();
    }
}
