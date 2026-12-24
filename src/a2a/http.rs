//! Zero-external-dependency HTTP/1.1 server for Google A2A built on `std::net::TcpListener`.
//!
//! Safety & operational invariants:
//! - Every request is read under one **absolute** deadline (`Instant::now() + request_timeout`)
//!   that covers header *and* body reads; the remaining budget is re-armed on the socket before
//!   each read iteration, so a slow-drip client cannot hold a worker indefinitely.
//! - Strict `write_timeout` on every accepted TCP socket; the read timeout is derived per read
//!   from the absolute deadline.
//! - Bounded header size/line count, bounded request body (`max_body_bytes`), and bounded
//!   concurrent connections (`max_concurrent_connections`) with RAII permit release.
//! - Exact `HTTP/1.0`/`HTTP/1.1` version matching, `Host`/`Origin` validation, JSON content-type
//!   enforcement on `POST`, and optional bearer-token authentication.
//! - JSON-RPC 2.0 notifications (no `id`) answer with `204 No Content` and no body.
//! - Clean cooperative shutdown via `AtomicBool` with non-blocking accept polling; spawned worker
//!   `JoinHandle`s are tracked in shared state and joined during shutdown/`Drop`.

use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::a2a::ledger::{constant_time_token_eq, TaskLedger, DEFAULT_MAX_TASKS};
use crate::a2a::protocol::{agent_card, handle_jsonrpc_request_with_hooks, RpcAuth};
use crate::clock::Clock;
use crate::error::BridgeError;

pub const DEFAULT_HEADER_LIMIT_BYTES: usize = 16 * 1024;
pub const DEFAULT_BODY_LIMIT_BYTES: usize = 2 * 1024 * 1024;
pub const DEFAULT_IO_TIMEOUT_MS: u64 = 5_000;
pub const DEFAULT_REQUEST_TIMEOUT_MS: u64 = 10_000;
pub const DEFAULT_MAX_CONCURRENT_CONNECTIONS: usize = 32;
/// Upper bound on the number of header field lines accepted per request.
pub const DEFAULT_MAX_HEADER_LINES: usize = 64;
/// Upper bound on how long graceful shutdown waits for in-flight worker threads.
///
/// Workers are signalled cooperatively (shutdown flag plus socket `shutdown`) so they normally
/// finish in milliseconds; the two-second ceiling only bounds a worker stuck inside a
/// non-interruptible computation. A drain that still exceeds it is reported, never silently
/// swallowed.
const WORKER_DRAIN_GRACE: Duration = Duration::from_secs(2);
/// How long a finished response may spend draining unread client bytes before the socket closes.
///
/// The client may still be pushing request bytes when the server answers (for example with an
/// early `408` or `413`). Closing a socket that still has unread data queued makes the stack emit
/// a TCP `RST`, which can discard the response bytes the peer has not read yet. A short, bounded
/// drain lets the peer observe the response and the half-close first.
///
/// The window is independent of `request_timeout`: a small absolute budget (for example `300ms`)
/// must not shorten the drain so much that the socket closes while a slow-drip peer is still
/// transmitting, which would destroy the already-written response. `750ms` comfortably covers a
/// client that writes for ~600ms while staying bounded for well-behaved peers that close promptly.
const CLOSE_LINGER_GRACE: Duration = Duration::from_millis(750);
/// Per-read timeout used while draining, so the linger loop stays responsive to the deadline.
const CLOSE_LINGER_POLL: Duration = Duration::from_millis(25);
/// Per-read socket poll slice while waiting for client bytes so server shutdown (`AtomicBool`)
/// wakes workers within 50ms even on platforms where `TcpStream::shutdown` does not interrupt `recv`.
const READ_SHUTDOWN_POLL: Duration = Duration::from_millis(50);

/// Configuration for the stdlib Google A2A HTTP server.
#[derive(Debug, Clone)]
pub struct A2aConfig {
    pub bind_addr: String,
    pub public_url: Option<String>,
    pub max_tasks: usize,
    pub read_timeout: Duration,
    pub write_timeout: Duration,
    /// Absolute wall-clock budget covering header **and** body reading for one request.
    pub request_timeout: Duration,
    pub max_header_bytes: usize,
    pub max_header_lines: usize,
    pub max_body_bytes: usize,
    pub max_concurrent_connections: usize,
    pub idle_timeout: Option<Duration>,
    /// When set, every JSON-RPC `POST /` must present `Authorization: Bearer <token>`.
    pub auth_token: Option<String>,
    /// Extra `Host` / `Origin` hostnames accepted in addition to the loopback defaults.
    pub allowed_hosts: Vec<String>,
    /// Explicit opt-in required to bind a non-loopback interface. `A2aServer::start` rejects a
    /// non-loopback bind unless this is set **and** `auth_token` is a non-empty token, so library
    /// callers cannot accidentally expose an unauthenticated server by bypassing the CLI guard.
    pub allow_non_loopback: bool,
}

impl Default for A2aConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8787".to_string(),
            public_url: None,
            max_tasks: DEFAULT_MAX_TASKS,
            read_timeout: Duration::from_millis(DEFAULT_IO_TIMEOUT_MS),
            write_timeout: Duration::from_millis(DEFAULT_IO_TIMEOUT_MS),
            request_timeout: Duration::from_millis(DEFAULT_REQUEST_TIMEOUT_MS),
            max_header_bytes: DEFAULT_HEADER_LIMIT_BYTES,
            max_header_lines: DEFAULT_MAX_HEADER_LINES,
            max_body_bytes: DEFAULT_BODY_LIMIT_BYTES,
            max_concurrent_connections: DEFAULT_MAX_CONCURRENT_CONNECTIONS,
            idle_timeout: None,
            auth_token: None,
            allowed_hosts: Vec::new(),
            allow_non_loopback: false,
        }
    }
}

/// Maximum number of panicked worker diagnostics retained in memory across reaping passes.
const MAX_RECORDED_WORKER_PANICS: usize = 64;

/// Optional per-sample progress hook type forwarded into `batch_benchmark_with_limits` for tests.
pub type BatchSampleHook = Arc<dyn Fn(usize) + Send + Sync>;

struct SharedState {
    ledger: TaskLedger,
    public_url: String,
    read_timeout: Duration,
    write_timeout: Duration,
    request_timeout: Duration,
    max_header_bytes: usize,
    max_header_lines: usize,
    max_body_bytes: usize,
    max_concurrent: usize,
    auth_token: Option<String>,
    allowed_hosts: Vec<String>,
    local_addr: SocketAddr,
    active_connections: AtomicUsize,
    last_activity_ms: AtomicU64,
    started_at: Instant,
    /// Cooperative shutdown signal shared with accept/idle/worker threads.
    shutdown: Arc<AtomicBool>,
    /// Live worker threads and the peer sockets they serve, joined during shutdown.
    workers: Mutex<Vec<WorkerSlot>>,
    /// Panics observed when reaping already-finished workers during accept passes (`P2-03`).
    worker_panics: Mutex<Vec<String>>,
    /// Count of additional worker panics beyond [`MAX_RECORDED_WORKER_PANICS`].
    dropped_worker_panics: AtomicUsize,
    /// Optional hook fired inside `batch_benchmark_with_limits` after each processed sample.
    batch_hook: Option<BatchSampleHook>,
    /// Optional hook fired right after `accept_loop` registers a new live worker slot.
    on_worker_registered: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// A tracked worker thread: its `JoinHandle` plus a duplicate of the peer socket, shut down on
/// shutdown so a worker blocked in a request read wakes up instead of waiting out its deadline.
struct WorkerSlot {
    handle: JoinHandle<()>,
    peer: SocketAddr,
    socket: TcpStream,
}

impl SharedState {
    fn touch_activity(&self) {
        let elapsed = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_activity_ms.store(elapsed, Ordering::Relaxed);
    }

    fn record_worker_panic(&self, msg: String) {
        let mut guard = match self.worker_panics.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.len() < MAX_RECORDED_WORKER_PANICS {
            guard.push(msg);
        } else {
            self.dropped_worker_panics.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn take_worker_panics(&self, failures: &mut Vec<String>) {
        let mut drained: Vec<String> = match self.worker_panics.lock() {
            Ok(mut guard) => guard.drain(..).collect(),
            Err(poisoned) => poisoned.into_inner().drain(..).collect(),
        };
        failures.append(&mut drained);
        let dropped = self.dropped_worker_panics.swap(0, Ordering::AcqRel);
        if dropped > 0 {
            failures.push(format!("{dropped} additional worker panic(s) omitted"));
        }
    }

    fn shutdown_worker_sockets(&self) {
        let sockets: Vec<TcpStream> = match self.workers.lock() {
            Ok(guard) => guard
                .iter()
                .filter_map(|slot| slot.socket.try_clone().ok())
                .collect(),
            Err(poisoned) => poisoned
                .into_inner()
                .iter()
                .filter_map(|slot| slot.socket.try_clone().ok())
                .collect(),
        };
        for socket in sockets {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }

    fn drain_workers(&self, max_wait: Duration) -> Result<(), BridgeError> {
        let slots: Vec<WorkerSlot> = match self.workers.lock() {
            Ok(mut guard) => guard.drain(..).collect(),
            Err(poisoned) => poisoned.into_inner().drain(..).collect(),
        };
        let deadline = Instant::now() + max_wait;
        let mut failures: Vec<String> = Vec::new();
        self.take_worker_panics(&mut failures);

        for slot in slots {
            let _ = slot.socket.shutdown(Shutdown::Both);
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                failures.push(format!(
                    "worker for {} missed the drain deadline",
                    slot.peer
                ));
                continue;
            }
            match join_with_timeout(slot.handle, remaining) {
                Ok(()) => {}
                Err(JoinOutcome::TimedOut) => failures.push(format!(
                    "worker for {} did not exit within the drain grace period",
                    slot.peer
                )),
                Err(JoinOutcome::Panicked) => failures.push(format!(
                    "worker for {} panicked while serving its request",
                    slot.peer
                )),
            }
        }

        // Wait out the remainder of the grace period for permits still in flight.
        while self.active_connections.load(Ordering::Acquire) > 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        let stragglers = self.active_connections.load(Ordering::Acquire);
        if stragglers > 0 {
            failures.push(format!(
                "{stragglers} connection permit(s) were still held after the drain grace period"
            ));
        }

        self.take_worker_panics(&mut failures);
        if failures.is_empty() {
            Ok(())
        } else {
            Err(BridgeError::Timeout(failures.join("; ")))
        }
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

    /// Blocks until the server terminates (via `shutdown_flag().store(true, ...)` or idle timeout).
    ///
    /// External `shutdown_flag` flips wake the non-blocking accept loop within at most its 10ms
    /// poll interval (and the idle watcher within 50ms), after which active worker sockets are
    /// shut down proactively and joined within [`WORKER_DRAIN_GRACE`].
    pub fn wait(mut self) -> Result<(), BridgeError> {
        if let Some(handle) = self.accept_thread.take() {
            join_named(handle, "a2a-accept")?;
        }
        self.shutdown.store(true, Ordering::Release);
        self.state.shutdown_worker_sockets();
        if let Some(handle) = self.idle_thread.take() {
            join_named(handle, "a2a-idle-watch")?;
        }
        self.drain_workers(WORKER_DRAIN_GRACE)
    }

    /// Signals graceful shutdown, wakes the blocking listener, and drains active handlers.
    pub fn shutdown(mut self) -> Result<(), BridgeError> {
        self.signal_and_join()?;
        self.drain_workers(WORKER_DRAIN_GRACE)
    }

    fn signal_and_join(&mut self) -> Result<(), BridgeError> {
        self.shutdown.store(true, Ordering::Release);
        wake_accept(self.local_addr);
        // Proactively shut down active worker sockets so any blocked read/write wakes promptly.
        self.state.shutdown_worker_sockets();
        if let Some(handle) = self.accept_thread.take() {
            join_named(handle, "a2a-accept")?;
        }
        if let Some(handle) = self.idle_thread.take() {
            join_named(handle, "a2a-idle-watch")?;
        }
        Ok(())
    }

    /// Cooperatively stops and joins every tracked worker thread within `max_wait`.
    fn drain_workers(&self, max_wait: Duration) -> Result<(), BridgeError> {
        self.state.drain_workers(max_wait)
    }
}

/// Joins a named background thread, reporting a panic instead of discarding the `Result`.
fn join_named(handle: JoinHandle<()>, name: &str) -> Result<(), BridgeError> {
    handle
        .join()
        .map_err(|_| BridgeError::Protocol(format!("{name} thread panicked during shutdown")))
}

enum JoinOutcome {
    TimedOut,
    Panicked,
}

/// Joins `handle` if it finishes within `limit`; otherwise reports [`JoinOutcome::TimedOut`].
///
/// `std::thread::JoinHandle` exposes no timed join, so completion is polled through
/// `is_finished` (stable since Rust 1.61) before the final blocking `join`.
fn join_with_timeout(handle: JoinHandle<()>, limit: Duration) -> Result<(), JoinOutcome> {
    let deadline = Instant::now() + limit;
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            return Err(JoinOutcome::TimedOut);
        }
        thread::sleep(Duration::from_millis(2));
    }
    handle.join().map_err(|_| JoinOutcome::Panicked)
}

impl Drop for A2aServerHandle {
    fn drop(&mut self) {
        if let Err(err) = self.signal_and_join() {
            eprintln!("a2a: shutdown error: {err}");
        }
        if let Err(err) = self.drain_workers(WORKER_DRAIN_GRACE) {
            eprintln!("a2a: {err}");
        }
    }
}

impl A2aServer {
    /// Binds the TCP socket immediately and starts serving requests on background threads.
    ///
    /// P1-03: a non-loopback bind is enforced **here**, inside the library API, not only in the
    /// CLI. Exposing the server to the network requires `allow_non_loopback: true` *and* a
    /// non-empty `auth_token`, so a library caller cannot accidentally start an unauthenticated
    /// public server by constructing [`A2aConfig`] directly.
    pub fn start(config: A2aConfig, clock: Arc<dyn Clock>) -> Result<A2aServerHandle, BridgeError> {
        Self::start_with_batch_hook(config, clock, None)
    }

    /// Starts the A2A server with an optional per-sample batch progress hook for deterministic
    /// mid-batch cancellation integration tests.
    #[doc(hidden)]
    pub fn start_with_batch_hook(
        config: A2aConfig,
        clock: Arc<dyn Clock>,
        batch_hook: Option<BatchSampleHook>,
    ) -> Result<A2aServerHandle, BridgeError> {
        Self::start_with_spawner_internal(
            config,
            clock,
            |name, task| thread::Builder::new().name(name.to_string()).spawn(task),
            WORKER_DRAIN_GRACE,
            batch_hook,
            None,
            None,
        )
    }

    fn start_with_spawner_internal<S>(
        config: A2aConfig,
        clock: Arc<dyn Clock>,
        mut spawn_fn: S,
        drain_wait: Duration,
        batch_hook: Option<BatchSampleHook>,
        on_worker_registered: Option<Arc<dyn Fn() + Send + Sync>>,
        state_out: Option<&mut Option<Arc<SharedState>>>,
    ) -> Result<A2aServerHandle, BridgeError>
    where
        S: FnMut(&str, Box<dyn FnOnce() + Send + 'static>) -> std::io::Result<JoinHandle<()>>,
    {
        let auth_token = config.auth_token.clone().filter(|t| !t.is_empty());
        enforce_bind_policy(
            &config.bind_addr,
            config.allow_non_loopback,
            auth_token.is_some(),
        )?;

        let listener = TcpListener::bind(&config.bind_addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        enforce_bound_addr_policy(local_addr, config.allow_non_loopback, auth_token.is_some())?;

        let public_url = config
            .public_url
            .clone()
            .unwrap_or_else(|| format!("http://{local_addr}"));
        let shutdown = Arc::new(AtomicBool::new(false));
        let state = Arc::new(SharedState {
            ledger: TaskLedger::new(config.max_tasks, clock),
            public_url: public_url.clone(),
            read_timeout: config.read_timeout,
            write_timeout: config.write_timeout,
            request_timeout: config.request_timeout.max(Duration::from_millis(1)),
            max_header_bytes: config.max_header_bytes.max(1024),
            max_header_lines: config.max_header_lines.max(1),
            max_body_bytes: config.max_body_bytes.max(1024),
            max_concurrent: config.max_concurrent_connections.max(1),
            auth_token,
            allowed_hosts: config.allowed_hosts.clone(),
            local_addr,
            active_connections: AtomicUsize::new(0),
            last_activity_ms: AtomicU64::new(0),
            started_at: Instant::now(),
            shutdown: Arc::clone(&shutdown),
            workers: Mutex::new(Vec::new()),
            worker_panics: Mutex::new(Vec::new()),
            dropped_worker_panics: AtomicUsize::new(0),
            batch_hook,
            on_worker_registered,
        });
        if let Some(slot) = state_out {
            *slot = Some(Arc::clone(&state));
        }

        let accept_shutdown = Arc::clone(&shutdown);
        let accept_state = Arc::clone(&state);

        let accept_thread = spawn_fn(
            "a2a-accept",
            Box::new(move || {
                accept_loop(listener, accept_state, accept_shutdown);
            }),
        )?;

        let idle_thread = if let Some(limit) = config.idle_timeout {
            let watch_shutdown = Arc::clone(&shutdown);
            let watch_state = Arc::clone(&state);
            match spawn_fn(
                "a2a-idle-watch",
                Box::new(move || {
                    idle_watch_loop(local_addr, watch_state, watch_shutdown, limit);
                }),
            ) {
                Ok(handle) => Some(handle),
                Err(err) => {
                    // R5-P2-02 / R7-P2-01: stop accept_loop, shut down already-spawned worker
                    // sockets, join accept_loop, drain every worker thread, and preserve both the
                    // spawn failure and any incomplete rollback/panic diagnostics.
                    shutdown.store(true, Ordering::Release);
                    state.shutdown_worker_sockets();
                    wake_accept(local_addr);
                    let mut rollback_issues: Vec<String> = Vec::new();
                    if let Err(join_err) = join_named(accept_thread, "a2a-accept") {
                        rollback_issues.push(join_err.to_string());
                    }
                    if let Err(drain_err) = state.drain_workers(drain_wait) {
                        rollback_issues.push(drain_err.to_string());
                    }
                    if rollback_issues.is_empty() {
                        return Err(err.into());
                    }
                    return Err(BridgeError::Io(std::io::Error::new(
                        err.kind(),
                        format!("{err}; rollback incomplete: {}", rollback_issues.join("; ")),
                    )));
                }
            }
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

/// True when `bind_addr` names a loopback-only listener (`127.0.0.0/8`, `::1`, `localhost`).
///
/// Anything that cannot be proven loopback — a bare port such as `:8787`, `0.0.0.0`, a LAN IP, or
/// an unresolvable hostname — is treated as exposing the network and requires the explicit
/// `allow_non_loopback` opt-in plus an auth token.
fn is_loopback_bind(bind_addr: &str) -> bool {
    let addr = bind_addr.trim();
    if let Ok(socket) = addr.parse::<SocketAddr>() {
        return socket.ip().is_loopback();
    }
    let host = if let Some(rest) = addr.strip_prefix('[') {
        match rest.split_once(']') {
            Some((inner, _)) => inner,
            None => return false,
        }
    } else {
        match addr.rsplit_once(':') {
            Some((h, _)) => h,
            None => addr,
        }
    };
    let host = host.trim();
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// P1-03: rejects an unauthenticated non-loopback bind before the socket is created.
fn enforce_bind_policy(
    bind_addr: &str,
    allow_non_loopback: bool,
    has_auth_token: bool,
) -> Result<(), BridgeError> {
    if is_loopback_bind(bind_addr) {
        return Ok(());
    }
    if !allow_non_loopback {
        return Err(BridgeError::InvalidInput(format!(
            "refusing to bind non-loopback address '{bind_addr}' without explicit \
             allow_non_loopback opt-in"
        )));
    }
    if !has_auth_token {
        return Err(BridgeError::InvalidInput(
            "non-loopback bind requires a non-empty auth_token to be configured".to_string(),
        ));
    }
    Ok(())
}

/// Re-checks the policy against the address actually bound (covers hostnames that resolve to a
/// non-loopback interface), so the guard cannot be bypassed by a DNS name.
fn enforce_bound_addr_policy(
    local_addr: SocketAddr,
    allow_non_loopback: bool,
    has_auth_token: bool,
) -> Result<(), BridgeError> {
    if local_addr.ip().is_loopback() {
        return Ok(());
    }
    if !allow_non_loopback {
        return Err(BridgeError::InvalidInput(format!(
            "refusing to serve on non-loopback address '{local_addr}' without explicit \
             allow_non_loopback opt-in"
        )));
    }
    if !has_auth_token {
        return Err(BridgeError::InvalidInput(
            "non-loopback bind requires a non-empty auth_token to be configured".to_string(),
        ));
    }
    Ok(())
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
            Ok((mut stream, peer)) => {
                if shutdown.load(Ordering::Acquire) {
                    let _ = stream.shutdown(Shutdown::Both);
                    break;
                }
                // Accepted sockets must operate in blocking mode with explicit read/write timeouts
                // even though the listener itself is non-blocking (`R5-P2-03`).
                if stream.set_nonblocking(false).is_err() {
                    let _ = stream.shutdown(Shutdown::Both);
                    continue;
                }
                state.touch_activity();
                let _ = stream.set_nodelay(true);

                // P1-02: a socket whose write timeout cannot be configured must NEVER perform a
                // blocking write on the accept loop. Fail cleanly without blocking the listener.
                if let Err(err) = stream.set_write_timeout(Some(state.write_timeout)) {
                    if stream.set_nonblocking(true).is_ok() {
                        let body = json!({
                            "error": format!("server cannot configure a write timeout: {err}")
                        })
                        .to_string();
                        let _ =
                            write_http_response(&mut stream, 500, "Internal Server Error", &body);
                    }
                    let _ = stream.shutdown(Shutdown::Both);
                    continue;
                }

                let Some(permit) = ConnectionPermit::try_acquire(Arc::clone(&state)) else {
                    let body = json!({ "error": "too many concurrent connections" }).to_string();
                    let _ = write_http_response(&mut stream, 503, "Service Unavailable", &body);
                    continue;
                };

                // A duplicate socket handle lets shutdown wake a worker blocked in a read.
                let socket_for_shutdown = match stream.try_clone() {
                    Ok(socket) => socket,
                    Err(err) => {
                        let body = json!({
                            "error": format!("server cannot duplicate connection socket: {err}")
                        })
                        .to_string();
                        let _ =
                            write_http_response(&mut stream, 500, "Internal Server Error", &body);
                        continue;
                    }
                };

                let conn_state = Arc::clone(&state);
                let conn_shutdown = Arc::clone(&state.shutdown);
                let spawn_res =
                    thread::Builder::new()
                        .name("a2a-worker".to_string())
                        .spawn(move || {
                            let _permit = permit;
                            handle_connection(stream, &conn_state, conn_shutdown);
                        });
                // When spawn fails the permit is dropped automatically as `spawn_res` is consumed.
                if let Ok(handle) = spawn_res {
                    // Track the handle and socket so shutdown joins workers instead of detaching
                    // them. Join already-finished workers outside the mutex so panics are never
                    // silently discarded when keeping the list bounded under load (`P2-03`).
                    let finished: Vec<WorkerSlot> = {
                        let mut workers = match state.workers.lock() {
                            Ok(guard) => guard,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        let mut active = Vec::with_capacity(workers.len() + 1);
                        let mut done = Vec::new();
                        for slot in workers.drain(..) {
                            if slot.handle.is_finished() {
                                done.push(slot);
                            } else {
                                active.push(slot);
                            }
                        }
                        active.push(WorkerSlot {
                            handle,
                            peer,
                            socket: socket_for_shutdown,
                        });
                        *workers = active;
                        done
                    };
                    for slot in finished {
                        if slot.handle.join().is_err() {
                            state.record_worker_panic(format!(
                                "worker for {} panicked while serving its request",
                                slot.peer
                            ));
                        }
                    }
                    if let Some(cb) = state.on_worker_registered.as_ref() {
                        cb();
                    }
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
    version: String,
    headers: Vec<(String, String)>,
    body: String,
}

impl HttpRequest {
    /// First header value for `name` (case-insensitive).
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Every header value for `name` (case-insensitive), preserving wire order.
    fn header_values(&self, name: &str) -> Vec<&str> {
        self.headers
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }
}

enum ParseFailure {
    BadRequest(String),
    HeadersTooLarge(String),
    PayloadTooLarge(usize),
    NotImplemented(String),
    Timeout,
    Shutdown,
}

fn handle_connection(mut stream: TcpStream, state: &SharedState, shutdown: Arc<AtomicBool>) {
    // Cooperative shutdown: a connection accepted just as the server stops is closed without
    // being served, so the worker exits promptly instead of starting a fresh request.
    if shutdown.load(Ordering::Acquire) {
        let _ = stream.shutdown(Shutdown::Both);
        return;
    }
    serve_request(&mut stream, state, &shutdown);
    close_gracefully(&mut stream, &shutdown);
}

/// Writes exactly one response (or nothing on I/O failure) for a single request.
///
/// P1-02: one absolute `deadline` covers header read, body read, dispatch, and every chunk of the
/// response write. `200`/`204` responses are strictly gated on `remaining_until(deadline).is_some()`,
/// so an expired request can never deliver a late success past its deadline.
fn serve_request(stream: &mut TcpStream, state: &SharedState, shutdown: &AtomicBool) {
    let started = Instant::now();
    let deadline = started + state.request_timeout;
    let write_reserve = response_write_reserve(state.request_timeout);
    let read_deadline = started + state.request_timeout.saturating_sub(write_reserve);
    let req = match read_http_request(
        stream,
        read_deadline,
        state.read_timeout,
        state.max_header_bytes,
        state.max_header_lines,
        state.max_body_bytes,
        shutdown,
    ) {
        Ok(r) => r,
        Err(ParseFailure::BadRequest(msg)) => {
            let body = json!({ "error": msg }).to_string();
            respond(
                stream,
                deadline,
                state.write_timeout,
                400,
                "Bad Request",
                &body,
            );
            return;
        }
        Err(ParseFailure::HeadersTooLarge(msg)) => {
            let body = json!({ "error": msg }).to_string();
            respond(
                stream,
                deadline,
                state.write_timeout,
                431,
                "Request Header Fields Too Large",
                &body,
            );
            return;
        }
        Err(ParseFailure::PayloadTooLarge(limit)) => {
            let body = json!({ "error": format!("request body exceeds limit of {limit} bytes") })
                .to_string();
            respond(
                stream,
                deadline,
                state.write_timeout,
                413,
                "Payload Too Large",
                &body,
            );
            return;
        }
        Err(ParseFailure::NotImplemented(msg)) => {
            let body = json!({ "error": msg }).to_string();
            respond(
                stream,
                deadline,
                state.write_timeout,
                501,
                "Not Implemented",
                &body,
            );
            return;
        }
        Err(ParseFailure::Timeout) => {
            let body = json!({ "error": "request read timeout" }).to_string();
            respond_timeout_error(
                stream,
                deadline,
                state.write_timeout,
                408,
                "Request Timeout",
                &body,
            );
            return;
        }
        Err(ParseFailure::Shutdown) => {
            let _ = stream.shutdown(Shutdown::Both);
            return;
        }
    };

    state.touch_activity();

    // P2-05: validate `Host`, `Origin`, and duplicate headers before doing any work.
    if let Err((status, reason, msg)) = validate_host_and_origin(&req, state) {
        let body = json!({ "error": msg }).to_string();
        respond(stream, deadline, state.write_timeout, status, reason, &body);
        return;
    }

    let bearer = extract_bearer_token(req.header("authorization"));
    let clean_path = req.path.split('?').next().unwrap_or(&req.path);

    match (req.method.as_str(), clean_path) {
        ("GET", "/.well-known/agent.json" | "/.well-known/agent-card.json") => {
            let card = agent_card(&state.public_url);
            let body = serde_json::to_string(&card).unwrap_or_else(|_| "{}".to_string());
            respond(stream, deadline, state.write_timeout, 200, "OK", &body);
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
            respond(
                stream,
                deadline,
                state.write_timeout,
                200,
                "OK",
                &health.to_string(),
            );
        }
        ("POST", "/") => {
            // P1-03: when a server bearer token is configured, require a constant-time match.
            if let Some(expected) = &state.auth_token {
                let verified = bearer
                    .as_deref()
                    .is_some_and(|given| constant_time_token_eq(given, expected));
                if !verified {
                    let body = json!({ "error": "missing or invalid bearer token" }).to_string();
                    respond_bearer_challenge(stream, deadline, state.write_timeout, &body);
                    return;
                }
            }

            // P2-05: JSON-RPC requests must declare `application/json`.
            if !is_json_content_type(req.header("content-type")) {
                let body = json!({
                    "error": "Content-Type must be application/json for JSON-RPC requests"
                })
                .to_string();
                respond(
                    stream,
                    deadline,
                    state.write_timeout,
                    415,
                    "Unsupported Media Type",
                    &body,
                );
                return;
            }

            // P1-02: enforce the request deadline across BOTH dispatch AND response write.
            let exec_deadline = deadline
                .checked_sub(write_reserve.min(Duration::from_millis(50)))
                .unwrap_or(deadline);
            if remaining_until(exec_deadline).is_none() {
                respond_timeout_error(
                    stream,
                    deadline,
                    state.write_timeout,
                    504,
                    "Gateway Timeout",
                    &json!({ "error": "request deadline exceeded" }).to_string(),
                );
                return;
            }

            let auth = RpcAuth::new(bearer);
            let rpc_resp = handle_jsonrpc_request_with_hooks(
                &req.body,
                &state.ledger,
                &auth,
                Some(exec_deadline),
                Some(shutdown),
                state.batch_hook.as_deref(),
            );

            // R3-P2-04: format the payload BEFORE the final deadline gate so serialization time
            // itself cannot push a `200`/`204` past deadline or drop the response without a 504.
            let prepared_200 =
                rpc_resp.map(|value| format_http_response(200, "OK", &value.to_string()));
            if remaining_until(deadline).is_none() {
                respond_timeout_error(
                    stream,
                    deadline,
                    state.write_timeout,
                    504,
                    "Gateway Timeout",
                    &json!({ "error": "request deadline exceeded" }).to_string(),
                );
                return;
            }

            // P2-04: the dispatcher returns `None` only for a *valid* JSON-RPC 2.0 notification
            // (no `id`); those are acknowledged with `204` and never fabricate `"id": null`.
            match prepared_200 {
                Some(raw_reply) => {
                    write_all_until(stream, raw_reply.as_bytes(), deadline, state.write_timeout);
                }
                None => respond_empty(stream, deadline, state.write_timeout, 204, "No Content"),
            }
        }
        (_, "/.well-known/agent.json" | "/.well-known/agent-card.json" | "/health" | "/") => {
            let body = json!({ "error": "method not allowed" }).to_string();
            respond(
                stream,
                deadline,
                state.write_timeout,
                405,
                "Method Not Allowed",
                &body,
            );
        }
        _ => {
            let body = json!({ "error": "not found", "path": clean_path }).to_string();
            respond(
                stream,
                deadline,
                state.write_timeout,
                404,
                "Not Found",
                &body,
            );
        }
    }
}

/// Fraction of the request budget reserved for writing the response, so a read that consumes its
/// share still leaves time to emit a `408`/error body inside the same absolute deadline.
fn response_write_reserve(total: Duration) -> Duration {
    (total / 5)
        .clamp(Duration::from_millis(5), Duration::from_millis(250))
        .min(total / 2)
}

/// Write cap reserved strictly for emitting terminal timeout notices (`408`/`504`) if the
/// request deadline elapsed right around timeout detection. Normal `200`/`204` responses NEVER
/// use this grace window.
const EXPIRED_ERROR_WRITE_GRACE: Duration = Duration::from_millis(250);
const WRITE_CHUNK_BYTES: usize = 16 * 1024;

/// Writes a byte buffer in chunks under BOTH the absolute `write_deadline` and the configured
/// per-operation `max_write_timeout`, so chunks never relax `state.write_timeout` nor exceed the
/// overall request budget.
fn write_all_until(
    stream: &mut TcpStream,
    mut data: &[u8],
    write_deadline: Instant,
    max_write_timeout: Duration,
) {
    while !data.is_empty() {
        let Some(remaining) = remaining_until(write_deadline) else {
            return;
        };
        if stream
            .set_write_timeout(Some(remaining.min(max_write_timeout)))
            .is_err()
        {
            return;
        }
        let chunk = &data[..data.len().min(WRITE_CHUNK_BYTES)];
        match stream.write(chunk) {
            Ok(0) => return,
            Ok(n) => data = &data[n..],
            Err(_) => return,
        }
    }
    if let Some(remaining) = remaining_until(write_deadline) {
        if stream
            .set_write_timeout(Some(remaining.min(max_write_timeout)))
            .is_ok()
        {
            let _ = stream.flush();
        }
    }
}

/// Writes a response strictly within `deadline` (drops without writing if `deadline` passed).
fn respond(
    stream: &mut TcpStream,
    deadline: Instant,
    max_write_timeout: Duration,
    status: u16,
    reason: &str,
    body: &str,
) {
    if remaining_until(deadline).is_none() {
        return;
    }
    let response = format_http_response(status, reason, body);
    write_all_until(stream, response.as_bytes(), deadline, max_write_timeout);
}

/// Writes a `408`/`504` timeout notice using remaining deadline or [`EXPIRED_ERROR_WRITE_GRACE`].
fn respond_timeout_error(
    stream: &mut TcpStream,
    deadline: Instant,
    max_write_timeout: Duration,
    status: u16,
    reason: &str,
    body: &str,
) {
    let write_deadline = if remaining_until(deadline).is_some() {
        deadline
    } else {
        Instant::now() + EXPIRED_ERROR_WRITE_GRACE
    };
    let response = format_http_response(status, reason, body);
    write_all_until(
        stream,
        response.as_bytes(),
        write_deadline,
        max_write_timeout,
    );
}

/// [`respond`] for a headers-only `204 No Content` reply.
fn respond_empty(
    stream: &mut TcpStream,
    deadline: Instant,
    max_write_timeout: Duration,
    status: u16,
    reason: &str,
) {
    if remaining_until(deadline).is_none() {
        return;
    }
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n\
         X-Content-Type-Options: nosniff\r\n\
         \r\n"
    );
    write_all_until(stream, response.as_bytes(), deadline, max_write_timeout);
}

fn respond_bearer_challenge(
    stream: &mut TcpStream,
    deadline: Instant,
    max_write_timeout: Duration,
    body: &str,
) {
    if remaining_until(deadline).is_none() {
        return;
    }
    let response = format!(
        "HTTP/1.1 401 Unauthorized\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         WWW-Authenticate: Bearer realm=\"mcp-a2a-bridge\"\r\n\
         Connection: close\r\n\
         X-Content-Type-Options: nosniff\r\n\
         \r\n\
         {body}",
        body.len()
    );
    write_all_until(stream, response.as_bytes(), deadline, max_write_timeout);
}

/// Half-closes the write direction and briefly drains unread client bytes before teardown,
/// returning immediately without lingering when server shutdown is in progress.
fn close_gracefully(stream: &mut TcpStream, shutdown: &AtomicBool) {
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
    if shutdown.load(Ordering::Acquire) {
        return;
    }

    let deadline = Instant::now() + CLOSE_LINGER_GRACE;
    let mut sink = [0u8; 2048];
    while !shutdown.load(Ordering::Acquire) {
        let Some(remaining) = remaining_until(deadline) else {
            break;
        };
        if stream
            .set_read_timeout(Some(remaining.min(CLOSE_LINGER_POLL)))
            .is_err()
        {
            break;
        }
        match stream.read(&mut sink) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {}
            Err(_) => break,
        }
    }
}

/// Returns the time left until `deadline`, or `None` once it has passed.
fn remaining_until(deadline: Instant) -> Option<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    (!remaining.is_zero()).then_some(remaining)
}

/// Validates `Host`, `Origin`, and the duplicate-header policy against the local bind host plus
/// explicitly allowed hosts.
///
/// Foreign browser origins are rejected with `403 Forbidden`; duplicate/unsplittable `Host`,
/// `Origin`, or `Content-Type` headers and a missing `Host` on `HTTP/1.1` are rejected with
/// `400 Bad Request`.
fn validate_host_and_origin(
    req: &HttpRequest,
    state: &SharedState,
) -> Result<(), (u16, &'static str, String)> {
    let bad_request = |msg: String| (400u16, "Bad Request", msg);

    // P2-05: exactly one value each for the singleton headers we act on.
    for name in ["host", "origin", "content-type"] {
        if req.header_values(name).len() > 1 {
            return Err(bad_request(format!(
                "duplicate {name} headers are not allowed"
            )));
        }
    }

    match req.header("host") {
        None => {
            if req.version == "HTTP/1.1" {
                return Err(bad_request("missing required Host header".to_string()));
            }
        }
        Some(authority) => {
            // P2-05: a port that is not a valid `u16` (empty, non-digit, or overflowing) is a
            // malformed authority, not a host we should try to allow.
            if !authority_authorized(authority, state) {
                return Err((403, "Forbidden", format!("host not allowed: {authority}")));
            }
        }
    }

    if let Some(origin) = req.header("origin") {
        // P2-05: `Origin` must be a bare `scheme://host[:port]` — a path, query, fragment, or
        // userinfo is never valid for an origin and is rejected outright.
        if !origin_is_bare(origin) || !authority_authorized(&origin_authority(origin), state) {
            return Err((
                403,
                "Forbidden",
                format!("cross-origin request rejected: {origin}"),
            ));
        }
    }
    Ok(())
}

/// True when `origin` is exactly `scheme://host[:port]` with an allowed scheme and no path,
/// query, fragment, or userinfo component.
fn origin_is_bare(origin: &str) -> bool {
    let origin = origin.trim();
    if origin.eq_ignore_ascii_case("null") {
        return false;
    }
    let Some((scheme, rest)) = origin.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    !rest.is_empty()
        && !rest.contains('/')
        && !rest.contains('?')
        && !rest.contains('#')
        && !rest.contains('@')
}

/// The authority portion of an `Origin` value; only meaningful after [`origin_is_bare`] holds.
fn origin_authority(origin: &str) -> String {
    let origin = origin.trim();
    match origin.split_once("://") {
        Some((_, rest)) => rest.to_string(),
        None => String::new(),
    }
}

/// Validates an authority (`host`, `host:port`, `[v6]`, `[v6]:port`) and its host allowance.
///
/// A port, when present, must parse as a non-empty `u16`; an empty (`host:`), non-digit, or
/// overflowing port makes the whole authority invalid.
fn authority_authorized(authority: &str, state: &SharedState) -> bool {
    let authority = authority.trim();
    if authority.is_empty() || authority.contains('/') || authority.contains('@') {
        return false;
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let Some((inner, tail)) = rest.split_once(']') else {
            return false;
        };
        if !inner
            .chars()
            .all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.')
        {
            return false;
        }
        let port = match tail.strip_prefix(':') {
            Some(raw) => Some(raw),
            None if tail.is_empty() => None,
            None => return false,
        };
        (inner.to_ascii_lowercase(), port)
    } else {
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        };
        if host.is_empty()
            || !host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_')
        {
            return false;
        }
        (host.to_ascii_lowercase(), port)
    };

    if let Some(port) = port {
        if port.is_empty()
            || !port.bytes().all(|b| b.is_ascii_digit())
            || port.parse::<u16>().is_err()
        {
            return false;
        }
    }
    is_allowed_host(&host, state)
}

fn is_allowed_host(host: &str, state: &SharedState) -> bool {
    let host = host.to_ascii_lowercase();
    if matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1") {
        return true;
    }
    if host == state.local_addr.ip().to_string().to_ascii_lowercase() {
        return true;
    }
    state.allowed_hosts.iter().any(|configured| {
        let configured = configured
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_ascii_lowercase();
        configured == host
    })
}

/// Extracts the token from an `Authorization: Bearer <token>` header.
fn extract_bearer_token(value: Option<&str>) -> Option<String> {
    let value = value?.trim();
    let (scheme, token) = value.split_once(char::is_whitespace)?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    if token.is_empty() {
        None
    } else {
        Some(token.to_string())
    }
}

/// True only for `application/json` (media-type parameters such as `charset` are ignored).
fn is_json_content_type(value: Option<&str>) -> bool {
    let Some(value) = value else {
        return false;
    };
    value
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("application/json")
}

enum ReadChunk {
    Bytes(usize),
    Eof,
}

/// Reads into `buf` with bounded poll slices so cooperative `shutdown` unblocks workers promptly
/// while preserving both the per-read idle budget and the absolute request deadline.
fn read_http_chunk_bounded(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
    read_idle_deadline: Instant,
    shutdown: &AtomicBool,
) -> Result<ReadChunk, ParseFailure> {
    loop {
        if shutdown.load(Ordering::Acquire) {
            return Err(ParseFailure::Shutdown);
        }
        let effective = deadline.min(read_idle_deadline);
        let remaining = effective.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ParseFailure::Timeout);
        }
        let slice = remaining.min(READ_SHUTDOWN_POLL);
        stream.set_read_timeout(Some(slice)).map_err(|err| {
            ParseFailure::BadRequest(format!("failed to configure socket read timeout: {err}"))
        })?;
        match stream.read(buf) {
            Ok(0) => return Ok(ReadChunk::Eof),
            Ok(n) => return Ok(ReadChunk::Bytes(n)),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                if shutdown.load(Ordering::Acquire) {
                    return Err(ParseFailure::Shutdown);
                }
                if Instant::now() >= effective {
                    return Err(ParseFailure::Timeout);
                }
            }
            Err(err) => {
                if shutdown.load(Ordering::Acquire) {
                    return Err(ParseFailure::Shutdown);
                }
                return Err(ParseFailure::BadRequest(format!("read error: {err}")));
            }
        }
    }
}

fn read_http_request(
    stream: &mut TcpStream,
    deadline: Instant,
    io_timeout: Duration,
    max_header_bytes: usize,
    max_header_lines: usize,
    max_body_bytes: usize,
    shutdown: &AtomicBool,
) -> Result<HttpRequest, ParseFailure> {
    let io_step = io_timeout.max(Duration::from_millis(1));
    let mut raw = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
    let mut idle_deadline = Instant::now() + io_step;
    let header_end = loop {
        if let Some(pos) = find_header_end(&raw) {
            if pos > max_header_bytes {
                return Err(ParseFailure::HeadersTooLarge(
                    "request headers exceed limit".to_string(),
                ));
            }
            break pos;
        }
        if raw.len() > max_header_bytes {
            return Err(ParseFailure::HeadersTooLarge(
                "request headers exceed limit".to_string(),
            ));
        }
        match read_http_chunk_bounded(stream, &mut chunk, deadline, idle_deadline, shutdown)? {
            ReadChunk::Eof => {
                return Err(ParseFailure::BadRequest(
                    "unexpected EOF before HTTP headers completed".to_string(),
                ));
            }
            ReadChunk::Bytes(n) => {
                idle_deadline = Instant::now() + io_step;
                raw.extend_from_slice(&chunk[..n]);
                if let Some(pos) = find_header_end(&raw) {
                    if pos > max_header_bytes {
                        return Err(ParseFailure::HeadersTooLarge(
                            "request headers exceed limit".to_string(),
                        ));
                    }
                    break pos;
                }
                if raw.len() > max_header_bytes {
                    return Err(ParseFailure::HeadersTooLarge(
                        "request headers exceed limit".to_string(),
                    ));
                }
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
    if parts.next().is_some() {
        return Err(ParseFailure::BadRequest(
            "malformed HTTP request line".to_string(),
        ));
    }
    // P2-05: exact version match only (`HTTP/1.0` | `HTTP/1.1`).
    if version != "HTTP/1.0" && version != "HTTP/1.1" {
        return Err(ParseFailure::BadRequest(format!(
            "unsupported HTTP version: {version}"
        )));
    }
    let version = version.to_string();

    let mut content_length: Option<usize> = None;
    let mut host_count = 0usize;
    let mut headers: Vec<(String, String)> = Vec::new();
    let mut header_line_count = 0usize;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        header_line_count = header_line_count.saturating_add(1);
        if header_line_count > max_header_lines {
            return Err(ParseFailure::HeadersTooLarge(
                "too many HTTP header lines".to_string(),
            ));
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ParseFailure::BadRequest(format!(
                "malformed header line: {line}"
            )));
        };
        let key = name.trim();
        let val = value.trim();
        if key.is_empty() {
            return Err(ParseFailure::BadRequest(
                "empty HTTP header name".to_string(),
            ));
        }
        if key.eq_ignore_ascii_case("transfer-encoding") {
            return Err(ParseFailure::NotImplemented(
                "Transfer-Encoding is not supported; send Content-Length".to_string(),
            ));
        }
        if key.eq_ignore_ascii_case("content-length") {
            // P2-03: reject *every* duplicate `Content-Length`, even when the values are equal.
            // Two length headers are ambiguous for any proxy rewriting the request, and the HTTP
            // spec requires rejection rather than deduplication of an identical pair.
            if content_length.is_some() {
                return Err(ParseFailure::BadRequest(
                    "duplicate Content-Length headers are not allowed".to_string(),
                ));
            }
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ParseFailure::BadRequest(format!(
                    "invalid Content-Length value: {val}"
                )));
            }
            let parsed: usize = val.parse().map_err(|_| {
                ParseFailure::BadRequest(format!("invalid Content-Length value: {val}"))
            })?;
            content_length = Some(parsed);
        }
        if key.eq_ignore_ascii_case("host") {
            host_count = host_count.saturating_add(1);
            if host_count > 1 {
                return Err(ParseFailure::BadRequest(
                    "duplicate or conflicting Host headers are not allowed".to_string(),
                ));
            }
        }
        headers.push((key.to_string(), val.to_string()));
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
        match read_http_chunk_bounded(
            stream,
            &mut chunk[..to_read],
            deadline,
            idle_deadline,
            shutdown,
        )? {
            ReadChunk::Eof => {
                return Err(ParseFailure::BadRequest(
                    "unexpected EOF before request body completed".to_string(),
                ));
            }
            ReadChunk::Bytes(n) => {
                idle_deadline = Instant::now() + io_step;
                body_bytes.extend_from_slice(&chunk[..n]);
            }
        }
    }

    let body = String::from_utf8(body_bytes)
        .map_err(|_| ParseFailure::BadRequest("request body is not valid UTF-8".to_string()))?;

    Ok(HttpRequest {
        method,
        path,
        version,
        headers,
        body,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn format_http_response(status: u16, reason: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         X-Content-Type-Options: nosniff\r\n\
         \r\n\
         {body}",
        body.len()
    )
}

fn write_http_response<W: Write>(
    writer: &mut W,
    status: u16,
    reason: &str,
    body: &str,
) -> Result<(), BridgeError> {
    let response = format_http_response(status, reason, body);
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

        // Missing / non-JSON Content-Type is rejected with 415.
        let no_ct = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            rpc_body.len(),
            rpc_body
        );
        assert!(send_raw_http(addr, &no_ct).starts_with("HTTP/1.1 415"));

        // A foreign browser Origin is rejected with 403.
        let foreign = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            rpc_body.len(),
            rpc_body
        );
        assert!(send_raw_http(addr, &foreign).starts_with("HTTP/1.1 403"));

        // Unsupported HTTP versions are rejected outright.
        let bad_version = "GET /health HTTP/2.0\r\nHost: localhost\r\n\r\n";
        assert!(send_raw_http(addr, bad_version).starts_with("HTTP/1.1 400"));

        // Duplicate Host headers are rejected.
        let dup_host = "GET /health HTTP/1.1\r\nHost: localhost\r\nHost: localhost\r\n\r\n";
        assert!(send_raw_http(addr, dup_host).starts_with("HTTP/1.1 400"));

        handle.shutdown().unwrap();
    }

    #[test]
    fn http_notification_returns_204_without_body() {
        let cfg = A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            ..A2aConfig::default()
        };
        let handle = A2aServer::start(cfg, Arc::new(SystemClock)).unwrap();
        let addr = handle.local_addr();

        let notification = json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "id": "x" }
        })
        .to_string();
        let req = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            notification.len(),
            notification
        );
        let resp = send_raw_http(addr, &req);
        assert!(resp.starts_with("HTTP/1.1 204 No Content"), "{resp}");
        let (head, body) = resp.split_once("\r\n\r\n").unwrap();
        assert!(body.is_empty());
        assert!(!head.contains("\"id\""));

        handle.shutdown().unwrap();
    }

    #[test]
    fn http_auth_token_is_required_when_configured() {
        let cfg = A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            auth_token: Some("s3cret-token".to_string()),
            ..A2aConfig::default()
        };
        let handle = A2aServer::start(cfg, Arc::new(SystemClock)).unwrap();
        let addr = handle.local_addr();
        let rpc_body =
            json!({"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "nope"}})
                .to_string();

        let no_auth = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            rpc_body.len(),
            rpc_body
        );
        let resp = send_raw_http(addr, &no_auth);
        assert!(resp.starts_with("HTTP/1.1 401 Unauthorized"), "{resp}");
        assert!(resp.contains("WWW-Authenticate: Bearer"));

        let good_auth = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer s3cret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            rpc_body.len(),
            rpc_body
        );
        let resp = send_raw_http(addr, &good_auth);
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        // Reached the ledger and failed on an unknown task, proving auth passed.
        assert!(resp.contains("-32001"));

        handle.shutdown().unwrap();
    }

    #[test]
    fn http_client_disconnect_does_not_leak_workers() {
        let cfg = A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            ..A2aConfig::default()
        };
        let handle = A2aServer::start(cfg, Arc::new(SystemClock)).unwrap();
        let addr = handle.local_addr();
        // Start a request, then drop the connection mid-header; shutdown must still join workers.
        for _ in 0..4 {
            let mut s = TcpStream::connect(addr).unwrap();
            let _ = s.write_all(b"GET /health HTTP/1.1\r\nHost: loc");
            drop(s);
        }
        handle.shutdown().unwrap();
    }

    #[test]
    fn http_rejects_duplicate_length_origin_and_bad_host_port() {
        let cfg = A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            ..A2aConfig::default()
        };
        let handle = A2aServer::start(cfg, Arc::new(SystemClock)).unwrap();
        let addr = handle.local_addr();
        let rpc_body =
            json!({"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "x"}})
                .to_string();

        // P2-03: duplicate Content-Length is rejected even when both values are identical.
        let dup_len = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}\r\nContent-Length: {n}\r\n\r\n{rpc_body}",
            n = rpc_body.len()
        );
        assert!(
            send_raw_http(addr, &dup_len).starts_with("HTTP/1.1 400"),
            "identical duplicate Content-Length must be rejected"
        );

        // P2-05: duplicate Origin and duplicate Content-Type are rejected.
        let dup_origin = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost\r\nOrigin: http://localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            rpc_body.len(),
            rpc_body
        );
        assert!(send_raw_http(addr, &dup_origin).starts_with("HTTP/1.1 400"));

        let dup_ct = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            rpc_body.len(),
            rpc_body
        );
        assert!(send_raw_http(addr, &dup_ct).starts_with("HTTP/1.1 400"));

        // P2-05: an Origin with a path/query/fragment is never a bare origin.
        for origin in [
            "http://localhost/evil",
            "http://localhost?x=1",
            "http://localhost#frag",
        ] {
            let req = format!(
                "POST / HTTP/1.1\r\nHost: localhost\r\nOrigin: {origin}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                rpc_body.len(),
                rpc_body
            );
            assert!(
                send_raw_http(addr, &req).starts_with("HTTP/1.1 403"),
                "origin must be rejected: {origin}"
            );
        }

        // P2-05: invalid Host ports (empty / signed / non-digit / overflow) are rejected.
        for host in [
            "localhost:",
            "localhost:+8787",
            "localhost:abc",
            "localhost:99999999",
        ] {
            let req = format!(
                "POST / HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                rpc_body.len(),
                rpc_body
            );
            assert!(
                send_raw_http(addr, &req).starts_with("HTTP/1.1 403"),
                "invalid host port must be rejected: {host}"
            );
        }

        let plus_len = format!(
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: +{}\r\n\r\n{rpc_body}",
            rpc_body.len(),
        );
        assert!(send_raw_http(addr, &plus_len).starts_with("HTTP/1.1 400"));

        handle.shutdown().unwrap();
    }

    #[test]
    fn http_invalid_id_less_payload_is_not_a_silent_notification() {
        let cfg = A2aConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            ..A2aConfig::default()
        };
        let handle = A2aServer::start(cfg, Arc::new(SystemClock)).unwrap();
        let addr = handle.local_addr();

        // Missing `jsonrpc` but no `id`: must be a -32600 body, not a 204.
        for payload in [
            r#"{"method":"tasks/get","params":{"id":"x"}}"#,
            r#"{"jsonrpc":"1.0","method":"tasks/get","params":{"id":"x"}}"#,
            r#"{"jsonrpc":"2.0"}"#,
        ] {
            let req = format!(
                "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                payload.len(),
                payload
            );
            let resp = send_raw_http(addr, &req);
            assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
            assert!(resp.contains("-32600"), "{resp}");
        }

        handle.shutdown().unwrap();
    }

    #[test]
    fn non_loopback_bind_requires_explicit_opt_in_and_auth_token() {
        let clock: Arc<dyn Clock> = Arc::new(SystemClock);

        // Non-loopback bind without the opt-in is refused by the library API.
        let err = A2aServer::start(
            A2aConfig {
                bind_addr: "0.0.0.0:0".to_string(),
                ..A2aConfig::default()
            },
            Arc::clone(&clock),
        )
        .err()
        .expect("non-loopback bind must be refused");
        assert!(matches!(err, BridgeError::InvalidInput(_)), "{err:?}");

        // Opt-in without an auth token is refused.
        let err = A2aServer::start(
            A2aConfig {
                bind_addr: "0.0.0.0:0".to_string(),
                allow_non_loopback: true,
                ..A2aConfig::default()
            },
            Arc::clone(&clock),
        )
        .err()
        .expect("non-loopback bind without auth token must be refused");
        assert!(matches!(err, BridgeError::InvalidInput(_)), "{err:?}");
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

    #[test]
    fn partial_startup_failure_joins_accept_thread_and_releases_listener() {
        let probe = TcpListener::bind("127.0.0.1:0").expect("bind probe port");
        let addr = probe.local_addr().unwrap();
        drop(probe);

        let cfg = A2aConfig {
            bind_addr: addr.to_string(),
            idle_timeout: Some(Duration::from_secs(5)),
            ..A2aConfig::default()
        };
        let err = A2aServer::start_with_spawner_internal(
            cfg,
            Arc::new(SystemClock),
            |name, task| {
                if name == "a2a-idle-watch" {
                    Err(std::io::Error::other("injected idle thread spawn failure"))
                } else {
                    thread::Builder::new().name(name.to_string()).spawn(task)
                }
            },
            WORKER_DRAIN_GRACE,
            None,
            None,
            None,
        )
        .err()
        .expect("idle-watch thread failure must abort server start");
        assert!(matches!(err, BridgeError::Io(_)), "{err:?}");

        // Listener ownership was rolled back and dropped before returning `Err`, so re-binding passes.
        let rebound = TcpListener::bind(addr)
            .expect("listener port must be released after partial startup rollback");
        drop(rebound);
    }

    #[test]
    fn partial_startup_failure_drains_accepted_worker_and_releases_listener() {
        use std::sync::Condvar;

        let probe = TcpListener::bind("127.0.0.1:0").expect("bind probe port");
        let addr = probe.local_addr().unwrap();
        drop(probe);

        let cfg = A2aConfig {
            bind_addr: addr.to_string(),
            read_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(5),
            idle_timeout: Some(Duration::from_secs(5)),
            ..A2aConfig::default()
        };

        let reg_gate = Arc::new((Mutex::new(0usize), Condvar::new()));
        let reg_hook: Arc<dyn Fn() + Send + Sync> = {
            let reg_gate = Arc::clone(&reg_gate);
            Arc::new(move || {
                let (lock, cv) = &*reg_gate;
                let mut g = lock.lock().unwrap();
                *g += 1;
                cv.notify_all();
            })
        };

        let mut captured_state: Option<Arc<SharedState>> = None;
        let mut stalled_client: Option<TcpStream> = None;
        let mut rollback_started_at: Option<Instant> = None;
        let err = A2aServer::start_with_spawner_internal(
            cfg,
            Arc::new(SystemClock),
            |name, task| {
                if name == "a2a-idle-watch" {
                    // Verify accept_loop is already alive and serving connections, then leave an
                    // active incomplete-header connection mid-flight while failing startup (`P2-01`).
                    let mut ok_stream = TcpStream::connect(addr).expect("connect probe");
                    ok_stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .unwrap();
                    ok_stream
                        .write_all(
                            b"GET /.well-known/agent.json HTTP/1.1\r\nHost: localhost\r\n\r\n",
                        )
                        .unwrap();
                    let mut ok_buf = [0u8; 256];
                    let n = ok_stream.read(&mut ok_buf).unwrap();
                    assert!(
                        String::from_utf8_lossy(&ok_buf[..n]).starts_with("HTTP/1.1 200 OK"),
                        "accept thread should be live before idle-watch failure"
                    );

                    let mut pending = TcpStream::connect(addr).expect("connect in-flight worker");
                    pending
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .unwrap();
                    pending.write_all(b"POST / HTTP/1.1\r\nHost: loc").unwrap();

                    // Wait deterministically until accept_loop registers the 2nd worker slot (`pending`).
                    let (lock, cv) = &*reg_gate;
                    let (guard, wait_res) = cv
                        .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(2), |c| {
                            *c < 2
                        })
                        .unwrap();
                    assert!(!wait_res.timed_out(), "accept_loop never registered worker");
                    drop(guard);
                    stalled_client = Some(pending);

                    rollback_started_at = Some(Instant::now());
                    Err(std::io::Error::other("injected idle thread spawn failure"))
                } else {
                    thread::Builder::new().name(name.to_string()).spawn(task)
                }
            },
            WORKER_DRAIN_GRACE,
            None,
            Some(reg_hook),
            Some(&mut captured_state),
        )
        .err()
        .expect("idle-watch thread failure must abort server start");
        let rollback_elapsed = rollback_started_at
            .expect("rollback start recorded")
            .elapsed();
        assert!(matches!(err, BridgeError::Io(_)), "{err:?}");
        assert!(
            rollback_elapsed < Duration::from_secs(2),
            "rollback exceeded bound without waiting out 5s timeout: {rollback_elapsed:?}"
        );
        let state = captured_state.expect("shared state captured");
        assert!(
            state.workers.lock().unwrap().is_empty(),
            "all worker slots must be drained during rollback"
        );
        assert_eq!(
            state.active_connections.load(Ordering::Acquire),
            0,
            "all connection permits must be released after rollback"
        );

        // The stalled worker socket was proactively shut down during rollback; TimedOut/WouldBlock
        // MUST fail so a stuck socket cannot false-pass (`TEST-01`).
        let mut client = stalled_client.expect("stalled client opened");
        let mut buf = [0u8; 64];
        let read_outcome = client.read(&mut buf);
        match read_outcome {
            Ok(0) => {}
            Ok(n) => {
                let text = String::from_utf8_lossy(&buf[..n]);
                assert!(text.starts_with("HTTP/1.1 408"), "unexpected reply: {text}");
            }
            Err(e) => {
                assert!(
                    !matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock),
                    "stalled socket timed out instead of closing on rollback: {e}"
                );
            }
        }

        let rebound = TcpListener::bind(addr)
            .expect("listener port must be released after rolling back in-flight workers");
        drop(rebound);
    }

    #[test]
    fn partial_startup_failure_preserves_rollback_drain_and_accept_panic_errors() {
        use std::sync::Condvar;

        // Fault A: accept thread panics before idle-watch spawn fails -> both errors preserved (`P2-01`).
        let probe = TcpListener::bind("127.0.0.1:0").expect("bind probe port");
        let addr_a = probe.local_addr().unwrap();
        drop(probe);
        let cfg_a = A2aConfig {
            bind_addr: addr_a.to_string(),
            idle_timeout: Some(Duration::from_secs(5)),
            ..A2aConfig::default()
        };
        let panic_err = A2aServer::start_with_spawner_internal(
            cfg_a,
            Arc::new(SystemClock),
            |name, _task| {
                if name == "a2a-accept" {
                    Ok(thread::spawn(|| panic!("injected accept panic")))
                } else {
                    Err(std::io::Error::other("injected idle failure A"))
                }
            },
            Duration::from_millis(200),
            None,
            None,
            None,
        )
        .err()
        .expect("must fail");
        let msg_a = panic_err.to_string();
        assert!(msg_a.contains("injected idle failure A"), "{msg_a}");
        assert!(msg_a.contains("rollback incomplete"), "{msg_a}");
        assert!(msg_a.contains("a2a-accept thread panicked"), "{msg_a}");

        // Fault B: in-flight worker stalls past drain grace period -> rollback drain error preserved (`P2-01`).
        let probe_b = TcpListener::bind("127.0.0.1:0").expect("bind probe port B");
        let addr_b = probe_b.local_addr().unwrap();
        drop(probe_b);
        let cfg_b = A2aConfig {
            bind_addr: addr_b.to_string(),
            idle_timeout: Some(Duration::from_secs(5)),
            ..A2aConfig::default()
        };
        let worker_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release_worker = Arc::new((Mutex::new(false), Condvar::new()));
        let hook_b: BatchSampleHook = {
            let entered = Arc::clone(&worker_entered);
            let release = Arc::clone(&release_worker);
            Arc::new(move |_| {
                {
                    let (lock, cv) = &*entered;
                    *lock.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (rlock, rcv) = &*release;
                let mut g = rlock.lock().unwrap();
                while !*g {
                    g = rcv.wait(g).unwrap();
                }
            })
        };
        let mut client_handle: Option<JoinHandle<()>> = None;
        let drain_err = A2aServer::start_with_spawner_internal(
            cfg_b,
            Arc::new(SystemClock),
            |name, task| {
                if name == "a2a-idle-watch" {
                    client_handle = Some(thread::spawn(move || {
                        let body = r#"{"jsonrpc":"2.0","id":1,"method":"tasks/send","params":{"message":{"role":"user","parts":[{"kind":"data","data":{"skill":"batch_benchmark","arguments":{"samples":[{"id":"s1","draft":"a","candidate":"b","reference":"b"},{"id":"s2","draft":"a","candidate":"b","reference":"b"}]}}}]}}}"#;
                        let req = format!(
                            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        if let Ok(mut stream) = TcpStream::connect(addr_b) {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                            let _ = stream.write_all(req.as_bytes());
                            let mut buf = [0u8; 256];
                            let _ = stream.read(&mut buf);
                        }
                    }));
                    let (lock, cv) = &*worker_entered;
                    let (_entered_guard, wait_res) = cv
                        .wait_timeout_while(
                            lock.lock().unwrap(),
                            Duration::from_secs(2),
                            |entered| !*entered,
                        )
                        .unwrap();
                    assert!(!wait_res.timed_out(), "worker never reached batch hook");
                    Err(std::io::Error::other("injected idle failure B"))
                } else {
                    thread::Builder::new().name(name.to_string()).spawn(task)
                }
            },
            Duration::from_millis(40),
            Some(hook_b),
            None,
            None,
        )
        .err()
        .expect("must fail when idle-watch fails and worker misses drain grace");
        let msg_b = drain_err.to_string();
        assert!(msg_b.contains("injected idle failure B"), "{msg_b}");
        assert!(msg_b.contains("rollback incomplete"), "{msg_b}");
        assert!(
            msg_b.contains("did not exit within the drain grace period"),
            "{msg_b}"
        );
        {
            let (lock, cv) = &*release_worker;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        if let Some(ch) = client_handle {
            let _ = ch.join();
        }
    }

    #[test]
    fn accept_loop_reaping_preserves_panicked_worker_failure_for_shutdown() {
        let handle = A2aServer::start(
            A2aConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                ..A2aConfig::default()
            },
            Arc::new(SystemClock),
        )
        .unwrap();
        let addr = handle.local_addr();

        // Plant a finished panicked worker slot alongside a real connection handle, then drive one
        // normal HTTP request so `accept_loop` reaps the finished slot opportunistically (`P2-03`).
        let (sock_a, _sock_b) = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let paddr = listener.local_addr().unwrap();
            let c = TcpStream::connect(paddr).unwrap();
            let (s, _) = listener.accept().unwrap();
            (s, c)
        };
        let panic_handle = thread::spawn(|| panic!("simulated worker panic for reap test"));
        let panic_tid = panic_handle.thread().id();
        while !panic_handle.is_finished() {
            thread::sleep(Duration::from_millis(2));
        }
        {
            let mut workers = handle.state.workers.lock().unwrap();
            workers.push(WorkerSlot {
                handle: panic_handle,
                peer: addr,
                socket: sock_a,
            });
        }

        // Two sequential requests ensure `accept_loop` finished its `for slot in finished` reap
        // pass from request #1 before accepting request #2 (no race with probe #1 worker exit).
        for _ in 0..2 {
            let mut probe = TcpStream::connect(addr).unwrap();
            probe
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            probe
                .write_all(b"GET /.well-known/agent.json HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut resp = String::new();
            probe.read_to_string(&mut resp).unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        }

        // Verify BEFORE shutdown() that `accept_loop` already reaped the slot out of `workers`
        // and recorded it in `worker_panics` (`TEST-03`).
        assert!(
            !handle
                .state
                .workers
                .lock()
                .unwrap()
                .iter()
                .any(|w| w.handle.thread().id() == panic_tid),
            "panicked worker slot must be removed from active workers before shutdown"
        );
        assert_eq!(
            handle.state.worker_panics.lock().unwrap().len(),
            1,
            "panicked worker must be recorded in worker_panics before shutdown"
        );

        let err = handle
            .shutdown()
            .expect_err("shutdown must surface worker panic reaped during accept loop");
        assert!(err.to_string().contains("panicked"), "{err}");
    }

    #[test]
    fn accept_loop_reaping_caps_recorded_worker_panics_at_64() {
        let handle = A2aServer::start(
            A2aConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                ..A2aConfig::default()
            },
            Arc::new(SystemClock),
        )
        .unwrap();
        let addr = handle.local_addr();

        let overflow = 6usize;
        let total = MAX_RECORDED_WORKER_PANICS + overflow;
        let mut keepers = Vec::with_capacity(total);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let paddr = listener.local_addr().unwrap();
        for _ in 0..total {
            let c = TcpStream::connect(paddr).unwrap();
            let (s, _) = listener.accept().unwrap();
            keepers.push(c);
            let h = thread::spawn(|| panic!("cap overflow panic"));
            while !h.is_finished() {
                thread::sleep(Duration::from_millis(1));
            }
            handle.state.workers.lock().unwrap().push(WorkerSlot {
                handle: h,
                peer: addr,
                socket: s,
            });
        }

        // Two sequential requests ensure `accept_loop` finished its `for slot in finished` reap
        // pass from request #1 before accepting request #2 (no race with probe #1 worker exit).
        for _ in 0..2 {
            let mut probe = TcpStream::connect(addr).unwrap();
            probe
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            probe
                .write_all(b"GET /.well-known/agent.json HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut resp = String::new();
            probe.read_to_string(&mut resp).unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        }

        assert_eq!(
            handle.state.worker_panics.lock().unwrap().len(),
            MAX_RECORDED_WORKER_PANICS
        );
        assert_eq!(
            handle.state.dropped_worker_panics.load(Ordering::Acquire),
            overflow
        );

        let err = handle.shutdown().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("{overflow} additional worker panic(s) omitted")),
            "{msg}"
        );
        drop(keepers);
    }

    #[test]
    fn external_shutdown_flag_wakes_nonblocking_accept_for_wait() {
        let handle = A2aServer::start(
            A2aConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                ..A2aConfig::default()
            },
            Arc::new(SystemClock),
        )
        .unwrap();
        let flag = handle.shutdown_flag();
        thread::sleep(Duration::from_millis(25));

        let waiter = thread::spawn(move || handle.wait());
        flag.store(true, Ordering::Release);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !waiter.is_finished() {
            assert!(
                Instant::now() < deadline,
                "handle.wait() wedged after external shutdown_flag().store(true)"
            );
            thread::sleep(Duration::from_millis(5));
        }
        waiter.join().expect("wait thread").unwrap();
    }
}
