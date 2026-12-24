//! CLI entrypoint for `mcp-a2a-bridge`.
//!
//! Subcommands:
//! - `mcp`: Run standard MCP JSON-RPC 2.0 server over stdin/stdout.
//! - `a2a`: Run standard Google A2A HTTP/1.1 server (`/.well-known/agent.json`, `/`, `/health`).
//! - `bench`: Run reproducible Rust core micro-benchmark over multilingual edit-eval corpus.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::io::{self, BufReader, BufWriter};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use mcp_a2a_bridge::a2a::{A2aConfig, A2aServer};
use mcp_a2a_bridge::bench::{default_corpus, run_core_benchmark, CorpusEntry};
use mcp_a2a_bridge::clock::SystemClock;
use mcp_a2a_bridge::error::BridgeError;
use mcp_a2a_bridge::mcp::{serve_stdio, DEFAULT_MAX_MCP_MESSAGE_BYTES};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), BridgeError> {
    let mut args = std::env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_usage();
        return Ok(());
    };

    match cmd.as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("mcp-a2a-bridge {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "mcp" => run_mcp(args),
        "a2a" => run_a2a(args),
        "bench" => run_bench(args),
        other => Err(BridgeError::InvalidInput(format!(
            "unknown subcommand '{other}' (expected: mcp, a2a, bench)"
        ))),
    }
}

fn run_mcp(mut args: impl Iterator<Item = String>) -> Result<(), BridgeError> {
    let mut max_bytes = DEFAULT_MAX_MCP_MESSAGE_BYTES;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--max-message-bytes" => {
                let raw = next_value(&mut args, "--max-message-bytes")?;
                max_bytes = parse_usize(&raw, "--max-message-bytes")?;
            }
            "-h" | "--help" => {
                println!("Usage: mcp-a2a-bridge mcp [--max-message-bytes BYTES]");
                return Ok(());
            }
            other => {
                return Err(BridgeError::InvalidInput(format!(
                    "unknown mcp flag: {other}"
                )));
            }
        }
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let writer = BufWriter::new(stdout.lock());
    let _final_state = serve_stdio(reader, writer, max_bytes)?;
    Ok(())
}

fn run_a2a(mut args: impl Iterator<Item = String>) -> Result<(), BridgeError> {
    let mut cfg = A2aConfig::default();
    let mut allow_nonlocal = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bind" => {
                cfg.bind_addr = next_value(&mut args, "--bind")?;
            }
            "--auth-token" => {
                let token = next_value(&mut args, "--auth-token")?;
                if token.trim().is_empty() {
                    return Err(BridgeError::InvalidInput(
                        "--auth-token must not be empty".to_string(),
                    ));
                }
                cfg.auth_token = Some(token);
            }
            "--allow-nonlocal" => {
                allow_nonlocal = true;
            }
            "--allow-host" => {
                cfg.allowed_hosts
                    .push(next_value(&mut args, "--allow-host")?);
            }
            "--public-url" => {
                cfg.public_url = Some(next_value(&mut args, "--public-url")?);
            }
            "--max-tasks" => {
                let raw = next_value(&mut args, "--max-tasks")?;
                cfg.max_tasks = parse_usize(&raw, "--max-tasks")?;
            }
            "--timeout-ms" => {
                let raw = next_value(&mut args, "--timeout-ms")?;
                let ms = parse_u64(&raw, "--timeout-ms")?;
                cfg.read_timeout = Duration::from_millis(ms);
                cfg.write_timeout = Duration::from_millis(ms);
                cfg.request_timeout = Duration::from_millis(ms);
            }
            "--max-body-bytes" => {
                let raw = next_value(&mut args, "--max-body-bytes")?;
                cfg.max_body_bytes = parse_usize(&raw, "--max-body-bytes")?;
            }
            "--max-connections" => {
                let raw = next_value(&mut args, "--max-connections")?;
                cfg.max_concurrent_connections = parse_usize(&raw, "--max-connections")?;
            }
            "--idle-timeout-secs" => {
                let raw = next_value(&mut args, "--idle-timeout-secs")?;
                let secs = parse_u64(&raw, "--idle-timeout-secs")?;
                cfg.idle_timeout = Some(Duration::from_secs(secs));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: mcp-a2a-bridge a2a [--bind 127.0.0.1:8787] [--public-url URL] \
                     [--max-tasks 1024] [--timeout-ms 5000] [--max-body-bytes 2097152] \
                     [--max-connections 32] [--idle-timeout-secs SECS] \
                     [--auth-token TOKEN] [--allow-nonlocal] [--allow-host HOST]"
                );
                return Ok(());
            }
            other => {
                return Err(BridgeError::InvalidInput(format!(
                    "unknown a2a flag: {other}"
                )));
            }
        }
    }

    // P1-03: a non-loopback bind exposes the server to the network and MUST be an explicit,
    // authenticated opt-in.
    if !is_loopback_bind(&cfg.bind_addr) {
        if !allow_nonlocal {
            return Err(BridgeError::InvalidInput(format!(
                "refusing to bind non-loopback address '{}' without --allow-nonlocal",
                cfg.bind_addr
            )));
        }
        if cfg.auth_token.is_none() {
            return Err(BridgeError::InvalidInput(
                "non-loopback --bind requires --auth-token to be configured".to_string(),
            ));
        }
    }
    // P1-03: the same guard is enforced inside `A2aServer::start`; carry the explicit CLI opt-in
    // into the config so the library-level policy is satisfied only by an intentional request.
    cfg.allow_non_loopback = allow_nonlocal;

    let handle = A2aServer::start(cfg, Arc::new(SystemClock))?;
    // Machine-readable readiness line on stderr so callers using `--bind 127.0.0.1:0`
    // can discover the assigned ephemeral port without polling.
    eprintln!("LISTENING {}", handle.base_url());
    handle.wait()?;
    Ok(())
}

fn run_bench(mut args: impl Iterator<Item = String>) -> Result<(), BridgeError> {
    let mut corpus_path: Option<String> = None;
    let mut iterations: usize = 200;
    let mut as_json = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--corpus" => {
                corpus_path = Some(next_value(&mut args, "--corpus")?);
            }
            "--iterations" => {
                let raw = next_value(&mut args, "--iterations")?;
                iterations = parse_usize(&raw, "--iterations")?;
            }
            "--json" => {
                as_json = true;
            }
            "-h" | "--help" => {
                println!("Usage: mcp-a2a-bridge bench [--corpus PATH] [--iterations 200] [--json]");
                return Ok(());
            }
            other => {
                return Err(BridgeError::InvalidInput(format!(
                    "unknown bench flag: {other}"
                )));
            }
        }
    }

    let corpus: Vec<CorpusEntry> = match corpus_path {
        Some(path) => {
            let content = fs::read_to_string(&path)?;
            serde_json::from_str(&content)?
        }
        None => default_corpus(),
    };

    let report = run_core_benchmark(&corpus, iterations)?;
    if as_json {
        let json_out = serde_json::to_string_pretty(&report)?;
        println!("{json_out}");
    } else {
        println!(
            "mcp-a2a-bridge bench v{} (iterations={})",
            report.version, report.iterations
        );
        for t in &report.tiers {
            println!(
                "  [{:>6} | {:>5} | {:>4} chars] diff: {:>9.1} ops/s (p50 {:>6.1}us, p95 {:>6.1}us) | eval: {:>9.1} ops/s (p50 {:>6.1}us, p95 {:>6.1}us) | rt_ok={}",
                t.tier,
                t.language,
                t.draft_chars,
                t.diff_ops_per_sec,
                t.diff_p50_us,
                t.diff_p95_us,
                t.eval_ops_per_sec,
                t.eval_p50_us,
                t.eval_p95_us,
                t.roundtrip_ok
            );
        }
    }
    Ok(())
}

/// True when `bind_addr` names a loopback-only address (`127.0.0.0/8`, `::1`, `localhost`).
///
/// A bare port (`:8787`) binds all interfaces and is therefore *not* loopback.
fn is_loopback_bind(bind_addr: &str) -> bool {
    let addr = bind_addr.trim();
    if let Ok(socket) = addr.parse::<std::net::SocketAddr>() {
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
    if host.is_empty() {
        return false;
    }
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, BridgeError> {
    args.next()
        .ok_or_else(|| BridgeError::InvalidInput(format!("missing value for {flag}")))
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize, BridgeError> {
    raw.parse()
        .map_err(|_| BridgeError::InvalidInput(format!("invalid integer for {flag}: {raw}")))
}

fn parse_u64(raw: &str, flag: &str) -> Result<u64, BridgeError> {
    raw.parse()
        .map_err(|_| BridgeError::InvalidInput(format!("invalid integer for {flag}: {raw}")))
}

fn print_usage() {
    println!(
        "mcp-a2a-bridge {} — Dual-protocol Rust bridge (MCP stdio + Google A2A HTTP)\n\n\
         USAGE:\n\
           mcp-a2a-bridge mcp [--max-message-bytes BYTES]\n\
           mcp-a2a-bridge a2a [--bind 127.0.0.1:8787] [--public-url URL] [--max-tasks 1024] [--timeout-ms 5000] [--idle-timeout-secs SECS] [--auth-token TOKEN] [--allow-nonlocal] [--allow-host HOST]\n\
           mcp-a2a-bridge bench [--corpus PATH] [--iterations 200] [--json]\n",
        env!("CARGO_PKG_VERSION")
    );
}
