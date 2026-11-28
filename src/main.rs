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
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bind" => {
                cfg.bind_addr = next_value(&mut args, "--bind")?;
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
                     [--max-connections 32] [--idle-timeout-secs SECS]"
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
           mcp-a2a-bridge a2a [--bind 127.0.0.1:8787] [--public-url URL] [--max-tasks 1024] [--timeout-ms 5000] [--idle-timeout-secs SECS]\n\
           mcp-a2a-bridge bench [--corpus PATH] [--iterations 200] [--json]\n",
        env!("CARGO_PKG_VERSION")
    );
}
