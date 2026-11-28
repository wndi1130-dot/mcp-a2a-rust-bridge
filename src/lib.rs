//! Dual-protocol Rust bridge for multilingual word-boundary diff and LLM edit evaluation.
//!
//! Exposes a single deterministic Rust core over two industry-standard agent protocols:
//! - **MCP (Model Context Protocol)**: JSON-RPC 2.0 over stdio (`mcp` subcommand)
//! - **Google A2A (Agent2Agent)**: HTTP/1.1 + `/.well-known/agent.json` + JSON-RPC 2.0 task ledger (`a2a` subcommand)
//!
//! Design invariants:
//! - `#![forbid(unsafe_code)]` across the entire crate.
//! - No `unwrap`, `expect`, or `panic` on library or runtime paths.
//! - Zero external async/HTTP dependencies: pure `std::net::TcpListener` with strict timeouts,
//!   bounded request/message sizes, bounded concurrent connections, and bounded in-memory task ledger.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub mod a2a;
pub mod bench;
pub mod clock;
pub mod core;
pub mod error;
pub mod mcp;
pub mod tools;
