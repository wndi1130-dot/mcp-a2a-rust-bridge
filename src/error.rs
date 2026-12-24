//! Structured error types with JSON-RPC 2.0 and HTTP status code mappings.

use std::fmt;

/// Unified error type returned by core, MCP, and A2A components.
#[derive(Debug)]
pub enum BridgeError {
    InvalidInput(String),
    InvalidJson(String),
    PayloadTooLarge {
        limit: usize,
        actual: usize,
    },
    MethodNotFound(String),
    TaskNotFound(String),
    InvalidStateTransition {
        from: String,
        to: String,
    },
    /// A transition was attempted with a stale execution generation (e.g. an older
    /// worker thread completing after the task was restarted).
    StaleGeneration {
        expected: u64,
        actual: u64,
    },
    /// A task capability check failed (owner ID or bearer token mismatch).
    Unauthorized(String),
    /// Cooperative cancellation requested by the caller.
    Canceled(String),
    Protocol(String),
    HttpParse(String),
    Timeout(String),
    Io(std::io::Error),
}

impl BridgeError {
    /// Standard JSON-RPC 2.0 error code for this error variant.
    pub fn jsonrpc_code(&self) -> i32 {
        match self {
            Self::InvalidJson(_) => -32700,
            Self::Protocol(_) | Self::HttpParse(_) => -32600,
            Self::MethodNotFound(_) => -32601,
            Self::InvalidInput(_) => -32602,
            Self::TaskNotFound(_) => -32001,
            Self::InvalidStateTransition { .. } => -32002,
            Self::PayloadTooLarge { .. } => -32003,
            Self::Timeout(_) => -32004,
            Self::Canceled(_) => -32005,
            Self::StaleGeneration { .. } => -32006,
            Self::Unauthorized(_) => -32007,
            Self::Io(_) => -32603,
        }
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::InvalidJson(msg) => write!(f, "invalid JSON: {msg}"),
            Self::PayloadTooLarge { limit, actual } => {
                write!(
                    f,
                    "payload too large: {actual} bytes exceeds limit of {limit} bytes"
                )
            }
            Self::MethodNotFound(method) => write!(f, "method not found: {method}"),
            Self::TaskNotFound(id) => write!(f, "task not found: {id}"),
            Self::InvalidStateTransition { from, to } => {
                write!(f, "invalid task state transition: {from} -> {to}")
            }
            Self::StaleGeneration { expected, actual } => write!(
                f,
                "stale execution generation: expected {expected}, task is at {actual}"
            ),
            Self::Unauthorized(msg) => write!(f, "unauthorized: {msg}"),
            Self::Canceled(msg) => write!(f, "canceled: {msg}"),
            Self::Protocol(msg) => write!(f, "protocol error: {msg}"),
            Self::HttpParse(msg) => write!(f, "HTTP parse error: {msg}"),
            Self::Timeout(msg) => write!(f, "timeout: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for BridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for BridgeError {
    fn from(err: std::io::Error) -> Self {
        if matches!(
            err.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        ) {
            Self::Timeout(err.to_string())
        } else {
            Self::Io(err)
        }
    }
}

impl From<serde_json::Error> for BridgeError {
    fn from(err: serde_json::Error) -> Self {
        Self::InvalidJson(err.to_string())
    }
}
