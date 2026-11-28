//! Protocol 1: Standard MCP (Model Context Protocol) JSON-RPC 2.0 stdio server.
//!
//! Supports standard newline-delimited JSON-RPC 2.0 (NDJSON) as well as optional
//! `Content-Length` framed messages, with bounded frame reading and an explicit
//! `Uninitialized -> Initializing -> Ready -> Closed` session state machine.

use std::io::{BufRead, Write};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::BridgeError;
use crate::tools::{execute_tool, tool_definitions};

/// Default per-message frame limit (4 MiB) to bound memory on untrusted stdio streams.
pub const DEFAULT_MAX_MCP_MESSAGE_BYTES: usize = 4 * 1024 * 1024;

/// Supported MCP protocol versions (newest first).
pub const SUPPORTED_MCP_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
pub const DEFAULT_MCP_VERSION: &str = "2025-03-26";

/// Explicit MCP stdio session lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpSessionState {
    Uninitialized,
    Initializing,
    Ready,
    Closed,
}

/// Wire framing detected on the stdio stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramingMode {
    Ndjson,
    ContentLength,
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcErrorBody>,
}

#[derive(Debug, Serialize)]
struct JsonRpcErrorBody {
    code: i32,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

/// Pure, I/O-free MCP JSON-RPC 2.0 session state machine.
#[derive(Debug)]
pub struct McpSession {
    state: McpSessionState,
    negotiated_version: &'static str,
}

impl Default for McpSession {
    fn default() -> Self {
        Self::new()
    }
}

impl McpSession {
    pub fn new() -> Self {
        Self {
            state: McpSessionState::Uninitialized,
            negotiated_version: DEFAULT_MCP_VERSION,
        }
    }

    pub fn state(&self) -> McpSessionState {
        self.state
    }

    pub fn mark_closed(&mut self) {
        self.state = McpSessionState::Closed;
    }

    /// Handles a single raw JSON-RPC 2.0 payload.
    /// Returns `Ok(Some(json))` for requests and `Ok(None)` for notifications.
    pub fn handle_message(&mut self, raw: &str) -> Option<String> {
        let req: JsonRpcRequest = match serde_json::from_str(raw) {
            Ok(r) => r,
            Err(err) => {
                return Some(serialize_error(
                    Value::Null,
                    -32700,
                    format!("parse error: {err}"),
                    None,
                ));
            }
        };

        if req.jsonrpc != "2.0" {
            let id = req.id.unwrap_or(Value::Null);
            return Some(serialize_error(
                id,
                -32600,
                format!("unsupported jsonrpc version: {}", req.jsonrpc),
                None,
            ));
        }

        // Notifications have no `id` field and MUST NOT receive a JSON-RPC response.
        let Some(id) = req.id else {
            self.handle_notification(&req.method);
            return None;
        };

        let response = match req.method.as_str() {
            "initialize" => self.handle_initialize(id, &req.params),
            "ping" => serialize_result(id, json!({})),
            "tools/list" => self.handle_tools_list(id),
            "tools/call" => self.handle_tools_call(id, &req.params),
            other => serialize_error(id, -32601, format!("method not found: {other}"), None),
        };
        Some(response)
    }

    fn handle_notification(&mut self, method: &str) {
        match method {
            "notifications/initialized" => {
                if self.state == McpSessionState::Initializing {
                    self.state = McpSessionState::Ready;
                }
            }
            "notifications/cancelled" => {}
            _ => {}
        }
    }

    fn handle_initialize(&mut self, id: Value, params: &Value) -> String {
        if self.state != McpSessionState::Uninitialized {
            return serialize_error(
                id,
                -32600,
                "initialize may only be called once on an uninitialized session".to_string(),
                None,
            );
        }

        let requested = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_MCP_VERSION);
        self.negotiated_version = SUPPORTED_MCP_VERSIONS
            .iter()
            .copied()
            .find(|&v| v == requested)
            .unwrap_or(DEFAULT_MCP_VERSION);
        self.state = McpSessionState::Initializing;

        serialize_result(
            id,
            json!({
                "protocolVersion": self.negotiated_version,
                "capabilities": {
                    "tools": {
                        "listChanged": false
                    }
                },
                "serverInfo": {
                    "name": "mcp-a2a-bridge",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
        )
    }

    fn handle_tools_list(&self, id: Value) -> String {
        if matches!(
            self.state,
            McpSessionState::Uninitialized | McpSessionState::Closed
        ) {
            return serialize_error(
                id,
                -32600,
                "server not initialized: send initialize first".to_string(),
                None,
            );
        }

        let tools: Vec<Value> = tool_definitions()
            .into_iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": t.input_schema
                })
            })
            .collect();

        serialize_result(id, json!({ "tools": tools }))
    }

    fn handle_tools_call(&self, id: Value, params: &Value) -> String {
        if matches!(
            self.state,
            McpSessionState::Uninitialized | McpSessionState::Closed
        ) {
            return serialize_error(
                id,
                -32600,
                "server not initialized: send initialize first".to_string(),
                None,
            );
        }

        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return serialize_error(
                id,
                -32602,
                "missing required string field: params.name".to_string(),
                None,
            );
        };
        let arguments = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        match execute_tool(name, arguments) {
            Ok(result_value) => {
                let text = serde_json::to_string(&result_value).unwrap_or_else(|_| "{}".into());
                serialize_result(
                    id,
                    json!({
                        "content": [
                            {
                                "type": "text",
                                "text": text
                            }
                        ],
                        "structuredContent": result_value,
                        "isError": false
                    }),
                )
            }
            Err(err) => {
                // Unknown tools or invalid parameter types return JSON-RPC -32602;
                // oversize payloads return -32003.
                serialize_error(id, err.jsonrpc_code(), err.to_string(), None)
            }
        }
    }
}

fn serialize_result(id: Value, result: Value) -> String {
    let resp = JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: Some(result),
        error: None,
    };
    serde_json::to_string(&resp).unwrap_or_else(|_| {
        r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"serialization failure"}}"#
            .to_string()
    })
}

fn serialize_error(id: Value, code: i32, message: String, data: Option<Value>) -> String {
    let resp = JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: None,
        error: Some(JsonRpcErrorBody {
            code,
            message,
            data,
        }),
    };
    serde_json::to_string(&resp).unwrap_or_else(|_| {
        r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"serialization failure"}}"#
            .to_string()
    })
}

/// Runs the MCP JSON-RPC 2.0 server loop over arbitrary buffered reader/writer streams.
/// Exits cleanly with `Ok(())` when `reader` reaches EOF.
pub fn serve_stdio<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    max_message_bytes: usize,
) -> Result<McpSessionState, BridgeError> {
    let mut session = McpSession::new();
    let max_bytes = max_message_bytes.max(1024);

    loop {
        match read_next_frame(&mut reader, max_bytes)? {
            None => {
                session.mark_closed();
                return Ok(session.state());
            }
            Some((framing, payload)) => {
                if let Some(reply) = session.handle_message(&payload) {
                    write_frame(&mut writer, framing, &reply)?;
                }
            }
        }
    }
}

fn read_next_frame<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<(FramingMode, String)>, BridgeError> {
    loop {
        let Some(line) = read_bounded_line(reader, max_bytes)? else {
            return Ok(None);
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Support optional Content-Length LSP-style framing in addition to standard MCP NDJSON.
        if let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "content-length:") {
            let len: usize = rest.trim().parse().map_err(|_| {
                BridgeError::Protocol(format!("invalid Content-Length header: {trimmed}"))
            })?;
            if len > max_bytes {
                return Err(BridgeError::PayloadTooLarge {
                    limit: max_bytes,
                    actual: len,
                });
            }
            // Drain remaining header lines until empty line.
            loop {
                let Some(hdr) = read_bounded_line(reader, 16 * 1024)? else {
                    return Err(BridgeError::Protocol(
                        "unexpected EOF while reading MCP headers".to_string(),
                    ));
                };
                if hdr.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0u8; len];
            reader.read_exact(&mut body)?;
            let text = String::from_utf8(body)
                .map_err(|e| BridgeError::InvalidJson(format!("non-UTF-8 payload: {e}")))?;
            return Ok(Some((FramingMode::ContentLength, text)));
        }

        return Ok(Some((FramingMode::Ndjson, trimmed.to_string())));
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>, BridgeError> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len().saturating_add(take) > max_bytes {
                return Err(BridgeError::PayloadTooLarge {
                    limit: max_bytes,
                    actual: buf.len().saturating_add(take),
                });
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        } else {
            let len = available.len();
            if buf.len().saturating_add(len) > max_bytes {
                return Err(BridgeError::PayloadTooLarge {
                    limit: max_bytes,
                    actual: buf.len().saturating_add(len),
                });
            }
            buf.extend_from_slice(available);
            reader.consume(len);
        }
    }
    let line = String::from_utf8(buf)
        .map_err(|e| BridgeError::InvalidJson(format!("invalid UTF-8 line: {e}")))?;
    Ok(Some(line))
}

fn write_frame<W: Write>(
    writer: &mut W,
    framing: FramingMode,
    payload: &str,
) -> Result<(), BridgeError> {
    match framing {
        FramingMode::Ndjson => {
            writer.write_all(payload.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        FramingMode::ContentLength => {
            let header = format!("Content-Length: {}\r\n\r\n", payload.len());
            writer.write_all(header.as_bytes())?;
            writer.write_all(payload.as_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        s.get(prefix.len()..)
    } else {
        None
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn mcp_lifecycle_initialize_list_call_and_eof_close() {
        let input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test","version":"0.1"}}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"diff_words","arguments":{"base":"갈래로나누었다.","edited":"갈래로 나누었다."}}}"#,
        ]
        .join("\n")
            + "\n";

        let mut output = Vec::new();
        let final_state = serve_stdio(
            Cursor::new(input.as_bytes()),
            &mut output,
            DEFAULT_MAX_MCP_MESSAGE_BYTES,
        )
        .unwrap();
        assert_eq!(final_state, McpSessionState::Closed);

        let lines: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        // Notification must not produce a reply: 4 responses for 5 messages.
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(lines[1]["id"], 2);
        assert_eq!(lines[1]["result"], json!({}));
        assert_eq!(lines[2]["result"]["tools"].as_array().unwrap().len(), 3);
        assert_eq!(lines[3]["result"]["isError"], false);
        assert_eq!(
            lines[3]["result"]["structuredContent"]["summary"]["spacing_only"],
            1
        );
    }

    #[test]
    fn rejects_tools_list_before_initialize_and_handles_content_length_framing() {
        let msg = r#"{"jsonrpc":"2.0","id":9,"method":"tools/list"}"#;
        let framed = format!("Content-Length: {}\r\n\r\n{}", msg.len(), msg);
        let mut out = Vec::new();
        serve_stdio(
            Cursor::new(framed.as_bytes()),
            &mut out,
            DEFAULT_MAX_MCP_MESSAGE_BYTES,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("Content-Length: "));
        let body = text.split("\r\n\r\n").nth(1).unwrap();
        let val: Value = serde_json::from_str(body).unwrap();
        assert_eq!(val["error"]["code"], -32600);
    }

    #[test]
    fn enforces_max_message_bytes_limit() {
        let huge = "a".repeat(2048) + "\n";
        let mut out = Vec::new();
        let err = serve_stdio(Cursor::new(huge.as_bytes()), &mut out, 1024).unwrap_err();
        assert!(matches!(err, BridgeError::PayloadTooLarge { .. }));
    }
}
