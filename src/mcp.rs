//! Protocol 1: Standard MCP (Model Context Protocol) JSON-RPC 2.0 stdio server.
//!
//! Supports standard newline-delimited JSON-RPC 2.0 (NDJSON) as well as optional
//! `Content-Length` framed messages, with bounded frame reading and an explicit
//! `Uninitialized -> Initializing -> Ready -> Closed` session state machine.

use std::io::{BufRead, Write};
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};

use crate::core::{Deadline, RunLimits};
use crate::error::BridgeError;
use crate::tools::{execute_tool_with_limits, tool_definitions};

/// Default per-message frame limit (4 MiB) to bound memory on untrusted stdio streams.
pub const DEFAULT_MAX_MCP_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
/// Bounded execution deadline enforced on synchronous MCP `tools/call` invocations.
pub const DEFAULT_MCP_TOOL_TIMEOUT: Duration = Duration::from_secs(30);
/// Cumulative limit on Content-Length framing headers (64 KiB).
pub const MAX_FRAMING_HEADER_BYTES: usize = 64 * 1024;
/// Maximum number of Content-Length framing header lines.
pub const MAX_FRAMING_HEADER_LINES: usize = 64;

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

/// JSON-RPC `-32602`-adjacent code used for calls made in the wrong session state.
const ERROR_INVALID_STATE: i32 = -32002;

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
    /// Returns `Some(json)` for requests and `None` for notifications.
    pub fn handle_message(&mut self, raw: &str) -> Option<String> {
        // P2-02: JSON syntax errors are `-32700`; structurally valid JSON that is not a valid
        // JSON-RPC 2.0 request is `-32600`.
        let parsed: Value = match serde_json::from_str(raw) {
            Ok(v) => v,
            Err(err) => {
                return Some(serialize_error(
                    Value::Null,
                    -32700,
                    format!("parse error: {err}"),
                    None,
                ));
            }
        };

        let Some(obj) = parsed.as_object() else {
            return Some(serialize_error(
                Value::Null,
                -32600,
                "invalid request: expected a JSON object".to_string(),
                None,
            ));
        };

        // `id` must be a string or number when present; arrays/objects are invalid requests.
        let id_present = obj.contains_key("id");
        let id = obj.get("id").cloned().unwrap_or(Value::Null);
        if id_present && !(id.is_string() || id.is_number()) {
            return Some(serialize_error(
                Value::Null,
                -32600,
                "invalid request id: must be a string or number".to_string(),
                None,
            ));
        }

        let Some(version) = obj.get("jsonrpc").and_then(Value::as_str) else {
            return Some(serialize_error(
                id,
                -32600,
                "missing required string field: jsonrpc".to_string(),
                None,
            ));
        };
        if version != "2.0" {
            return Some(serialize_error(
                id,
                -32600,
                format!("unsupported jsonrpc version: {version}"),
                None,
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(serialize_error(
                id,
                -32600,
                "missing required string field: method".to_string(),
                None,
            ));
        };
        let method = method.to_string();
        let params = match obj.get("params") {
            None => json!({}),
            Some(p) if p.is_object() => p.clone(),
            Some(_) => {
                if !id_present {
                    return Some(serialize_error(
                        Value::Null,
                        -32602,
                        "invalid params: expected a JSON object".to_string(),
                        None,
                    ));
                }
                return Some(serialize_error(
                    id,
                    -32602,
                    "invalid params: expected a JSON object".to_string(),
                    None,
                ));
            }
        };

        // Notifications have no `id` field and MUST NOT receive a JSON-RPC response.
        if !id_present {
            self.handle_notification(&method);
            return None;
        }

        // Strict JSON-RPC: parameterless methods must reject unexpected non-empty params.
        if matches!(method.as_str(), "ping" | "tools/list")
            && params.as_object().is_some_and(|m| !m.is_empty())
        {
            return Some(serialize_error(
                id,
                -32602,
                format!("unexpected params for method '{method}'"),
                None,
            ));
        }

        let response = match method.as_str() {
            "initialize" => self.handle_initialize(id, &params),
            "ping" => serialize_result(id, json!({})),
            "tools/list" => self.handle_tools_list(id),
            "tools/call" => self.handle_tools_call(id, &params),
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
        // P2-01: `tools/list` requires `notifications/initialized` (`McpSessionState::Ready`).
        if self.state != McpSessionState::Ready {
            return serialize_error(
                id,
                ERROR_INVALID_STATE,
                format!(
                    "server not initialized: send initialize then notifications/initialized first \
                     (state: {:?})",
                    self.state
                ),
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
        // P2-01: `tools/call` requires `notifications/initialized` (`McpSessionState::Ready`).
        if self.state != McpSessionState::Ready {
            return serialize_error(
                id,
                ERROR_INVALID_STATE,
                format!(
                    "server not initialized: send initialize then notifications/initialized first \
                     (state: {:?})",
                    self.state
                ),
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

        let limits =
            RunLimits::none().with_deadline(Some(Deadline::after(DEFAULT_MCP_TOOL_TIMEOUT)));
        match execute_tool_with_limits(name, arguments, limits) {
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
            let len = parse_content_length(trimmed, rest)?;
            if len > max_bytes {
                return Err(BridgeError::PayloadTooLarge {
                    limit: max_bytes,
                    actual: len,
                });
            }

            // P2-03: bounded cumulative header bytes AND bounded header line count; any second
            // `Content-Length` line is rejected, even when its value matches the first.
            //
            // P2-05: account the full raw line bytes (including trailing `\r\n` and any
            // whitespace) toward the cap — `trimmed.len()` would under-count a padded header.
            let mut header_bytes = line.len();
            if header_bytes > MAX_FRAMING_HEADER_BYTES {
                return Err(BridgeError::PayloadTooLarge {
                    limit: MAX_FRAMING_HEADER_BYTES,
                    actual: header_bytes,
                });
            }
            let mut header_lines = 1usize;
            loop {
                let Some(hdr) = read_bounded_line(reader, MAX_FRAMING_HEADER_BYTES)? else {
                    return Err(BridgeError::Protocol(
                        "unexpected EOF while reading MCP headers".to_string(),
                    ));
                };
                header_bytes = header_bytes.saturating_add(hdr.len());
                if header_bytes > MAX_FRAMING_HEADER_BYTES {
                    return Err(BridgeError::PayloadTooLarge {
                        limit: MAX_FRAMING_HEADER_BYTES,
                        actual: header_bytes,
                    });
                }
                if hdr.trim().is_empty() {
                    break;
                }
                header_lines = header_lines.saturating_add(1);
                if header_lines > MAX_FRAMING_HEADER_LINES {
                    return Err(BridgeError::Protocol(
                        "too many MCP framing header lines".to_string(),
                    ));
                }
                if strip_ascii_prefix_ignore_case(hdr.trim(), "content-length:").is_some() {
                    return Err(BridgeError::Protocol(
                        "duplicate Content-Length header is not allowed".to_string(),
                    ));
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

fn parse_content_length(line: &str, rest: &str) -> Result<usize, BridgeError> {
    let trimmed = rest.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(BridgeError::Protocol(format!(
            "invalid Content-Length header: {line}"
        )));
    }
    trimmed
        .parse::<usize>()
        .map_err(|_| BridgeError::Protocol(format!("invalid Content-Length header: {line}")))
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
        assert_eq!(val["error"]["code"], -32002);
    }

    #[test]
    fn enforces_max_message_bytes_limit() {
        let huge = "a".repeat(2048) + "\n";
        let mut out = Vec::new();
        let err = serve_stdio(Cursor::new(huge.as_bytes()), &mut out, 1024).unwrap_err();
        assert!(matches!(err, BridgeError::PayloadTooLarge { .. }));
    }

    fn session_after_initialize() -> McpSession {
        let mut session = McpSession::new();
        assert!(session
            .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .is_some());
        session
    }

    #[test]
    fn requires_initialized_notification_before_tools_requests() {
        let mut session = session_after_initialize();
        // `initialize` alone (Initializing) is not enough.
        let resp = session
            .handle_message(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
            .unwrap();
        let val: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(val["error"]["code"], -32002);
        assert_eq!(session.state(), McpSessionState::Initializing);

        let call = session
            .handle_message(
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"diff_words","arguments":{"base":"a","edited":"b"}}}"#,
            )
            .unwrap();
        let val: Value = serde_json::from_str(&call).unwrap();
        assert_eq!(val["error"]["code"], -32002);

        // The notification produces no reply and promotes the session to Ready.
        assert!(session
            .handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none());
        assert_eq!(session.state(), McpSessionState::Ready);

        let resp = session
            .handle_message(r#"{"jsonrpc":"2.0","id":4,"method":"tools/list"}"#)
            .unwrap();
        let val: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(val["result"]["tools"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn distinguishes_parse_error_from_invalid_request() {
        let mut session = session_after_initialize();

        // Syntax error -> -32700.
        let resp = session.handle_message("{not json").unwrap();
        let val: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(val["error"]["code"], -32700);

        // Valid JSON, missing `jsonrpc` -> -32600.
        let resp = session
            .handle_message(r#"{"id":1,"method":"ping"}"#)
            .unwrap();
        let val: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(val["error"]["code"], -32600);

        // Valid JSON, wrong protocol version -> -32600.
        let resp = session
            .handle_message(r#"{"jsonrpc":"1.0","id":1,"method":"ping"}"#)
            .unwrap();
        let val: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(val["error"]["code"], -32600);

        // Valid JSON, missing `method` -> -32600.
        let resp = session
            .handle_message(r#"{"jsonrpc":"2.0","id":1}"#)
            .unwrap();
        let val: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(val["error"]["code"], -32600);

        // Array `id` and object `id` are both rejected with -32600.
        for id in ["[1]", r#"{"a":1}"#] {
            let raw = format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"ping"}}"#);
            let resp = session.handle_message(&raw).unwrap();
            let val: Value = serde_json::from_str(&resp).unwrap();
            assert_eq!(val["error"]["code"], -32600, "id={id}");
        }

        // A non-object top-level payload is an invalid request, not a parse error.
        let resp = session.handle_message("[1,2,3]").unwrap();
        let val: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(val["error"]["code"], -32600);
    }

    #[test]
    fn content_length_framing_rejects_conflicting_and_oversized_headers() {
        let msg = r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#;
        let conflicting = format!(
            "Content-Length: {}\r\nContent-Length: {}\r\n\r\n{}",
            msg.len(),
            msg.len() + 1,
            msg
        );
        let mut out = Vec::new();
        let err = serve_stdio(
            Cursor::new(conflicting.as_bytes()),
            &mut out,
            DEFAULT_MAX_MCP_MESSAGE_BYTES,
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::Protocol(_)), "{err:?}");

        // P2-03: an identical duplicate Content-Length is rejected, not deduplicated.
        let identical = format!(
            "Content-Length: {n}\r\nContent-Length: {n}\r\n\r\n{msg}",
            n = msg.len()
        );
        let mut out = Vec::new();
        let err = serve_stdio(
            Cursor::new(identical.as_bytes()),
            &mut out,
            DEFAULT_MAX_MCP_MESSAGE_BYTES,
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::Protocol(_)), "{err:?}");

        // P2-05: raw line bytes (including CRLF and padding) count toward the header cap, so a
        // padded line that is short when trimmed still trips the cumulative limit.
        let mut padded = String::from("Content-Length: ");
        padded.push_str(&msg.len().to_string());
        padded.push_str("\r\n");
        padded.push_str(&format!(
            "X-Pad: {}\r\n",
            " ".repeat(MAX_FRAMING_HEADER_BYTES)
        ));
        padded.push_str("\r\n");
        padded.push_str(msg);
        let mut out = Vec::new();
        let err = serve_stdio(
            Cursor::new(padded.as_bytes()),
            &mut out,
            DEFAULT_MAX_MCP_MESSAGE_BYTES,
        )
        .unwrap_err();
        assert!(
            matches!(err, BridgeError::PayloadTooLarge { .. }),
            "{err:?}"
        );

        // Excessively many header lines are rejected.
        let mut many = String::new();
        many.push_str(&format!("Content-Length: {}\r\n", msg.len()));
        for _ in 0..MAX_FRAMING_HEADER_LINES {
            many.push_str("X-Pad: 1\r\n");
        }
        many.push_str("\r\n");
        many.push_str(msg);
        let mut out = Vec::new();
        let err = serve_stdio(
            Cursor::new(many.as_bytes()),
            &mut out,
            DEFAULT_MAX_MCP_MESSAGE_BYTES,
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::Protocol(_)), "{err:?}");

        // Signed Content-Length `+10` is rejected.
        let signed = format!("Content-Length: +{}\r\n\r\n{}", msg.len(), msg);
        let mut out = Vec::new();
        let err = serve_stdio(
            Cursor::new(signed.as_bytes()),
            &mut out,
            DEFAULT_MAX_MCP_MESSAGE_BYTES,
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::Protocol(_)), "{err:?}");

        // Non-object `params` and unexpected params on `ping` are rejected with -32602.
        let mut session = session_after_initialize();
        for payload in [
            r#"{"jsonrpc":"2.0","id":10,"method":"ping","params":123}"#,
            r#"{"jsonrpc":"2.0","id":11,"method":"ping","params":{"extra":1}}"#,
            r#"{"jsonrpc":"2.0","id":12,"method":"tools/list","params":null}"#,
        ] {
            let resp = session.handle_message(payload).unwrap();
            let val: Value = serde_json::from_str(&resp).unwrap();
            assert_eq!(val["error"]["code"], -32602, "payload={payload}");
        }
    }
}
