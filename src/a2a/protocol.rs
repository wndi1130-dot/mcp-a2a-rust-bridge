//! Google A2A Agent Card builder and JSON-RPC 2.0 request dispatcher.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use serde_json::{json, Value};

use crate::a2a::ledger::{TaskArtifact, TaskLedger};
use crate::core::{CancelToken, Deadline, RunLimits};
use crate::error::BridgeError;
use crate::tools::{execute_tool_with_limits, tool_definitions};

/// Builds the standard Google A2A Agent Card served at `GET /.well-known/agent.json`.
pub fn agent_card(public_url: &str) -> Value {
    let skills: Vec<Value> = tool_definitions()
        .into_iter()
        .map(|tool| {
            json!({
                "id": tool.name,
                "name": tool.title,
                "description": tool.description,
                "tags": tool.tags,
                "examples": tool.examples,
                "inputModes": ["application/json", "text/plain"],
                "outputModes": ["application/json", "text/plain"],
                "inputSchema": tool.input_schema
            })
        })
        .collect();

    json!({
        "name": "mcp-a2a-bridge",
        "description": "High-performance Rust multilingual word-boundary diff and LLM edit-evaluation bridge exposing both MCP (stdio) and Google A2A (HTTP).",
        "url": public_url,
        "version": env!("CARGO_PKG_VERSION"),
        "protocolVersion": "0.2.1",
        "provider": {
            "organization": "mcp-a2a-rust-bridge",
            "url": "https://github.com/wndi1130-dot/mcp-a2a-rust-bridge"
        },
        "capabilities": {
            "streaming": false,
            "pushNotifications": false,
            "stateTransitionHistory": true
        },
        "defaultInputModes": ["application/json", "text/plain"],
        "defaultOutputModes": ["application/json", "text/plain"],
        "skills": skills
    })
}

/// Verified caller identity propagated from the HTTP transport into the A2A dispatcher.
///
/// The bearer token only lands here after the HTTP layer has validated it against the
/// configured `--auth-token` (when one is configured). It is used as the task capability token
/// for `tasks/send` / `tasks/get` / `tasks/cancel` so HTTP-authenticated callers can only touch
/// tasks created with the same verified credential.
#[derive(Debug, Clone, Default)]
pub struct RpcAuth {
    pub bearer_token: Option<String>,
}

impl RpcAuth {
    pub fn new(bearer_token: Option<String>) -> Self {
        Self { bearer_token }
    }
}

/// Returns `true` when `body` is a **valid** JSON-RPC 2.0 notification: a JSON object with
/// `"jsonrpc": "2.0"`, a string `method`, and no `id` member.
///
/// Structurally invalid ID-less payloads (for example a missing or wrong `jsonrpc` member) are
/// **not** notifications: they must be rejected with `-32600 Invalid Request`, never silently
/// dropped.
pub fn is_jsonrpc_notification(body: &str) -> bool {
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return false;
    };
    let Some(obj) = value.as_object() else {
        return false;
    };
    let params_ok = obj.get("params").map_or(true, Value::is_object);
    obj.get("jsonrpc").and_then(Value::as_str) == Some("2.0")
        && obj.get("method").and_then(Value::as_str).is_some()
        && params_ok
        && !obj.contains_key("id")
}

/// Handles one Google A2A JSON-RPC 2.0 message without an authenticated transport identity.
///
/// Returns `Some(response)` for requests (and invalid requests, which receive a `-32600` error),
/// and `None` for a **valid** notification (no `id`), whose caller must not emit a response body.
pub fn handle_jsonrpc_request(body: &str, ledger: &TaskLedger) -> Option<Value> {
    handle_jsonrpc_request_with_auth(body, ledger, &RpcAuth::default())
}

/// Handles one Google A2A JSON-RPC 2.0 message with caller authentication and no execution deadline.
pub fn handle_jsonrpc_request_with_auth(
    body: &str,
    ledger: &TaskLedger,
    auth: &RpcAuth,
) -> Option<Value> {
    handle_jsonrpc_request_with_limits(body, ledger, auth, None, None)
}

/// Handles one Google A2A JSON-RPC 2.0 message (`tasks/send`, `message/send`, `tasks/get`,
/// `tasks/cancel`) with caller identity, optional wall-clock execution deadline, and optional
/// external cancellation signal (e.g. server shutdown).
///
/// Validation runs strictly before notification classification: parse errors, non-objects,
/// invalid `id` types, missing/wrong `jsonrpc`, and non-object `params` all produce JSON-RPC
/// errors cleanly. Only a message that is a valid JSON-RPC 2.0 notification returns `None`.
pub fn handle_jsonrpc_request_with_limits(
    body: &str,
    ledger: &TaskLedger,
    auth: &RpcAuth,
    deadline: Option<Instant>,
    external_cancel: Option<&AtomicBool>,
) -> Option<Value> {
    handle_jsonrpc_request_with_hooks(body, ledger, auth, deadline, external_cancel, None)
}

/// Internal variant of [`handle_jsonrpc_request_with_limits`] accepting an optional per-sample
/// batch progress hook used by deterministic mid-batch cancellation integration tests.
#[doc(hidden)]
pub fn handle_jsonrpc_request_with_hooks(
    body: &str,
    ledger: &TaskLedger,
    auth: &RpcAuth,
    deadline: Option<Instant>,
    external_cancel: Option<&AtomicBool>,
    batch_hook: Option<&(dyn Fn(usize) + Send + Sync)>,
) -> Option<Value> {
    let parsed: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(err) => {
            return Some(rpc_error(
                Value::Null,
                -32700,
                format!("parse error: {err}"),
            ));
        }
    };

    let Some(obj) = parsed.as_object() else {
        return Some(rpc_error(
            Value::Null,
            -32600,
            "invalid request: expected a JSON object".to_string(),
        ));
    };

    let id_present = obj.contains_key("id");
    let id = obj.get("id").cloned().unwrap_or(Value::Null);
    if id_present && !(id.is_string() || id.is_number()) {
        return Some(rpc_error(
            Value::Null,
            -32600,
            "invalid request id: must be a string or number".to_string(),
        ));
    }

    // P2-02: structural validation happens *before* notification classification, so an ID-less
    // payload missing `jsonrpc`, carrying the wrong version, or missing `method` is rejected as
    // `-32600` instead of being mistaken for a silent notification.
    let Some(version) = obj.get("jsonrpc").and_then(Value::as_str) else {
        return Some(rpc_error(
            id,
            -32600,
            "missing required string field: jsonrpc".to_string(),
        ));
    };
    if version != "2.0" {
        return Some(rpc_error(
            id,
            -32600,
            format!("unsupported jsonrpc version: {version}"),
        ));
    }

    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(rpc_error(
            id,
            -32600,
            "missing required string field: method".to_string(),
        ));
    };

    let params = match obj.get("params") {
        None => json!({}),
        Some(p) if p.is_object() => p.clone(),
        Some(_) => {
            if !id_present {
                return Some(rpc_error(
                    Value::Null,
                    -32602,
                    "invalid params: expected a JSON object".to_string(),
                ));
            }
            return Some(rpc_error(
                id,
                -32602,
                "invalid params: expected a JSON object".to_string(),
            ));
        }
    };

    // P2-04: a fully valid message without an `id` is a notification; it returns `None` so the
    // transport emits no JSON-RPC body (`204` over HTTP) rather than a fabricated `"id": null`.
    if !id_present {
        return None;
    }

    Some(match method {
        "tasks/send" | "message/send" => handle_task_send(
            id,
            &params,
            ledger,
            auth,
            deadline,
            external_cancel,
            batch_hook,
        ),
        "tasks/get" => handle_task_get(id, &params, ledger, auth),
        "tasks/cancel" => handle_task_cancel(id, &params, ledger, auth),
        other => rpc_error(id, -32601, format!("method not found: {other}")),
    })
}

fn handle_task_send(
    id: Value,
    params: &Value,
    ledger: &TaskLedger,
    auth: &RpcAuth,
    deadline: Option<Instant>,
    external_cancel: Option<&AtomicBool>,
    batch_hook: Option<&(dyn Fn(usize) + Send + Sync)>,
) -> Value {
    let extracted = match extract_skill_and_args(params) {
        Ok(v) => v,
        Err(err) => return rpc_error(id, err.jsonrpc_code(), err.to_string()),
    };

    let requested_id = params
        .get("id")
        .or_else(|| params.get("taskId"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let context_id = params
        .get("contextId")
        .or_else(|| params.get("sessionId"))
        .or_else(|| params.pointer("/message/contextId"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let (owner_id, auth_token) = extract_owner_and_token(params, auth);

    // P1-06: create, move to `Working`, arm generation-bound RAII guard, and allocate the
    // cooperative cancellation flag in one atomic ledger lock acquisition.
    let (_started, guard, cancel_flag) = match ledger.start_owned_task(
        requested_id,
        context_id,
        extracted.skill.clone(),
        owner_id.clone(),
        auth_token.clone(),
    ) {
        Ok(triple) => triple,
        Err(err) => return rpc_error(id, err.jsonrpc_code(), err.to_string()),
    };

    let limits = RunLimits::new(
        deadline.map(Deadline::at),
        Some(CancelToken::new(&cancel_flag)),
    )
    .with_secondary_cancel(CancelToken::from_opt(external_cancel))
    .with_batch_hook(batch_hook);
    let outcome = execute_tool_with_limits(&extracted.skill, extracted.arguments, limits);

    match outcome {
        Ok(output) => {
            let text_summary = serde_json::to_string(&output).unwrap_or_else(|_| "{}".to_string());
            let artifact = TaskArtifact::new(
                format!("{}_result", extracted.skill),
                0,
                vec![
                    json!({
                        "kind": "data",
                        "type": "data",
                        "data": output
                    }),
                    json!({
                        "kind": "text",
                        "type": "text",
                        "text": text_summary
                    }),
                ],
            );
            match guard.complete_or_canceled(
                Some(vec![artifact]),
                owner_id.as_deref(),
                auth_token.as_deref(),
            ) {
                Ok(task) => rpc_result(id, task.to_a2a_json(None)),
                Err(err) => rpc_error(id, err.jsonrpc_code(), err.to_string()),
            }
        }
        Err(tool_err) => {
            match guard.fail_or_canceled(
                tool_err.to_string(),
                owner_id.as_deref(),
                auth_token.as_deref(),
            ) {
                Ok(task) => rpc_result(id, task.to_a2a_json(None)),
                Err(err) => rpc_error(id, err.jsonrpc_code(), err.to_string()),
            }
        }
    }
}

/// Extracts optional owner ID and bearer capability token from task params or message metadata.
///
/// An explicit per-request capability token takes precedence; otherwise the transport-verified
/// bearer token (from `Authorization: Bearer ...`) is used, so the credential is bound to the
/// task and only the same authenticated caller can later `tasks/get` / `tasks/cancel` it.
fn extract_owner_and_token(params: &Value, auth: &RpcAuth) -> (Option<String>, Option<String>) {
    let owner = params
        .get("ownerId")
        .or_else(|| params.get("owner_id"))
        .or_else(|| params.pointer("/message/metadata/ownerId"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let token = params
        .get("authToken")
        .or_else(|| params.get("token"))
        .or_else(|| params.get("capabilityToken"))
        .or_else(|| params.pointer("/message/metadata/authToken"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .or_else(|| auth.bearer_token.clone());
    (owner, token)
}

fn handle_task_get(id: Value, params: &Value, ledger: &TaskLedger, auth: &RpcAuth) -> Value {
    let Some(task_id) = params.get("id").and_then(Value::as_str) else {
        return rpc_error(
            id,
            -32602,
            "missing required string field: params.id".to_string(),
        );
    };
    let history_limit = params
        .get("historyLength")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let (owner_id, auth_token) = extract_owner_and_token(params, auth);
    let task_id = task_id.to_string();

    match ledger.get_authorized(&task_id, owner_id.as_deref(), auth_token.as_deref()) {
        Ok(task) => rpc_result(id, task.to_a2a_json(history_limit)),
        Err(err) => rpc_error(id, err.jsonrpc_code(), err.to_string()),
    }
}

fn handle_task_cancel(id: Value, params: &Value, ledger: &TaskLedger, auth: &RpcAuth) -> Value {
    let Some(task_id) = params.get("id").and_then(Value::as_str) else {
        return rpc_error(
            id,
            -32602,
            "missing required string field: params.id".to_string(),
        );
    };
    let (owner_id, auth_token) = extract_owner_and_token(params, auth);
    let task_id = task_id.to_string();

    match ledger.cancel(&task_id, owner_id.as_deref(), auth_token.as_deref()) {
        Ok(task) => rpc_result(id, task.to_a2a_json(None)),
        Err(err) => rpc_error(id, err.jsonrpc_code(), err.to_string()),
    }
}

struct ExtractedInvocation {
    skill: String,
    arguments: Value,
}

fn extract_skill_and_args(params: &Value) -> Result<ExtractedInvocation, BridgeError> {
    let top_skill = params
        .get("skill")
        .or_else(|| params.pointer("/metadata/skill"))
        .and_then(Value::as_str)
        .map(ToString::to_string);

    let Some(parts) = params.pointer("/message/parts").and_then(Value::as_array) else {
        return Err(BridgeError::InvalidInput(
            "params.message.parts array is required".to_string(),
        ));
    };

    for part in parts {
        let kind = part
            .get("kind")
            .or_else(|| part.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("");

        if kind == "data" {
            if let Some(data) = part.get("data") {
                return resolve_from_object(data, top_skill);
            }
        }
        if kind == "text" {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                let parsed: Value = serde_json::from_str(text).map_err(|e| {
                    BridgeError::InvalidInput(format!(
                        "text part must contain JSON skill payload: {e}"
                    ))
                })?;
                return resolve_from_object(&parsed, top_skill);
            }
        }
    }

    Err(BridgeError::InvalidInput(
        "message.parts must include a 'data' or JSON 'text' part".to_string(),
    ))
}

fn resolve_from_object(
    obj: &Value,
    fallback_skill: Option<String>,
) -> Result<ExtractedInvocation, BridgeError> {
    if let Some(skill) = obj
        .get("skill")
        .or_else(|| obj.get("tool"))
        .and_then(Value::as_str)
    {
        let args = obj
            .get("arguments")
            .or_else(|| obj.get("input"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        return Ok(ExtractedInvocation {
            skill: skill.to_string(),
            arguments: args,
        });
    }

    if let Some(skill) = fallback_skill {
        return Ok(ExtractedInvocation {
            skill,
            arguments: obj.clone(),
        });
    }

    Err(BridgeError::InvalidInput(
        "skill name must be provided in data.skill, params.skill, or params.metadata.skill"
            .to_string(),
    ))
}

fn rpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn rpc_error(id: Value, code: i32, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::a2a::TaskState;
    use crate::clock::FakeClock;
    use std::sync::Arc;

    #[test]
    fn agent_card_exposes_all_three_skills() {
        let card = agent_card("http://127.0.0.1:8787");
        assert_eq!(card["name"], "mcp-a2a-bridge");
        assert_eq!(card["url"], "http://127.0.0.1:8787");
        let skills = card["skills"].as_array().unwrap();
        assert_eq!(skills.len(), 3);
        assert_eq!(skills[0]["id"], "diff_words");
        assert_eq!(skills[1]["id"], "evaluate_edit");
        assert_eq!(skills[2]["id"], "batch_benchmark");
    }

    #[test]
    fn tasks_send_then_tasks_get_tracks_state_transitions() {
        let ledger = TaskLedger::new(16, Arc::new(FakeClock::new(50_000)));
        let send_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tasks/send",
            "params": {
                "id": "demo-task-1",
                "message": {
                    "role": "user",
                    "parts": [{
                        "kind": "data",
                        "data": {
                            "skill": "evaluate_edit",
                            "arguments": {
                                "draft": "API 응답이 느렸다.",
                                "candidate": "API 응답이 빨랐다.",
                                "reference": "API 응답이 빨랐다."
                            }
                        }
                    }]
                }
            }
        });
        let send_resp =
            handle_jsonrpc_request(&send_req.to_string(), &ledger).expect("request reply");
        assert_eq!(send_resp["result"]["id"], "demo-task-1");
        assert_eq!(send_resp["result"]["status"]["state"], "completed");
        assert_eq!(
            send_resp["result"]["artifacts"][0]["parts"][0]["data"]["summary"]["spot_f1"],
            1.0
        );

        let get_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tasks/get",
            "params": { "id": "demo-task-1" }
        });
        let get_resp =
            handle_jsonrpc_request(&get_req.to_string(), &ledger).expect("request reply");
        assert_eq!(get_resp["result"]["status"]["state"], "completed");
        assert_eq!(get_resp["result"]["history"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn failed_skill_execution_records_failed_task_in_ledger() {
        let ledger = TaskLedger::new(16, Arc::new(FakeClock::new(50_000)));
        let send_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "message/send",
            "params": {
                "id": "bad-task-1",
                "message": {
                    "role": "user",
                    "parts": [{
                        "kind": "data",
                        "data": {
                            "skill": "nonexistent_skill",
                            "arguments": {}
                        }
                    }]
                }
            }
        });
        let resp = handle_jsonrpc_request(&send_req.to_string(), &ledger).expect("request reply");
        assert_eq!(resp["result"]["status"]["state"], "failed");
        let stored = ledger.get("bad-task-1").unwrap();
        assert_eq!(stored.state, TaskState::Failed);
        assert_eq!(stored.history.len(), 3);
    }

    fn owned_send_request() -> Value {
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tasks/send",
            "params": {
                "id": "owned-task-1",
                "ownerId": "alice",
                "authToken": "s3cret",
                "message": {
                    "role": "user",
                    "parts": [{
                        "kind": "data",
                        "data": {
                            "skill": "evaluate_edit",
                            "arguments": {
                                "draft": "API 응답이 느렸다.",
                                "candidate": "API 응답이 빨랐다.",
                                "reference": "API 응답이 빨랐다."
                            }
                        }
                    }]
                }
            }
        })
    }

    #[test]
    fn tasks_get_and_cancel_verify_owner_and_token() {
        let ledger = TaskLedger::new(16, Arc::new(FakeClock::new(60_000)));
        let send = owned_send_request();
        let created = handle_jsonrpc_request(&send.to_string(), &ledger).expect("request reply");
        assert_eq!(created["result"]["status"]["state"], "completed");

        // Missing/wrong credentials are rejected with the unauthorized code.
        let get_wrong = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tasks/get",
            "params": { "id": "owned-task-1", "ownerId": "bob", "authToken": "s3cret" }
        });
        let resp = handle_jsonrpc_request(&get_wrong.to_string(), &ledger).expect("request reply");
        assert_eq!(resp["error"]["code"], -32007);

        let get_ok = json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tasks/get",
            "params": { "id": "owned-task-1", "ownerId": "alice", "authToken": "s3cret" }
        });
        let resp = handle_jsonrpc_request(&get_ok.to_string(), &ledger).expect("request reply");
        assert_eq!(resp["result"]["status"]["state"], "completed");

        // Cancel with the wrong token fails; the correct token cancels the task.
        let cancel_wrong = json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tasks/cancel",
            "params": { "id": "owned-task-1", "ownerId": "alice", "authToken": "nope" }
        });
        let resp =
            handle_jsonrpc_request(&cancel_wrong.to_string(), &ledger).expect("request reply");
        assert_eq!(resp["error"]["code"], -32007);

        // The task is already terminal (`completed`) in this ledger, so a legal cancel is rejected
        // as an invalid transition rather than succeeding.
        let cancel_ok = json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tasks/cancel",
            "params": { "id": "owned-task-1", "ownerId": "alice", "authToken": "s3cret" }
        });
        let resp = handle_jsonrpc_request(&cancel_ok.to_string(), &ledger).expect("request reply");
        assert_eq!(resp["error"]["code"], -32002);
    }

    #[test]
    fn canceled_working_task_is_reported_as_canceled() {
        let ledger = TaskLedger::new(16, Arc::new(FakeClock::new(70_000)));
        ledger
            .create_owned(
                Some("live-1".into()),
                None,
                "diff_words".into(),
                Some("alice".into()),
                None,
            )
            .unwrap();
        ledger.start("live-1").unwrap();

        let cancel = json!({
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tasks/cancel",
            "params": { "id": "live-1", "ownerId": "alice" }
        });
        let resp = handle_jsonrpc_request(&cancel.to_string(), &ledger).expect("request reply");
        assert_eq!(resp["result"]["status"]["state"], "canceled");
        assert!(ledger.is_canceled("live-1"));
    }

    #[test]
    fn a2a_json_exposes_artifact_and_message_ids() {
        let ledger = TaskLedger::new(16, Arc::new(FakeClock::new(80_000)));
        let send = json!({
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tasks/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{
                        "kind": "data",
                        "data": {
                            "skill": "diff_words",
                            "arguments": { "base": "a b", "edited": "a c" }
                        }
                    }]
                }
            }
        });
        let resp = handle_jsonrpc_request(&send.to_string(), &ledger).expect("request reply");
        assert!(resp["result"]["artifacts"][0]["artifactId"].is_string());
        assert!(resp["result"]["status"]["message"]["messageId"].is_string());
        assert!(resp["result"]["history"][0]["messageId"].is_string());
    }

    #[test]
    fn non_object_params_and_malformed_idless_params_are_rejected() {
        let ledger = TaskLedger::new(8, Arc::new(FakeClock::new(90_000)));
        for payload in [
            r#"{"jsonrpc":"2.0","id":1,"method":"tasks/get","params":123}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tasks/get","params":"bad"}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tasks/get","params":null}"#,
            r#"{"jsonrpc":"2.0","method":"tasks/get","params":123}"#,
        ] {
            let resp = handle_jsonrpc_request(payload, &ledger).expect("error reply");
            assert_eq!(resp["error"]["code"], -32602, "payload={payload}");
        }
    }

    #[test]
    fn tasks_send_external_cancel_aborts_mid_batch_into_failed_canceled() {
        use crate::core::{batch_benchmark_with_limits, BatchSample, DiffOptions};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Condvar, Mutex};

        // 1) Direct core verification: barrier pauses right after sample #1, cancel fires, and
        // `batch_benchmark_with_limits` returns `Err(BridgeError::Canceled)` before sample #2.
        let core_samples: Vec<BatchSample> = (0..6)
            .map(|i| BatchSample {
                id: format!("c{i}"),
                language: Some("en".into()),
                draft: "word one two".into(),
                candidate: "word three two".into(),
                reference: "word three two".into(),
            })
            .collect();
        let core_cancel = AtomicBool::new(false);
        let core_seen = AtomicUsize::new(0);
        let core_hook = |n: usize| {
            core_seen.store(n, Ordering::Release);
            core_cancel.store(true, Ordering::Release);
        };
        let core_limits = RunLimits::none()
            .with_cancel(Some(CancelToken::new(&core_cancel)))
            .with_batch_hook(Some(&core_hook));
        let core_err =
            batch_benchmark_with_limits(&core_samples, &DiffOptions::default(), core_limits)
                .expect_err("mid-batch cancel must return BridgeError::Canceled");
        assert!(matches!(core_err, BridgeError::Canceled(_)), "{core_err:?}");
        assert_eq!(core_seen.load(Ordering::Acquire), 1);

        // 2) Full A2A JSON-RPC dispatcher with deterministic post-sample-1 synchronization barrier.
        let ledger = Arc::new(TaskLedger::new(16, Arc::new(FakeClock::new(95_000))));
        let ext_cancel = Arc::new(AtomicBool::new(false));
        let gate = Arc::new((Mutex::new((0usize, false)), Condvar::new()));
        let send_req = json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tasks/send",
            "params": {
                "id": "ext-abort-1",
                "message": {
                    "role": "user",
                    "parts": [{
                        "kind": "data",
                        "data": {
                            "skill": "batch_benchmark",
                            "arguments": {
                                "samples": (0..8).map(|i| json!({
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

        let ledger_w = Arc::clone(&ledger);
        let cancel_w = Arc::clone(&ext_cancel);
        let gate_w = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            let hook = move |n: usize| {
                let (lock, cv) = &*gate_w;
                let mut g = lock.lock().unwrap();
                g.0 = n;
                cv.notify_all();
                while !g.1 {
                    g = cv.wait(g).unwrap();
                }
            };
            handle_jsonrpc_request_with_hooks(
                &send_req,
                &ledger_w,
                &RpcAuth::default(),
                None,
                Some(&cancel_w),
                Some(&hook),
            )
            .expect("request reply")
        });

        {
            let (lock, cv) = &*gate;
            let (mut g, wait_res) = cv
                .wait_timeout_while(
                    lock.lock().unwrap(),
                    std::time::Duration::from_secs(5),
                    |(seen, _)| *seen == 0,
                )
                .unwrap();
            assert!(!wait_res.timed_out(), "worker never completed sample #1");
            assert_eq!(g.0, 1);
            let live = ledger.get("ext-abort-1").expect("task must exist");
            assert_eq!(live.state, crate::a2a::ledger::TaskState::Working);
            ext_cancel.store(true, Ordering::Release);
            g.1 = true;
            cv.notify_all();
        }

        let resp = worker.join().expect("worker join");
        {
            let g = gate.0.lock().unwrap();
            assert_eq!(g.0, 1, "batch must abort immediately after sample #1");
        }
        assert_eq!(resp["result"]["status"]["state"], "failed");
        let msg = resp["result"]["status"]["message"]["parts"][0]["text"]
            .as_str()
            .unwrap_or("");
        assert!(
            msg.contains("canceled"),
            "expected canceled failure: {resp}"
        );
        match resp["result"].get("artifacts") {
            None => {}
            Some(Value::Array(a)) => assert!(a.is_empty(), "expected empty artifacts: {resp}"),
            Some(other) => panic!("expected absent or array artifacts, got {other}"),
        }

        let get_req = json!({
            "jsonrpc": "2.0",
            "id": 100,
            "method": "tasks/get",
            "params": { "id": "ext-abort-1", "historyLength": 10 }
        })
        .to_string();
        let get_resp = handle_jsonrpc_request(&get_req, &ledger).expect("tasks/get reply");
        assert_eq!(get_resp["result"]["status"]["state"], "failed");
        let hist_states: Vec<&str> = get_resp["result"]["history"]
            .as_array()
            .expect("history array")
            .iter()
            .map(|h| {
                h["metadata"]["state"]
                    .as_str()
                    .expect("history state string")
            })
            .collect();
        assert_eq!(hist_states, vec!["submitted", "working", "failed"]);
        match get_resp["result"].get("artifacts") {
            None => {}
            Some(Value::Array(a)) => assert!(a.is_empty(), "expected empty artifacts: {get_resp}"),
            Some(other) => panic!("expected absent or array artifacts, got {other}"),
        }
    }
}
