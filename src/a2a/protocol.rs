//! Google A2A Agent Card builder and JSON-RPC 2.0 request dispatcher.

use serde::Deserialize;
use serde_json::{json, Value};

use crate::a2a::ledger::{TaskArtifact, TaskLedger, TaskState};
use crate::error::BridgeError;
use crate::tools::{execute_tool, tool_definitions};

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

#[derive(Debug, Deserialize)]
struct A2aRpcRequest {
    jsonrpc: String,
    #[serde(default)]
    id: Value,
    method: String,
    #[serde(default)]
    params: Value,
}

/// Handles one Google A2A JSON-RPC 2.0 request (`tasks/send`, `message/send`, `tasks/get`, `tasks/cancel`).
pub fn handle_jsonrpc_request(body: &str, ledger: &TaskLedger) -> Value {
    let req: A2aRpcRequest = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(err) => {
            return rpc_error(Value::Null, -32700, format!("parse error: {err}"));
        }
    };

    if req.jsonrpc != "2.0" {
        return rpc_error(
            req.id,
            -32600,
            format!("unsupported jsonrpc version: {}", req.jsonrpc),
        );
    }

    match req.method.as_str() {
        "tasks/send" | "message/send" => handle_task_send(req.id, &req.params, ledger),
        "tasks/get" => handle_task_get(req.id, &req.params, ledger),
        "tasks/cancel" => handle_task_cancel(req.id, &req.params, ledger),
        other => rpc_error(req.id, -32601, format!("method not found: {other}")),
    }
}

fn handle_task_send(id: Value, params: &Value, ledger: &TaskLedger) -> Value {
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

    let created = match ledger.create_submitted(requested_id, context_id, extracted.skill.clone()) {
        Ok(t) => t,
        Err(err) => return rpc_error(id, err.jsonrpc_code(), err.to_string()),
    };

    if let Err(err) = ledger.transition(
        &created.id,
        TaskState::Working,
        Some(format!("Executing skill '{}'", extracted.skill)),
        None,
    ) {
        return rpc_error(id, err.jsonrpc_code(), err.to_string());
    }

    match execute_tool(&extracted.skill, extracted.arguments) {
        Ok(output) => {
            let text_summary = serde_json::to_string(&output).unwrap_or_else(|_| "{}".to_string());
            let artifact = TaskArtifact {
                name: format!("{}_result", extracted.skill),
                index: 0,
                parts: vec![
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
            };
            match ledger.transition(
                &created.id,
                TaskState::Completed,
                Some("Completed".to_string()),
                Some(vec![artifact]),
            ) {
                Ok(task) => rpc_result(id, task.to_a2a_json(None)),
                Err(err) => rpc_error(id, err.jsonrpc_code(), err.to_string()),
            }
        }
        Err(tool_err) => {
            match ledger.transition(
                &created.id,
                TaskState::Failed,
                Some(tool_err.to_string()),
                None,
            ) {
                Ok(task) => rpc_result(id, task.to_a2a_json(None)),
                Err(err) => rpc_error(id, err.jsonrpc_code(), err.to_string()),
            }
        }
    }
}

fn handle_task_get(id: Value, params: &Value, ledger: &TaskLedger) -> Value {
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

    match ledger.get(task_id) {
        Ok(task) => rpc_result(id, task.to_a2a_json(history_limit)),
        Err(err) => rpc_error(id, err.jsonrpc_code(), err.to_string()),
    }
}

fn handle_task_cancel(id: Value, params: &Value, ledger: &TaskLedger) -> Value {
    let Some(task_id) = params.get("id").and_then(Value::as_str) else {
        return rpc_error(
            id,
            -32602,
            "missing required string field: params.id".to_string(),
        );
    };

    match ledger.transition(
        task_id,
        TaskState::Canceled,
        Some("Canceled by client".to_string()),
        None,
    ) {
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
        let send_resp = handle_jsonrpc_request(&send_req.to_string(), &ledger);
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
        let get_resp = handle_jsonrpc_request(&get_req.to_string(), &ledger);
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
        let resp = handle_jsonrpc_request(&send_req.to_string(), &ledger);
        assert_eq!(resp["result"]["status"]["state"], "failed");
        let stored = ledger.get("bad-task-1").unwrap();
        assert_eq!(stored.state, TaskState::Failed);
        assert_eq!(stored.history.len(), 3);
    }
}
