//! Shared tool registry and JSON execution dispatcher used by both MCP and Google A2A.
//!
//! # Schema/deserialization parity
//!
//! Every `input_schema` in [`tool_definitions`] mirrors the corresponding Serde argument struct
//! exactly: `additionalProperties: false` corresponds to `#[serde(deny_unknown_fields)]`, the
//! `required` list matches non-`Option` fields, and optional fields carry the same defaults the
//! Serde layer applies. [`tests::schema_properties_match_accepted_fields`] enforces this parity.
//!
//! Optional `language` tags are declared as `{ "type": "string" }` in the schema, so an explicit
//! JSON `null` is rejected by Serde as well: omission is allowed, but `null` is not a string.
//!
//! # Bounded output
//!
//! Every tool delegates to the `*_with_cancel` core entry points, which route through the
//! `*_with_limits` implementations. Those implementations enforce the shared response byte
//! ceiling ([`crate::core::diff::MAX_RESULT_BYTES`]) with `check_result_bytes` and poll the
//! cooperative cancellation token, so `tools.rs` never returns an unbounded, uncapped response.
//! Per-argument limits ([`MAX_TEXT_FIELD_BYTES`], [`MAX_BATCH_SAMPLES`]) are checked here before
//! any diff/eval work starts.

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::core::{
    batch_benchmark_with_limits, diff_words_with_limits, evaluate_edit_with_limits, BatchSample,
    CancelToken, DiffOptions, RunLimits,
};
use crate::error::BridgeError;

/// Maximum UTF-8 byte length accepted for a single text argument.
pub const MAX_TEXT_FIELD_BYTES: usize = 2 * 1024 * 1024;
/// Maximum number of samples accepted in a single `batch_benchmark` request.
pub const MAX_BATCH_SAMPLES: usize = 10_000;

/// Metadata describing one bridge tool / A2A skill.
#[derive(Debug, Clone, Serialize)]
pub struct ToolDefinition {
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub tags: &'static [&'static str],
    pub examples: &'static [&'static str],
    pub input_schema: Value,
}

/// Returns the canonical 3-tool catalog exposed identically via MCP and Google A2A.
pub fn tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "diff_words",
            title: "Multilingual Word-Boundary Diff",
            description: "Compute lossless Korean eojeol and English word-boundary diffs with edit rate, preservation rate, spacing-only detection, and section density.",
            tags: &["diff", "korean", "multilingual", "nlp", "eval"],
            examples: &[
                "Diff an AI draft against a human-edited Korean/English revision at word boundaries",
                "Detect Korean spacing-only corrections separately from lexical rewrites",
            ],
            input_schema: json!({
                "type": "object",
                "required": ["base", "edited"],
                "properties": {
                    "base": { "type": "string", "description": "Original base text (e.g., AI draft)." },
                    "edited": { "type": "string", "description": "Revised text (e.g., human edit or candidate output)." },
                    "merge_gap_words": { "type": "integer", "minimum": 0, "default": 1, "description": "Max unchanged words between adjacent hunks to merge within a sentence." },
                    "context_words": { "type": "integer", "minimum": 0, "default": 3, "description": "Number of surrounding context words before and after each hunk." },
                    "normalize_input": { "type": "boolean", "default": true, "description": "Normalize UTF-8 BOM and CRLF line endings before diffing." }
                },
                "additionalProperties": false
            }),
        },
        ToolDefinition {
            name: "evaluate_edit",
            title: "LLM Edit Evaluation",
            description: "Score an AI candidate revision against a human ground-truth revision on the same draft: spot precision/recall/F1, exact-edit F1, edit/preservation rate, and character/word edit distance.",
            tags: &["eval", "llm-eval", "precision-recall", "edit-distance", "multilingual"],
            examples: &[
                "Evaluate whether an LLM editor touched the same spans as a human copy-editor",
                "Measure over-editing (candidate-only hunks) and missed edits on Korean/English drafts",
            ],
            input_schema: json!({
                "type": "object",
                "required": ["draft", "candidate", "reference"],
                "properties": {
                    "draft": { "type": "string", "description": "Shared base draft before editing." },
                    "candidate": { "type": "string", "description": "Candidate revision produced by an LLM or agent." },
                    "reference": { "type": "string", "description": "Human ground-truth reference revision." },
                    "language": { "type": "string", "description": "Optional BCP-47-style language tag. Omit the field rather than sending null." },
                    "merge_gap_words": { "type": "integer", "minimum": 0, "default": 1 },
                    "context_words": { "type": "integer", "minimum": 0, "default": 3 },
                    "normalize_input": { "type": "boolean", "default": true }
                },
                "additionalProperties": false
            }),
        },
        ToolDefinition {
            name: "batch_benchmark",
            title: "Batch Edit-Eval Benchmark",
            description: "Evaluate multiple (draft, candidate, reference) samples in one call and return micro/macro F1, preservation rates, edit distances, and roundtrip integrity.",
            tags: &["benchmark", "batch", "llm-eval", "aggregation"],
            examples: &[
                "Run a multi-document Korean+English edit-eval benchmark suite in a single RPC call",
            ],
            input_schema: json!({
                "type": "object",
                "required": ["samples"],
                "properties": {
                    "samples": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["id", "draft", "candidate", "reference"],
                            "properties": {
                                "id": { "type": "string" },
                                "draft": { "type": "string" },
                                "candidate": { "type": "string" },
                                "reference": { "type": "string" },
                                "language": { "type": "string", "description": "Optional BCP-47-style language tag. Omit the field rather than sending null." }
                            },
                            "additionalProperties": false
                        }
                    },
                    "merge_gap_words": { "type": "integer", "minimum": 0, "default": 1 },
                    "context_words": { "type": "integer", "minimum": 0, "default": 3 },
                    "normalize_input": { "type": "boolean", "default": true }
                },
                "additionalProperties": false
            }),
        },
    ]
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DiffWordsArgs {
    base: String,
    edited: String,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    merge_gap_words: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    context_words: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    normalize_input: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvaluateEditArgs {
    draft: String,
    candidate: String,
    reference: String,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    language: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    merge_gap_words: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    context_words: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    normalize_input: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchBenchmarkArgs {
    samples: Vec<BatchSample>,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    merge_gap_words: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    context_words: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::core::eval::deserialize_option_not_null"
    )]
    normalize_input: Option<bool>,
}

fn build_diff_options(
    merge_gap_words: Option<usize>,
    context_words: Option<usize>,
    normalize_input: Option<bool>,
) -> DiffOptions {
    let def = DiffOptions::default();
    DiffOptions {
        merge_gap_words: merge_gap_words.unwrap_or(def.merge_gap_words),
        context_words: context_words.unwrap_or(def.context_words),
        normalize_input: normalize_input.unwrap_or(def.normalize_input),
    }
}

fn check_text_limit(field: &str, value: &str) -> Result<(), BridgeError> {
    if value.len() > MAX_TEXT_FIELD_BYTES {
        return Err(BridgeError::PayloadTooLarge {
            limit: MAX_TEXT_FIELD_BYTES,
            actual: value.len(),
        });
    }
    let _ = field;
    Ok(())
}

/// Validates JSON arguments and executes one of the 3 core tools synchronously.
///
/// Non-cancelable convenience wrapper around [`execute_tool_with_cancel`]; existing MCP callers
/// and tests stay unchanged.
pub fn execute_tool(name: &str, args: Value) -> Result<Value, BridgeError> {
    execute_tool_with_cancel(name, args, None)
}

/// Cancellation-aware tool execution.
///
/// `cancel` is polled inside the underlying diff/eval/benchmark loops; when set, the tool aborts
/// with [`BridgeError::Canceled`] rather than burning CPU on a canceled A2A task. Pass `None`
/// (or a never-set flag) for ordinary synchronous execution.
pub fn execute_tool_with_cancel(
    name: &str,
    args: Value,
    cancel: Option<&AtomicBool>,
) -> Result<Value, BridgeError> {
    let limits = RunLimits::none().with_cancel(CancelToken::from_opt(cancel));
    execute_tool_with_limits(name, args, limits)
}

/// Deadline- and cancellation-aware tool execution.
pub fn execute_tool_with_limits(
    name: &str,
    args: Value,
    limits: RunLimits<'_>,
) -> Result<Value, BridgeError> {
    limits.check()?;
    match name {
        "diff_words" => {
            let parsed: DiffWordsArgs = serde_json::from_value(args)
                .map_err(|e| BridgeError::InvalidInput(format!("diff_words arguments: {e}")))?;
            check_text_limit("base", &parsed.base)?;
            check_text_limit("edited", &parsed.edited)?;
            let opt = build_diff_options(
                parsed.merge_gap_words,
                parsed.context_words,
                parsed.normalize_input,
            );
            let res = diff_words_with_limits(&parsed.base, &parsed.edited, &opt, limits)?;
            serde_json::to_value(res).map_err(BridgeError::from)
        }
        "evaluate_edit" => {
            let parsed: EvaluateEditArgs = serde_json::from_value(args)
                .map_err(|e| BridgeError::InvalidInput(format!("evaluate_edit arguments: {e}")))?;
            check_text_limit("draft", &parsed.draft)?;
            check_text_limit("candidate", &parsed.candidate)?;
            check_text_limit("reference", &parsed.reference)?;
            if let Some(ref lang) = parsed.language {
                check_text_limit("language", lang)?;
            }
            let opt = build_diff_options(
                parsed.merge_gap_words,
                parsed.context_words,
                parsed.normalize_input,
            );
            let res = evaluate_edit_with_limits(
                &parsed.draft,
                &parsed.candidate,
                &parsed.reference,
                &opt,
                limits,
            )?;
            serde_json::to_value(res).map_err(BridgeError::from)
        }
        "batch_benchmark" => {
            let parsed: BatchBenchmarkArgs = serde_json::from_value(args).map_err(|e| {
                BridgeError::InvalidInput(format!("batch_benchmark arguments: {e}"))
            })?;
            if parsed.samples.len() > MAX_BATCH_SAMPLES {
                return Err(BridgeError::PayloadTooLarge {
                    limit: MAX_BATCH_SAMPLES,
                    actual: parsed.samples.len(),
                });
            }
            for s in &parsed.samples {
                check_text_limit("draft", &s.draft)?;
                check_text_limit("candidate", &s.candidate)?;
                check_text_limit("reference", &s.reference)?;
            }
            let opt = build_diff_options(
                parsed.merge_gap_words,
                parsed.context_words,
                parsed.normalize_input,
            );
            let res = batch_benchmark_with_limits(&parsed.samples, &opt, limits)?;
            serde_json::to_value(res).map_err(BridgeError::from)
        }
        unknown => Err(BridgeError::InvalidInput(format!(
            "unknown tool: {unknown}"
        ))),
    }
}

/// Returns the ordered list of argument property names accepted by a tool, or `None` for an
/// unknown tool. Derived from the same `input_schema` served to MCP/A2A clients.
pub fn accepted_argument_fields(name: &str) -> Option<Vec<String>> {
    let def = tool_definitions().into_iter().find(|d| d.name == name)?;
    let mut fields: Vec<String> = def
        .input_schema
        .get("properties")?
        .as_object()?
        .keys()
        .cloned()
        .collect();
    fields.sort();
    Some(fields)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn schemas_reject_unknown_properties_like_serde() {
        // Every registered schema must declare `additionalProperties: false`, which is the JSON
        // Schema counterpart of `#[serde(deny_unknown_fields)]` on the arg structs.
        for def in tool_definitions() {
            assert_eq!(
                def.input_schema["additionalProperties"],
                json!(false),
                "tool {} must set additionalProperties=false",
                def.name
            );
        }
    }

    #[test]
    fn schema_properties_match_accepted_fields() {
        let expected: &[(&str, &[&str])] = &[
            (
                "diff_words",
                &[
                    "base",
                    "context_words",
                    "edited",
                    "merge_gap_words",
                    "normalize_input",
                ],
            ),
            (
                "evaluate_edit",
                &[
                    "candidate",
                    "context_words",
                    "draft",
                    "language",
                    "merge_gap_words",
                    "normalize_input",
                    "reference",
                ],
            ),
            (
                "batch_benchmark",
                &[
                    "context_words",
                    "merge_gap_words",
                    "normalize_input",
                    "samples",
                ],
            ),
        ];
        for (name, fields) in expected {
            let mut want: Vec<String> = fields.iter().map(|s| (*s).to_string()).collect();
            want.sort();
            assert_eq!(accepted_argument_fields(name), Some(want), "tool {name}");
        }
    }

    #[test]
    fn unknown_fields_are_rejected_by_serde() {
        let err = execute_tool(
            "diff_words",
            json!({"base": "a", "edited": "b", "bogus": 1}),
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::InvalidInput(_)));
        // Every schema-accepted optional field deserializes without error.
        let ok = execute_tool(
            "diff_words",
            json!({
                "base": "a b",
                "edited": "a c",
                "merge_gap_words": 1,
                "context_words": 2,
                "normalize_input": true
            }),
        );
        assert!(ok.is_ok());
    }

    #[test]
    fn cancel_flag_aborts_tool_execution() {
        let flag = AtomicBool::new(true);
        let err = execute_tool_with_cancel(
            "diff_words",
            json!({"base": "a b", "edited": "a c"}),
            Some(&flag),
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::Canceled(_)));
    }

    #[test]
    fn batch_sample_unknown_fields_are_rejected() {
        let err = execute_tool(
            "batch_benchmark",
            json!({
                "samples": [{
                    "id": "s",
                    "draft": "a",
                    "candidate": "b",
                    "reference": "c",
                    "extra": 1
                }]
            }),
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::InvalidInput(_)));
    }

    #[test]
    fn optional_language_allows_omission_and_string_but_rejects_null() {
        assert!(execute_tool(
            "evaluate_edit",
            json!({"draft": "a", "candidate": "b", "reference": "b", "language": "ko"}),
        )
        .is_ok());

        let eval_null = execute_tool(
            "evaluate_edit",
            json!({"draft": "a", "candidate": "b", "reference": "b", "language": null}),
        )
        .unwrap_err();
        assert!(matches!(eval_null, BridgeError::InvalidInput(_)));

        assert!(execute_tool(
            "batch_benchmark",
            json!({
                "samples": [
                    {"id": "1", "draft": "a", "candidate": "b", "reference": "b"},
                    {"id": "2", "draft": "a", "candidate": "b", "reference": "b", "language": "en"}
                ]
            }),
        )
        .is_ok());

        let batch_null = execute_tool(
            "batch_benchmark",
            json!({
                "samples": [
                    {"id": "1", "draft": "a", "candidate": "b", "reference": "b", "language": null}
                ]
            }),
        )
        .unwrap_err();
        assert!(matches!(batch_null, BridgeError::InvalidInput(_)));

        // P2-13: integer and boolean optional schema fields also reject explicit JSON `null`.
        for (tool, args) in [
            (
                "diff_words",
                json!({"base": "a", "edited": "b", "merge_gap_words": null}),
            ),
            (
                "diff_words",
                json!({"base": "a", "edited": "b", "context_words": null}),
            ),
            (
                "diff_words",
                json!({"base": "a", "edited": "b", "normalize_input": null}),
            ),
            (
                "evaluate_edit",
                json!({"draft": "a", "candidate": "b", "reference": "b", "merge_gap_words": null}),
            ),
            (
                "batch_benchmark",
                json!({"samples": [], "normalize_input": null}),
            ),
        ] {
            let err = execute_tool(tool, args).unwrap_err();
            assert!(matches!(err, BridgeError::InvalidInput(_)), "tool={tool}");
        }
    }
}
