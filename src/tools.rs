//! Shared tool registry and JSON execution dispatcher used by both MCP and Google A2A.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::core::{batch_benchmark, diff_words, evaluate_edit, BatchSample, DiffOptions};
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
                                "language": { "type": "string" }
                            }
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
    #[serde(default)]
    merge_gap_words: Option<usize>,
    #[serde(default)]
    context_words: Option<usize>,
    #[serde(default)]
    normalize_input: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvaluateEditArgs {
    draft: String,
    candidate: String,
    reference: String,
    #[serde(default)]
    merge_gap_words: Option<usize>,
    #[serde(default)]
    context_words: Option<usize>,
    #[serde(default)]
    normalize_input: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchBenchmarkArgs {
    samples: Vec<BatchSample>,
    #[serde(default)]
    merge_gap_words: Option<usize>,
    #[serde(default)]
    context_words: Option<usize>,
    #[serde(default)]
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
pub fn execute_tool(name: &str, args: Value) -> Result<Value, BridgeError> {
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
            let res = diff_words(&parsed.base, &parsed.edited, &opt);
            serde_json::to_value(res).map_err(BridgeError::from)
        }
        "evaluate_edit" => {
            let parsed: EvaluateEditArgs = serde_json::from_value(args)
                .map_err(|e| BridgeError::InvalidInput(format!("evaluate_edit arguments: {e}")))?;
            check_text_limit("draft", &parsed.draft)?;
            check_text_limit("candidate", &parsed.candidate)?;
            check_text_limit("reference", &parsed.reference)?;
            let opt = build_diff_options(
                parsed.merge_gap_words,
                parsed.context_words,
                parsed.normalize_input,
            );
            let res = evaluate_edit(&parsed.draft, &parsed.candidate, &parsed.reference, &opt);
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
            let res = batch_benchmark(&parsed.samples, &opt);
            serde_json::to_value(res).map_err(BridgeError::from)
        }
        unknown => Err(BridgeError::InvalidInput(format!(
            "unknown tool: {unknown}"
        ))),
    }
}
