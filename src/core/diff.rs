//! Multilingual word-boundary (Korean eojeol + English word) diff engine.
//!
//! Algorithm:
//! 1. Anchor unchanged lines using line-level Patience diff.
//! 2. Compute fine-grained character-level Myers diff inside changed line blocks.
//! 3. Expand every character delta symmetrically to word/eojeol boundaries until fixed point.
//! 4. Merge adjacent hunks separated by `<= merge_gap_words` unchanged words without crossing
//!    newlines or sentence boundaries.
//!
//! Guarantees verified by invariants and tests:
//! - Lossless roundtrip: `apply_hunks(base, &hunks) == Some(edited)`.
//! - Zero mid-word cuts: `boundary_violations(base, edited, &hunks)` is always empty.
//!
//! # Trailing newline handling
//!
//! With the default `DiffOptions::normalize_input = true`, [`crate::core::text::normalize`] strips
//! every trailing `\n` from both inputs. A file ending `"line\n"` and one ending `"line"` are
//! therefore treated as identical and produce zero hunks; no trailing-newline-only edit is
//! reported. Callers that need byte-exact sensitivity to the final newline must pass
//! `normalize_input = false`, in which case the trailing `\n` is preserved and surfaced as an
//! explicit hunk. Adding or removing only the final newline changes nothing but whitespace, so
//! that hunk is reported with `spacing_only == true` -- exactly like any other edit whose `old`
//! and `new` differ solely in whitespace. Normalization (P2-10) strips any leading UTF-8 BOM,
//! normalizes `\r\n`/`\r` to `\n`, and strips trailing `\n` without modifying inline whitespace, so
//! an inline spacing fix preserves its `spacing_only` verdict across `normalize_input` modes.
//!
//! # Bounded work
//!
//! At most [`MAX_HUNKS`] hunks are returned. When a pathological input would exceed that cap,
//! consecutive word-aligned spans are coalesced (never split), so the roundtrip guarantee is
//! preserved while the output stays bounded. `old_sentence` / `new_sentence` are truncated at a
//! Unicode scalar boundary to [`MAX_SENTENCE_CHARS`].
//!
//! Every loop that can grow with input size polls a [`RunLimits`] budget (wall-clock [`Deadline`]
//! plus a cooperative [`CancelToken`]) at least every [`CHECKPOINT_INTERVAL`] iterations. The
//! Patience/Myers recursion is additionally given the deadline through
//! `similar::capture_diff_slices_deadline`, so a pathological sequence diff aborts inside the
//! algorithm instead of running to completion. Passing [`RunLimits::none`] keeps the classic
//! fully deterministic behavior.

use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use similar::{capture_diff_slices_deadline, Algorithm, DiffOp, DiffTag};

use crate::core::text::{
    chars_nospace, ends_sentence, is_para_break, is_word, normalize, strip_ws, tokenize, CLOSERS,
    TERMINATORS,
};
use crate::error::BridgeError;

/// Maximum number of edit hunks produced by a single diff (bounded output memory).
pub const MAX_HUNKS: usize = 4096;
/// Maximum number of Unicode scalar values retained in `old_sentence` / `new_sentence`.
pub const MAX_SENTENCE_CHARS: usize = 1024;
/// Maximum number of Unicode scalar values retained in Markdown section headings.
pub const MAX_HEADING_CHARS: usize = 256;
/// Poll interval (in loop iterations) for the cooperative cancel/deadline budget inside core
/// algorithms. Keeps checks cheap on hot loops while bounding worst-case response latency.
pub const CHECKPOINT_INTERVAL: usize = 64;

/// Borrowed handle to a shared cooperative cancellation flag.
///
/// This is the same `&AtomicBool` mechanism A2A task cancellation uses, given a name and the
/// [`Deadline`] companion so core algorithms can accept one uniform budget object.
#[derive(Debug, Clone, Copy)]
pub struct CancelToken<'a> {
    flag: &'a AtomicBool,
}

impl<'a> CancelToken<'a> {
    /// Wraps a shared atomic cancellation flag.
    pub fn new(flag: &'a AtomicBool) -> Self {
        Self { flag }
    }

    /// Wraps an optional flag, collapsing `None` to "no token" so callers can forward options
    /// without branching.
    pub fn from_opt(flag: Option<&'a AtomicBool>) -> Option<Self> {
        flag.map(Self::new)
    }

    /// Returns `true` once cancellation has been requested.
    pub fn is_canceled(self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
}

/// Absolute wall-clock instant after which bounded work must stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deadline {
    at: Instant,
}

impl Deadline {
    /// Creates a deadline at `at`.
    pub fn at(at: Instant) -> Self {
        Self { at }
    }

    /// Creates a deadline `budget` from now, failing closed as immediately expired if
    /// `Instant::now() + budget` overflows.
    pub fn after(budget: Duration) -> Self {
        // Fail closed: an overflowing budget expires immediately rather than panicking or granting unbounded time.
        match Instant::now().checked_add(budget) {
            Some(at) => Self { at },
            None => Self { at: Instant::now() },
        }
    }

    /// Returns the time left until the deadline, or `None` once it has elapsed.
    pub fn remaining(self) -> Option<Duration> {
        let left = self.at.saturating_duration_since(Instant::now());
        (!left.is_zero()).then_some(left)
    }

    /// Returns `true` once the deadline has elapsed.
    pub fn is_expired(self) -> bool {
        self.remaining().is_none()
    }

    /// The raw instant this deadline resolves to.
    pub fn instant(self) -> Instant {
        self.at
    }
}

/// Combined execution budget: wall-clock [`Deadline`] plus a cooperative [`CancelToken`].
///
/// Both components are optional. `RunLimits::none()` is a budget that never trips, preserving the
/// classic deterministic behavior for pure callers and unit tests.
#[derive(Clone, Copy, Default)]
pub struct RunLimits<'a> {
    deadline: Option<Deadline>,
    cancel: Option<CancelToken<'a>>,
    secondary_cancel: Option<CancelToken<'a>>,
    on_batch_sample: Option<&'a (dyn Fn(usize) + Send + Sync)>,
}

impl fmt::Debug for RunLimits<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunLimits")
            .field("deadline", &self.deadline)
            .field("cancel", &self.cancel)
            .field("secondary_cancel", &self.secondary_cancel)
            .field("has_batch_hook", &self.on_batch_sample.is_some())
            .finish()
    }
}

impl<'a> RunLimits<'a> {
    /// A budget that can never expire and never cancels.
    pub fn none() -> Self {
        Self {
            deadline: None,
            cancel: None,
            secondary_cancel: None,
            on_batch_sample: None,
        }
    }

    /// Attaches a deadline (chainable).
    pub fn with_deadline(mut self, deadline: Option<Deadline>) -> Self {
        self.deadline = deadline;
        self
    }

    /// Attaches a cancellation token (chainable).
    pub fn with_cancel(mut self, cancel: Option<CancelToken<'a>>) -> Self {
        self.cancel = cancel;
        self
    }

    /// Attaches an additional cancellation token (e.g. server shutdown) checked alongside `cancel`.
    pub fn with_secondary_cancel(mut self, cancel: Option<CancelToken<'a>>) -> Self {
        self.secondary_cancel = cancel;
        self
    }

    /// Attaches an optional per-sample completion hook invoked by `batch_benchmark_with_limits`.
    #[doc(hidden)]
    pub fn with_batch_hook(mut self, hook: Option<&'a (dyn Fn(usize) + Send + Sync)>) -> Self {
        self.on_batch_sample = hook;
        self
    }

    /// Invokes the per-sample progress hook when attached (no-op otherwise).
    pub(crate) fn notify_batch_sample(&self, processed: usize) {
        if let Some(cb) = self.on_batch_sample {
            cb(processed);
        }
    }

    /// Builds a budget from the two optional components.
    pub fn new(deadline: Option<Deadline>, cancel: Option<CancelToken<'a>>) -> Self {
        Self {
            deadline,
            cancel,
            secondary_cancel: None,
            on_batch_sample: None,
        }
    }

    /// Returns `true` when cancellation has been requested.
    pub fn is_canceled(&self) -> bool {
        self.cancel.is_some_and(CancelToken::is_canceled)
            || self.secondary_cancel.is_some_and(CancelToken::is_canceled)
    }

    /// Returns `true` once the deadline has elapsed.
    pub fn is_expired(&self) -> bool {
        self.deadline.is_some_and(Deadline::is_expired)
    }

    /// Returns `true` when either cancellation or the deadline has tripped.
    pub fn should_stop(&self) -> bool {
        self.is_canceled() || self.is_expired()
    }

    /// Fails with [`BridgeError::Canceled`] / [`BridgeError::Timeout`] when the budget has tripped.
    pub fn check(&self) -> Result<(), BridgeError> {
        if self.is_canceled() {
            return Err(BridgeError::Canceled("task execution canceled".to_string()));
        }
        if self.is_expired() {
            return Err(BridgeError::Timeout(
                "diff/eval deadline exceeded".to_string(),
            ));
        }
        Ok(())
    }

    /// Deadline for `similar`'s own recursive algorithms (`None` when unbounded).
    pub fn similar_deadline(&self) -> Option<Instant> {
        self.deadline.map(Deadline::instant)
    }
}

/// Structural edit operation type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditKind {
    Insert,
    Delete,
    Replace,
}

/// Semantic edit granularity separating stylistic tweaks from full rewrites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditScale {
    Inline,
    Sentence,
    Paragraph,
}

/// Configuration for word-boundary diffing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffOptions {
    /// Merge two adjacent hunks when separated by at most this many unchanged words
    /// (never crosses sentence endings or newlines).
    #[serde(default = "default_merge_gap_words")]
    pub merge_gap_words: usize,
    /// Number of surrounding context words retained before and after each hunk.
    #[serde(default = "default_context_words")]
    pub context_words: usize,
    /// Normalize UTF-8 BOM / CRLF line endings before diffing.
    #[serde(default = "default_normalize_input")]
    pub normalize_input: bool,
}

fn default_merge_gap_words() -> usize {
    1
}

fn default_context_words() -> usize {
    3
}

fn default_normalize_input() -> bool {
    true
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            merge_gap_words: default_merge_gap_words(),
            context_words: default_context_words(),
            normalize_input: default_normalize_input(),
        }
    }
}

/// A single word-boundary-aligned edit pair between base and edited texts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditHunk {
    pub id: usize,
    pub kind: EditKind,
    pub scale: EditScale,
    /// True when `old` and `new` differ solely in whitespace (e.g. Korean spacing fix).
    pub spacing_only: bool,
    /// Zero-based paragraph index in base text.
    pub paragraph: usize,
    /// Nearest preceding Markdown `#` heading in base text, if any.
    pub section: Option<String>,
    /// Zero-based heading index in base text (disambiguates repeated heading titles).
    pub section_index: Option<usize>,
    /// Half-open Unicode scalar range `[start, end)` in base text.
    pub base_chars: [usize; 2],
    /// Half-open Unicode scalar range `[start, end)` in edited text.
    pub edited_chars: [usize; 2],
    pub old: String,
    pub new: String,
    pub old_sentence: String,
    pub new_sentence: String,
    pub ctx_before: String,
    pub ctx_after: String,
}

/// Aggregate statistics over a word-boundary diff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSummary {
    pub hunk_count: usize,
    pub inline: usize,
    pub sentence: usize,
    pub paragraph: usize,
    pub spacing_only: usize,
    pub insert: usize,
    pub delete: usize,
    pub replace: usize,
    pub base_chars_nospace: usize,
    pub edited_chars_nospace: usize,
    pub changed_base_chars_nospace: usize,
    pub changed_edited_chars_nospace: usize,
    /// Fraction of base non-space characters modified or replaced (0.0 ..= 1.0).
    pub edit_rate: f64,
    /// Fraction of base non-space characters preserved intact (0.0 ..= 1.0).
    pub preservation_rate: f64,
    /// Number of hunks per 1,000 base non-space characters (`None` if base has 0 non-space chars).
    pub hunks_per_1000_chars: Option<f64>,
    pub roundtrip_ok: bool,
    pub boundary_violation_count: usize,
}

/// Per-section heading statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SectionStat {
    pub index: Option<usize>,
    pub heading: Option<String>,
    pub base_chars_nospace: usize,
    pub hunk_count: usize,
    pub hunks_per_1000_chars: Option<f64>,
}

/// Complete output of `diff_words`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffResult {
    pub hunks: Vec<EditHunk>,
    pub summary: DiffSummary,
    pub sections: Vec<SectionStat>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    os: usize,
    oe: usize,
    ns: usize,
    ne: usize,
}

/// Maximum serialized byte size of a single tool result (bounded response memory).
pub const MAX_RESULT_BYTES: usize = 16 * 1024 * 1024;

/// Serializes `value` and rejects it when the encoded form exceeds [`MAX_RESULT_BYTES`].
pub(crate) fn check_result_bytes<T: Serialize>(value: &T) -> Result<(), BridgeError> {
    let encoded = serde_json::to_vec(value).map_err(BridgeError::from)?;
    if encoded.len() > MAX_RESULT_BYTES {
        return Err(BridgeError::PayloadTooLarge {
            limit: MAX_RESULT_BYTES,
            actual: encoded.len(),
        });
    }
    Ok(())
}

/// Computes a multilingual word-boundary diff with roundtrip verification and section statistics.
pub fn diff_words(base: &str, edited: &str, opt: &DiffOptions) -> DiffResult {
    match diff_words_with_limits(base, edited, opt, RunLimits::none()) {
        Ok(result) => result,
        // `RunLimits::none()` never trips, so this path is only reachable for oversized output.
        Err(_) => DiffResult {
            hunks: Vec::new(),
            summary: summarize(&[], base, edited, false, 0),
            sections: Vec::new(),
        },
    }
}

/// Cancellation-aware variant of [`diff_words`].
///
/// When `cancel` is set mid-computation, returns [`BridgeError::Canceled`] so a canceled A2A task
/// aborts work promptly instead of completing a stale result.
pub fn diff_words_with_cancel(
    base: &str,
    edited: &str,
    opt: &DiffOptions,
    cancel: Option<&AtomicBool>,
) -> Result<DiffResult, BridgeError> {
    let limits = RunLimits::none().with_cancel(CancelToken::from_opt(cancel));
    diff_words_with_limits(base, edited, opt, limits)
}

/// Deadline- and cancellation-aware variant of [`diff_words`].
///
/// The [`Deadline`] is propagated into the Patience/Myers recursion through
/// `similar::capture_diff_slices_deadline` and polled alongside the [`CancelToken`] at every
/// [`CHECKPOINT_INTERVAL`] iterations of the surrounding loops. The result is also rejected when
/// its serialized form would exceed [`MAX_RESULT_BYTES`].
pub fn diff_words_with_limits(
    base: &str,
    edited: &str,
    opt: &DiffOptions,
    limits: RunLimits<'_>,
) -> Result<DiffResult, BridgeError> {
    let base_owned;
    let edited_owned;
    let (base_ref, edited_ref) = if opt.normalize_input {
        base_owned = normalize(base);
        edited_owned = normalize(edited);
        (base_owned.as_str(), edited_owned.as_str())
    } else {
        (base, edited)
    };

    let (hunks, hunk_est_bytes) =
        diff_texts_raw_with_budget(base_ref, edited_ref, opt, limits, MAX_RESULT_BYTES)?;
    limits.check()?;
    let roundtrip_ok =
        apply_hunks_with_limits(base_ref, &hunks, limits)?.as_deref() == Some(edited_ref);
    let violations = boundary_violations_with_limits(base_ref, edited_ref, &hunks, limits)?;
    let summary = summarize(&hunks, base_ref, edited_ref, roundtrip_ok, violations.len());
    let sections = section_stats_with_budget(
        base_ref,
        &hunks,
        limits,
        MAX_RESULT_BYTES.saturating_sub(hunk_est_bytes),
    )?;

    let result = DiffResult {
        hunks,
        summary,
        sections,
    };
    check_result_bytes(&result)?;
    Ok(result)
}

/// Extracts word-boundary-aligned edit hunks without re-normalizing the inputs.
pub fn diff_texts_raw(base: &str, edited: &str, opt: &DiffOptions) -> Vec<EditHunk> {
    diff_texts_raw_with_limits(base, edited, opt, RunLimits::none()).unwrap_or_default()
}

/// Cancellation-aware variant of [`diff_texts_raw`].
pub fn diff_texts_raw_with_cancel(
    base: &str,
    edited: &str,
    opt: &DiffOptions,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<EditHunk>, BridgeError> {
    let limits = RunLimits::none().with_cancel(CancelToken::from_opt(cancel));
    diff_texts_raw_with_limits(base, edited, opt, limits)
}

/// Deadline- and cancellation-aware variant of [`diff_texts_raw`].
pub fn diff_texts_raw_with_limits(
    base: &str,
    edited: &str,
    opt: &DiffOptions,
    limits: RunLimits<'_>,
) -> Result<Vec<EditHunk>, BridgeError> {
    diff_texts_raw_with_budget(base, edited, opt, limits, MAX_RESULT_BYTES).map(|(h, _)| h)
}

fn diff_texts_raw_with_budget(
    base: &str,
    edited: &str,
    opt: &DiffOptions,
    limits: RunLimits<'_>,
    max_bytes: usize,
) -> Result<(Vec<EditHunk>, usize), BridgeError> {
    limits.check()?;
    let oc: Vec<char> = base.chars().collect();
    let nc: Vec<char> = edited.chars().collect();
    let raw = char_changes(base, edited, &oc, &nc, limits)?;
    let words = expand_to_words(&raw, &oc, &nc, limits)?;
    let merged = merge_gaps(&words, &oc, &nc, opt.merge_gap_words, limits)?;
    // Enforce the hard hunk cap while preserving the roundtrip guarantee by coalescing.
    let merged = bound_hunks(merged);

    let para_prefix = para_prefix(&oc, limits)?;
    let headings = headings_with_budget(&oc, limits, MAX_RESULT_BYTES)?;

    let mut out = Vec::with_capacity(merged.len());
    let mut est_bytes = 0usize;
    let mut old_sentences = BlockCursor::new();
    let mut new_sentences = BlockCursor::new();
    let mut paragraphs = BlockCursor::new();
    // Edits in one sentence share its word count.
    let mut counted: Option<((usize, usize), usize)> = None;
    for (i, sp) in merged.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let old: String = oc[sp.os..sp.oe].iter().collect();
        let new: String = nc[sp.ns..sp.ne].iter().collect();
        let kind = if sp.os == sp.oe {
            EditKind::Insert
        } else if sp.ns == sp.ne {
            EditKind::Delete
        } else {
            EditKind::Replace
        };
        let (ss, se) = sentence_bounds(&mut old_sentences, &oc, sp.os, sp.oe, limits)?;
        let (ts, te) = sentence_bounds(&mut new_sentences, &nc, sp.ns, sp.ne, limits)?;
        // Count words over the untruncated sentence span so long sentences are not misclassified.
        let old_sentence_words = match counted {
            Some((bounds, words)) if bounds == (ss, se) => words,
            _ => count_words_chars(&oc, ss, se, limits)?,
        };
        counted = Some(((ss, se), old_sentence_words));
        let old_sentence = truncate_chars(&oc, ss, se, MAX_SENTENCE_CHARS);
        let new_sentence = truncate_chars(&nc, ts, te, MAX_SENTENCE_CHARS);
        let scale = classify_with_limits(
            &mut paragraphs,
            &oc,
            sp,
            &old,
            &new,
            old_sentence_words,
            limits,
        )?;
        let section_index = section_of(&headings, sp.os);
        let section = section_index.map(|k| headings[k].1.clone());
        let ctx_b = ctx_before_with_limits(&oc, sp.os, opt.context_words, limits)?;
        let ctx_a = ctx_after_with_limits(&oc, sp.oe, opt.context_words, limits)?;
        // Enforce bounded cumulative allocation while building hunks so pathological inputs fail
        // immediately before accumulating multi-gigabyte vectors prior to `check_result_bytes`.
        est_bytes = est_bytes.saturating_add(
            old.len()
                + new.len()
                + old_sentence.len()
                + new_sentence.len()
                + ctx_b.len()
                + ctx_a.len()
                + section.as_deref().map_or(0, str::len)
                + 96,
        );
        if est_bytes > max_bytes {
            return Err(BridgeError::PayloadTooLarge {
                limit: MAX_RESULT_BYTES,
                actual: est_bytes,
            });
        }
        out.push(EditHunk {
            id: i + 1,
            kind,
            scale,
            spacing_only: old != new && strip_ws(&old) == strip_ws(&new),
            paragraph: para_prefix[sp.os],
            section,
            section_index,
            base_chars: [sp.os, sp.oe],
            edited_chars: [sp.ns, sp.ne],
            old,
            new,
            old_sentence: old_sentence.trim().to_string(),
            new_sentence: new_sentence.trim().to_string(),
            ctx_before: ctx_b,
            ctx_after: ctx_a,
        });
    }
    Ok((out, est_bytes))
}

/// Collects at most `max_chars` Unicode scalar values starting at `start`.
///
/// Slicing is performed on the pre-collected `char` buffer, so truncation is always on a scalar
/// boundary and can never panic on a multi-byte UTF-8 sequence.
fn truncate_chars(c: &[char], start: usize, end: usize, max_chars: usize) -> String {
    let end = end.min(start.saturating_add(max_chars)).min(c.len());
    let start = start.min(end);
    c[start..end].iter().collect()
}

/// Coalesces adjacent spans until at most [`MAX_HUNKS`] remain, preserving order and coverage.
fn bound_hunks(mut spans: Vec<Span>) -> Vec<Span> {
    if spans.len() <= MAX_HUNKS {
        return spans;
    }
    // Merge consecutive groups of `group` spans into a single span.
    let group = spans.len().div_ceil(MAX_HUNKS);
    let mut out = Vec::with_capacity(spans.len().div_ceil(group));
    let mut iter = spans.drain(..);
    while let Some(mut cur) = iter.next() {
        for _ in 1..group {
            match iter.next() {
                Some(next) => {
                    cur.oe = cur.oe.max(next.oe);
                    cur.ne = cur.ne.max(next.ne);
                }
                None => break,
            }
        }
        out.push(cur);
    }
    out
}

/// Applies `hunks` to `base` and reconstructs the edited text. Returns `None` if any hunk
/// range is out-of-order, out-of-bounds, or mismatches `base`.
pub fn apply_hunks(base: &str, hunks: &[EditHunk]) -> Option<String> {
    apply_hunks_with_limits(base, hunks, RunLimits::none())
        .ok()
        .flatten()
}

/// Limits-aware variant of [`apply_hunks`].
pub fn apply_hunks_with_limits(
    base: &str,
    hunks: &[EditHunk],
    limits: RunLimits<'_>,
) -> Result<Option<String>, BridgeError> {
    let oc: Vec<char> = base.chars().collect();
    let mut out = String::new();
    let mut cur = 0usize;
    for (i, h) in hunks.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let [s, e] = h.base_chars;
        if s < cur || s > e || e > oc.len() || oc[s..e].iter().collect::<String>() != h.old {
            return Ok(None);
        }
        out.extend(&oc[cur..s]);
        out.push_str(&h.new);
        cur = e;
    }
    out.extend(&oc[cur..]);
    Ok(Some(out))
}

/// Returns IDs of any hunks whose edges split the interior of a word/eojeol.
/// By construction of `diff_texts_raw`, this must always be empty.
pub fn boundary_violations(base: &str, edited: &str, hunks: &[EditHunk]) -> Vec<usize> {
    boundary_violations_with_limits(base, edited, hunks, RunLimits::none()).unwrap_or_default()
}

/// Limits-aware variant of [`boundary_violations`].
pub fn boundary_violations_with_limits(
    base: &str,
    edited: &str,
    hunks: &[EditHunk],
    limits: RunLimits<'_>,
) -> Result<Vec<usize>, BridgeError> {
    let oc: Vec<char> = base.chars().collect();
    let nc: Vec<char> = edited.chars().collect();
    let at_edge = |c: &[char], i: usize| i == 0 || i >= c.len();
    let left_ok = |c: &[char], s: usize| at_edge(c, s) || ws(c[s - 1]) || ws(c[s]);
    let right_ok = |c: &[char], e: usize| at_edge(c, e) || ws(c[e]) || ws(c[e - 1]);
    let mut bad = Vec::new();
    for (i, h) in hunks.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let [os, oe] = h.base_chars;
        let [ns, ne] = h.edited_chars;
        let in_range = oe <= oc.len() && ne <= nc.len() && os <= oe && ns <= ne;
        if !in_range
            || !left_ok(&oc, os)
            || !right_ok(&oc, oe)
            || !left_ok(&nc, ns)
            || !right_ok(&nc, ne)
        {
            bad.push(h.id);
        }
    }
    Ok(bad)
}

/// Summarizes hunk distributions, edit rate, and preservation rate.
pub fn summarize(
    hunks: &[EditHunk],
    base: &str,
    edited: &str,
    roundtrip_ok: bool,
    boundary_violation_count: usize,
) -> DiffSummary {
    let count = |pred: &dyn Fn(&EditHunk) -> bool| hunks.iter().filter(|h| pred(h)).count();
    let base_chars = chars_nospace(base);
    let edited_chars = chars_nospace(edited);
    let changed_base: usize = hunks.iter().map(|h| chars_nospace(&h.old)).sum();
    let changed_edited: usize = hunks.iter().map(|h| chars_nospace(&h.new)).sum();

    let (edit_rate, preservation_rate) = if base_chars == 0 {
        if edited_chars == 0 {
            (0.0, 1.0)
        } else {
            (1.0, 0.0)
        }
    } else {
        // Account for both modified base characters and pure insertions relative to base length.
        let untouched = base_chars.saturating_sub(changed_base);
        let pres = round4(untouched as f64 / base_chars as f64);
        let er = if changed_base == 0 && changed_edited > 0 {
            round4((changed_edited as f64 / base_chars as f64).min(1.0))
        } else {
            round4(1.0 - pres)
        };
        (er, pres)
    };

    DiffSummary {
        hunk_count: hunks.len(),
        inline: count(&|h| h.scale == EditScale::Inline),
        sentence: count(&|h| h.scale == EditScale::Sentence),
        paragraph: count(&|h| h.scale == EditScale::Paragraph),
        spacing_only: count(&|h| h.spacing_only),
        insert: count(&|h| h.kind == EditKind::Insert),
        delete: count(&|h| h.kind == EditKind::Delete),
        replace: count(&|h| h.kind == EditKind::Replace),
        base_chars_nospace: base_chars,
        edited_chars_nospace: edited_chars,
        changed_base_chars_nospace: changed_base,
        changed_edited_chars_nospace: changed_edited,
        edit_rate,
        preservation_rate,
        hunks_per_1000_chars: per_1000(hunks.len(), base_chars),
        roundtrip_ok,
        boundary_violation_count,
    }
}

/// Computes per-heading body character counts and hunk densities.
pub fn section_stats(base: &str, hunks: &[EditHunk]) -> Vec<SectionStat> {
    section_stats_with_limits(base, hunks, RunLimits::none()).unwrap_or_default()
}

/// Deadline- and cancellation-aware variant of [`section_stats`].
pub fn section_stats_with_limits(
    base: &str,
    hunks: &[EditHunk],
    limits: RunLimits<'_>,
) -> Result<Vec<SectionStat>, BridgeError> {
    section_stats_with_budget(base, hunks, limits, MAX_RESULT_BYTES)
}

fn section_stats_with_budget(
    base: &str,
    hunks: &[EditHunk],
    limits: RunLimits<'_>,
    max_bytes: usize,
) -> Result<Vec<SectionStat>, BridgeError> {
    let oc: Vec<char> = base.chars().collect();
    let hs = headings_with_budget(&oc, limits, max_bytes)?;
    let mut segs: Vec<(Option<usize>, usize, usize)> = Vec::new();
    let first = hs.first().map_or(oc.len(), |h| h.0);
    if first > 0 {
        segs.push((None, 0, first));
    }
    for (k, (start, _)) in hs.iter().enumerate() {
        if k % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let line_end = oc[*start..]
            .iter()
            .position(|&c| c == '\n')
            .map_or(oc.len(), |p| start + p);
        let next = hs.get(k + 1).map_or(oc.len(), |h| h.0);
        segs.push((Some(k), line_end, next));
    }
    let mut hunk_counts: std::collections::HashMap<Option<usize>, usize> =
        std::collections::HashMap::new();
    for (i, h) in hunks.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        *hunk_counts.entry(h.section_index).or_insert(0) += 1;
    }
    let mut out = Vec::with_capacity(segs.len());
    let mut est_bytes = 0usize;
    for (i, (idx, a, b)) in segs.into_iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let heading = idx.map(|k| hs[k].1.clone());
        est_bytes = est_bytes.saturating_add(heading.as_deref().map_or(0, str::len) + 96);
        if est_bytes > max_bytes {
            return Err(BridgeError::PayloadTooLarge {
                limit: MAX_RESULT_BYTES,
                actual: est_bytes,
            });
        }
        let chars = oc[a..b].iter().filter(|c| !c.is_whitespace()).count();
        let n = hunk_counts.get(&idx).copied().unwrap_or(0);
        out.push(SectionStat {
            index: idx,
            heading,
            base_chars_nospace: chars,
            hunk_count: n,
            hunks_per_1000_chars: per_1000(n, chars),
        });
    }
    Ok(out)
}

pub fn per_1000(n: usize, chars: usize) -> Option<f64> {
    if chars == 0 {
        return None;
    }
    let v = n as f64 * 1000.0 / chars as f64;
    Some((v * 1000.0).round() / 1000.0)
}

pub(crate) fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn section_of(headings: &[(usize, String)], at: usize) -> Option<usize> {
    headings.iter().rposition(|(start, _)| *start < at)
}

fn char_changes(
    base: &str,
    edited: &str,
    oc: &[char],
    nc: &[char],
    limits: RunLimits<'_>,
) -> Result<Vec<Span>, BridgeError> {
    limits.check()?;
    let ol: Vec<&str> = base.split_inclusive('\n').collect();
    let nl: Vec<&str> = edited.split_inclusive('\n').collect();
    let ol_start = line_starts(&ol, limits)?;
    let nl_start = line_starts(&nl, limits)?;
    // The absolute deadline is handed straight to `similar`, so its recursive Patience/Myers
    // implementations bail out internally instead of running to completion on pathological input.
    let deadline = limits.similar_deadline();
    let line_ops = capture_diff_slices_deadline(Algorithm::Patience, &ol, &nl, deadline);
    let mut out = Vec::new();
    for (k, (o, n)) in cursor_changes(&line_ops, limits)?.into_iter().enumerate() {
        if k % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let (a, b) = (ol_start[o.start], ol_start[o.end]);
        let (c, d) = (nl_start[n.start], nl_start[n.end]);
        let ops = capture_diff_slices_deadline(Algorithm::Myers, &oc[a..b], &nc[c..d], deadline);
        for (j, (x, y)) in cursor_changes(&ops, limits)?.into_iter().enumerate() {
            if j % CHECKPOINT_INTERVAL == 0 {
                limits.check()?;
            }
            out.push(Span {
                os: a + x.start,
                oe: a + x.end,
                ns: c + y.start,
                ne: c + y.end,
            });
        }
    }
    Ok(out)
}

fn line_starts(lines: &[&str], limits: RunLimits<'_>) -> Result<Vec<usize>, BridgeError> {
    let mut v = Vec::with_capacity(lines.len() + 1);
    let mut acc = 0usize;
    for (i, l) in lines.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        v.push(acc);
        acc += l.chars().count();
    }
    v.push(acc);
    Ok(v)
}

/// Tracks sequential cursor positions across diff ops so opposite-side indices never drift
/// on pure insert/delete ops produced by Patience diff.
type SpanPairs = Vec<(Range<usize>, Range<usize>)>;

fn cursor_changes(ops: &[DiffOp], limits: RunLimits<'_>) -> Result<SpanPairs, BridgeError> {
    let (mut oi, mut ni) = (0usize, 0usize);
    let mut out: Vec<(Range<usize>, Range<usize>)> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let (tag, o, n) = op.as_tag_tuple();
        let (or, nr) = (oi..oi + o.len(), ni..ni + n.len());
        oi = or.end;
        ni = nr.end;
        if tag == DiffTag::Equal {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.0.end == or.start && last.1.end == nr.start => {
                last.0.end = or.end;
                last.1.end = nr.end;
            }
            _ => out.push((or, nr)),
        }
    }
    Ok(out)
}

fn ws(c: char) -> bool {
    c.is_whitespace()
}

fn glue_left(s: &Span, oc: &[char], nc: &[char]) -> bool {
    if s.os == 0 || ws(oc[s.os - 1]) {
        return false;
    }
    (s.oe > s.os && !ws(oc[s.os]))
        || (s.ne > s.ns && !ws(nc[s.ns]))
        || (s.oe == s.os && s.os < oc.len() && !ws(oc[s.os]))
        || (s.ne == s.ns && s.ns < nc.len() && !ws(nc[s.ns]))
}

fn glue_right(s: &Span, oc: &[char], nc: &[char]) -> bool {
    if s.oe >= oc.len() || ws(oc[s.oe]) {
        return false;
    }
    (s.oe > s.os && !ws(oc[s.oe - 1]))
        || (s.ne > s.ns && !ws(nc[s.ne - 1]))
        || (s.oe == s.os && s.os > 0 && !ws(oc[s.os - 1]))
        || (s.ne == s.ns && s.ns > 0 && !ws(nc[s.ns - 1]))
}

fn expand_to_words(
    raw: &[Span],
    oc: &[char],
    nc: &[char],
    limits: RunLimits<'_>,
) -> Result<Vec<Span>, BridgeError> {
    let mut left: Vec<Span> = Vec::with_capacity(raw.len());
    for (i, &sp) in raw.iter().enumerate() {
        // The fixed-point expansion below can walk many characters; poll both loops often so a
        // pathological run of contiguous non-whitespace never blocks cancel/deadline handling.
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let mut cur = sp;
        let mut steps = 0usize;
        while glue_left(&cur, oc, nc) {
            steps += 1;
            if steps % CHECKPOINT_INTERVAL == 0 {
                limits.check()?;
            }
            let prev_end = left.last().map_or(0, |p| p.oe);
            if cur.os > prev_end {
                cur.os -= 1;
                cur.ns -= 1;
            } else if let Some(p) = left.pop() {
                cur.os = p.os;
                cur.ns = p.ns;
            } else {
                break;
            }
        }
        left.push(cur);
    }

    let mut out: Vec<Span> = Vec::with_capacity(left.len());
    let mut i = 0usize;
    let mut steps = 0usize;
    while i < left.len() {
        steps += 1;
        if steps % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let mut cur = left[i];
        i += 1;
        loop {
            let mut changed = false;
            while glue_right(&cur, oc, nc) {
                steps += 1;
                if steps % CHECKPOINT_INTERVAL == 0 {
                    limits.check()?;
                }
                let next_start = left.get(i).map_or(oc.len(), |n| n.os);
                if cur.oe < next_start {
                    cur.oe += 1;
                    cur.ne += 1;
                } else if let Some(n) = left.get(i) {
                    cur.oe = n.oe;
                    cur.ne = n.ne;
                    i += 1;
                } else {
                    break;
                }
                changed = true;
            }
            while let Some(n) = left.get(i) {
                if n.os <= cur.oe {
                    cur.oe = cur.oe.max(n.oe);
                    cur.ne = cur.ne.max(n.ne);
                    i += 1;
                    changed = true;
                } else {
                    break;
                }
            }
            if !changed {
                break;
            }
        }
        out.push(cur);
    }
    Ok(out)
}

fn merge_gaps(
    spans: &[Span],
    oc: &[char],
    nc: &[char],
    max_gap_words: usize,
    limits: RunLimits<'_>,
) -> Result<Vec<Span>, BridgeError> {
    let mut out: Vec<Span> = Vec::with_capacity(spans.len());
    for (i, &sp) in spans.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        if let Some(last) = out.last_mut() {
            let gap: String = oc[last.oe..sp.os].iter().collect();
            let left_ends = last_word_ends_sentence(oc, last.os, last.oe)
                || last_word_ends_sentence(nc, last.ns, last.ne);
            if !left_ends && gap_mergeable(&gap, max_gap_words) {
                last.oe = sp.oe;
                last.ne = sp.ne;
                continue;
            }
        }
        out.push(sp);
    }
    Ok(out)
}

/// Whether the last word of `c[s..e]` ends a sentence. Reads backwards from `e`, so growing a
/// merged span does not re-read the text already merged into it.
fn last_word_ends_sentence(c: &[char], s: usize, e: usize) -> bool {
    let mut end = e;
    while end > s && ws(c[end - 1]) {
        end -= 1;
    }
    let mut start = end;
    while start > s && !ws(c[start - 1]) {
        start -= 1;
    }
    let word: String = c[start..end].iter().collect();
    ends_sentence(&word)
}

fn gap_mergeable(gap: &str, max_words: usize) -> bool {
    if gap.contains('\n') {
        return false;
    }
    let mut words = 0usize;
    for t in tokenize(gap) {
        if is_word(t) {
            if ends_sentence(t) {
                return false;
            }
            words += 1;
        }
    }
    words <= max_words
}

fn word_before_ends(c: &[char], i: usize) -> bool {
    let mut j = i;
    while j > 0 && CLOSERS.contains(&c[j - 1]) {
        j -= 1;
    }
    j > 0 && TERMINATORS.contains(&c[j - 1])
}

/// Finds the block (sentence or paragraph) around each span of a list visited in ascending order.
///
/// Every span used to walk to both block edges on its own, which is quadratic when one block holds
/// thousands of edits. The previous answer is reused instead: the backward walk stops where the
/// previous one started, and the forward walk is skipped while the span ends inside the same block.
struct BlockCursor {
    /// `(span start, span end, block start, block end)` of the previous lookup.
    prev: Option<(usize, usize, usize, usize)>,
}

impl BlockCursor {
    const fn new() -> Self {
        Self { prev: None }
    }

    /// `starts_at(i)` says a block starts at `i > 0`; `ends_at(i)` says one ends at `i < len`.
    fn bounds(
        &mut self,
        len: usize,
        s0: usize,
        e0: usize,
        starts_at: impl Fn(usize) -> bool,
        ends_at: impl Fn(usize) -> bool,
        limits: RunLimits<'_>,
    ) -> Result<(usize, usize), BridgeError> {
        let prev = self.prev.filter(|&(ps, pe, _, _)| ps <= s0 && pe <= e0);
        let mut steps = 0usize;
        let mut s = s0;
        while s > 0 {
            if let Some((prev_s0, _, start, _)) = prev {
                if s == prev_s0 {
                    s = start;
                    break;
                }
            }
            if starts_at(s) {
                break;
            }
            steps += 1;
            if steps % CHECKPOINT_INTERVAL == 0 {
                limits.check()?;
            }
            s -= 1;
        }
        let mut e = e0;
        match prev {
            Some((_, _, _, end)) if e0 <= end => e = end,
            _ => {
                while e < len && !ends_at(e) {
                    steps += 1;
                    if steps % CHECKPOINT_INTERVAL == 0 {
                        limits.check()?;
                    }
                    e += 1;
                }
            }
        }
        self.prev = Some((s0, e0, s, e));
        Ok((s, e))
    }
}

/// A sentence ends at a newline or at whitespace that follows a terminator.
fn sentence_break(c: &[char], i: usize) -> bool {
    c[i] == '\n' || (ws(c[i]) && word_before_ends(c, i))
}

fn sentence_bounds(
    cursor: &mut BlockCursor,
    c: &[char],
    s0: usize,
    e0: usize,
    limits: RunLimits<'_>,
) -> Result<(usize, usize), BridgeError> {
    cursor.bounds(
        c.len(),
        s0,
        e0,
        |i| sentence_break(c, i - 1),
        |i| sentence_break(c, i),
        limits,
    )
}

/// Whether `c[s0..e0]` is all the text of its paragraph, ignoring surrounding whitespace.
fn covers_paragraph(
    cursor: &mut BlockCursor,
    c: &[char],
    s0: usize,
    e0: usize,
    limits: RunLimits<'_>,
) -> Result<bool, BridgeError> {
    let (s, e) = cursor.bounds(
        c.len(),
        s0,
        e0,
        |i| i >= 2 && c[i - 1] == '\n' && c[i - 2] == '\n',
        |i| i + 1 < c.len() && c[i] == '\n' && c[i + 1] == '\n',
        limits,
    )?;
    Ok(c[s..s0].iter().all(|&ch| ws(ch)) && c[e0..e].iter().all(|&ch| ws(ch)))
}

fn para_prefix(c: &[char], limits: RunLimits<'_>) -> Result<Vec<usize>, BridgeError> {
    let mut out = Vec::with_capacity(c.len() + 1);
    let mut count = 0usize;
    let mut nl_in_run = 0usize;
    let mut counted_run = false;
    for (i, &ch) in c.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        out.push(count);
        if ws(ch) {
            if ch == '\n' {
                nl_in_run += 1;
                if nl_in_run >= 2 && !counted_run {
                    count += 1;
                    counted_run = true;
                }
            }
        } else {
            nl_in_run = 0;
            counted_run = false;
        }
    }
    out.push(count);
    Ok(out)
}

fn count_words_chars(
    c: &[char],
    s: usize,
    e: usize,
    limits: RunLimits<'_>,
) -> Result<usize, BridgeError> {
    let mut words = 0usize;
    let mut in_word = false;
    for (i, &ch) in c[s..e].iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let is_w = !ch.is_whitespace();
        if is_w && !in_word {
            words += 1;
        }
        in_word = is_w;
    }
    Ok(words)
}

fn classify_with_limits(
    paragraphs: &mut BlockCursor,
    oc: &[char],
    sp: &Span,
    old: &str,
    new: &str,
    old_sentence_words: usize,
    limits: RunLimits<'_>,
) -> Result<EditScale, BridgeError> {
    let has_break = |s: &str| tokenize(s).iter().any(|t| is_para_break(t));
    if has_break(old) || has_break(new) {
        return Ok(EditScale::Paragraph);
    }
    let old_toks = tokenize(old);
    let new_toks = tokenize(new);
    let ow = old_toks.iter().filter(|t| is_word(t)).count();
    if sp.oe > sp.os && ow >= 3 && covers_paragraph(paragraphs, oc, sp.os, sp.oe, limits)? {
        return Ok(EditScale::Paragraph);
    }
    let ot = old_toks.iter().filter(|t| ends_sentence(t)).count();
    let nt = new_toks.iter().filter(|t| ends_sentence(t)).count();
    if ot != nt || ot >= 2 || nt >= 2 {
        return Ok(EditScale::Sentence);
    }
    if ow >= 3 && ow * 10 >= old_sentence_words.max(1) * 6 {
        return Ok(EditScale::Sentence);
    }
    Ok(EditScale::Inline)
}

fn headings_with_budget(
    c: &[char],
    limits: RunLimits<'_>,
    max_bytes: usize,
) -> Result<Vec<(usize, String)>, BridgeError> {
    let mut out = Vec::new();
    let mut est_bytes = 0usize;
    let mut i = 0usize;
    let mut steps = 0usize;
    while i < c.len() {
        steps += 1;
        if steps % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let start = i;
        while i < c.len() && c[i] != '\n' {
            steps += 1;
            if steps % CHECKPOINT_INTERVAL == 0 {
                limits.check()?;
            }
            i += 1;
        }
        if c.get(start) == Some(&'#') {
            let heading = truncate_chars(c, start, i, MAX_HEADING_CHARS)
                .trim()
                .to_string();
            est_bytes = est_bytes.saturating_add(heading.len() + 96);
            if est_bytes > max_bytes {
                return Err(BridgeError::PayloadTooLarge {
                    limit: MAX_RESULT_BYTES,
                    actual: est_bytes,
                });
            }
            out.push((start, heading));
        }
        i += 1;
    }
    Ok(out)
}

const CTX_WINDOW: usize = 400;

fn ctx_before_with_limits(
    c: &[char],
    at: usize,
    n_words: usize,
    limits: RunLimits<'_>,
) -> Result<String, BridgeError> {
    limits.check()?;
    let from = at.saturating_sub(CTX_WINDOW);
    let s: String = c[from..at].iter().collect();
    let s = s.rsplit("\n\n").next().unwrap_or("");
    let toks = tokenize(s);
    let mut words = 0usize;
    let mut k = toks.len();
    while k > 0 && words < n_words {
        k -= 1;
        words += usize::from(is_word(toks[k]));
    }
    Ok(toks[k..].concat().trim().to_string())
}

fn ctx_after_with_limits(
    c: &[char],
    at: usize,
    n_words: usize,
    limits: RunLimits<'_>,
) -> Result<String, BridgeError> {
    limits.check()?;
    let to = (at + CTX_WINDOW).min(c.len());
    let s: String = c[at..to].iter().collect();
    let s = s.split("\n\n").next().unwrap_or("");
    let toks = tokenize(s);
    let mut words = 0usize;
    let mut k = 0usize;
    while k < toks.len() && words < n_words {
        words += usize::from(is_word(toks[k]));
        k += 1;
    }
    Ok(toks[..k].concat().trim().to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn pairs(r: &DiffResult) -> Vec<(&str, &str)> {
        r.hunks
            .iter()
            .map(|h| (h.old.as_str(), h.new.as_str()))
            .collect()
    }

    #[test]
    fn identity_produces_zero_hunks_and_full_preservation() {
        let text = "## Section 1\n\n자료를 세 갈래로 나누었다. All checks passed.";
        let res = diff_words(text, text, &DiffOptions::default());
        assert!(res.hunks.is_empty());
        assert!(res.summary.roundtrip_ok);
        assert_eq!(res.summary.boundary_violation_count, 0);
        assert_eq!(res.summary.edit_rate, 0.0);
        assert_eq!(res.summary.preservation_rate, 1.0);
    }

    #[test]
    fn korean_spacing_and_partial_eojeol_edits_align_to_word_boundaries() {
        let a = "8건이 모두 같았다. 갈래로나누었다.";
        let b = "8건이 모두 동일하였다. 갈래로 나누었다.";
        let res = diff_words(a, b, &DiffOptions::default());
        assert_eq!(
            pairs(&res),
            vec![
                ("같았다.", "동일하였다."),
                ("갈래로나누었다.", "갈래로 나누었다.")
            ]
        );
        assert!(!res.hunks[0].spacing_only);
        assert!(res.hunks[1].spacing_only);
        assert!(res.summary.roundtrip_ok);
        assert_eq!(res.summary.boundary_violation_count, 0);
    }

    #[test]
    fn fixed_point_expansion_prevents_mid_word_splits() {
        let a = "채택되면 좋다.";
        let b = "만일 이 기획이 채택되다면 좋다.";
        let res = diff_words(a, b, &DiffOptions::default());
        assert_eq!(pairs(&res), vec![("채택되면", "만일 이 기획이 채택되다면")]);
        assert!(res.summary.roundtrip_ok);
        assert_eq!(res.summary.boundary_violation_count, 0);
    }

    #[test]
    fn english_and_bilingual_inline_edits_preserve_context() {
        let a = "The latency was high during peak load. 응답 시간이 길었다.";
        let b = "The latency stayed low during peak load. 응답 시간이 짧았다.";
        let res = diff_words(a, b, &DiffOptions::default());
        assert_eq!(
            pairs(&res),
            vec![("was high", "stayed low"), ("길었다.", "짧았다.")]
        );
        assert!(res.summary.roundtrip_ok);
        assert_eq!(res.summary.boundary_violation_count, 0);
        assert_eq!(res.hunks[0].ctx_before, "The latency");
    }

    #[test]
    fn no_merge_across_sentence_or_newline() {
        let res = diff_words(
            "가는 했다. 나는 했다.",
            "가는 하였다. 나는 하였다.",
            &DiffOptions::default(),
        );
        assert_eq!(res.hunks.len(), 2);
        let res_nl = diff_words(
            "first line old\nsecond line old",
            "first line new\nsecond line new",
            &DiffOptions::default(),
        );
        assert_eq!(res_nl.hunks.len(), 2);
    }

    #[test]
    fn hunk_count_is_capped_and_roundtrip_still_holds() {
        // Build far more than MAX_HUNKS isolated one-word edits (merge_gap_words = 0 keeps them
        // separate because each gap holds one unchanged word).
        let n = MAX_HUNKS + 1000;
        let mut base = String::new();
        let mut edited = String::new();
        for i in 0..n {
            base.push_str(&format!("old{i} keep{i} "));
            edited.push_str(&format!("new{i} keep{i} "));
        }
        let opt = DiffOptions {
            merge_gap_words: 0,
            ..DiffOptions::default()
        };
        let res = diff_words(&base, &edited, &opt);
        assert!(res.hunks.len() <= MAX_HUNKS, "hunks={}", res.hunks.len());
        assert!(res.summary.roundtrip_ok);
        assert_eq!(res.summary.boundary_violation_count, 0);
        assert_eq!(
            apply_hunks(&base, &res.hunks).as_deref(),
            Some(edited.as_str())
        );
    }

    #[test]
    fn sentence_fields_are_char_bounded_on_utf8_boundaries() {
        let filler = "가나다 ".repeat(300);
        let base = format!("OLD {filler}끝.");
        let edited = format!("NEW {filler}끝.");
        let res = diff_words(&base, &edited, &DiffOptions::default());
        assert_eq!(res.hunks.len(), 1);
        let h = &res.hunks[0];
        assert!(h.old_sentence.chars().count() <= MAX_SENTENCE_CHARS);
        assert!(h.new_sentence.chars().count() <= MAX_SENTENCE_CHARS);
        // Re-encoding must be lossless (no replacement chars from mid-scalar truncation).
        assert!(!h.old_sentence.contains('\u{fffd}'));
        assert!(res.summary.roundtrip_ok);
    }

    #[test]
    fn trailing_newline_is_ignored_by_default_but_visible_without_normalization() {
        let a = "첫 줄\n둘째 줄";
        let b = "첫 줄\n둘째 줄\n";
        let normalized = diff_words(a, b, &DiffOptions::default());
        assert!(normalized.hunks.is_empty());

        let raw_opt = DiffOptions {
            normalize_input: false,
            ..DiffOptions::default()
        };
        let raw = diff_words(a, b, &raw_opt);
        assert_eq!(raw.hunks.len(), 1);
        assert!(raw.summary.roundtrip_ok);
        assert_eq!(apply_hunks(a, &raw.hunks).as_deref(), Some(b));
    }

    #[test]
    fn cooperative_cancel_aborts_diff() {
        let flag = AtomicBool::new(true);
        let err = diff_words_with_cancel("a b c", "a d c", &DiffOptions::default(), Some(&flag))
            .unwrap_err();
        assert!(matches!(err, BridgeError::Canceled(_)));

        // A non-canceled flag changes nothing.
        let live = AtomicBool::new(false);
        let ok = diff_words_with_cancel("a b c", "a d c", &DiffOptions::default(), Some(&live));
        assert!(ok.is_ok());
    }

    #[test]
    fn empty_base_insertion_roundtrips() {
        let res = diff_words("", "새 문장입니다.", &DiffOptions::default());
        assert_eq!(res.hunks.len(), 1);
        assert_eq!(res.hunks[0].kind, EditKind::Insert);
        assert!(res.summary.roundtrip_ok);
        assert_eq!(res.summary.edit_rate, 1.0);
        assert_eq!(res.summary.preservation_rate, 0.0);
    }

    #[test]
    fn heading_length_is_bounded_to_prevent_multiplication_oom() {
        let huge_heading = format!("# {}", "제목".repeat(1000));
        let base = format!("{huge_heading}\n\nalpha one keep beta one");
        let edited = format!("{huge_heading}\n\nalpha two keep beta two");
        let res = diff_words(&base, &edited, &DiffOptions::default());
        assert_eq!(res.hunks.len(), 2);
        for h in &res.hunks {
            let sec = h.section.as_deref().unwrap();
            assert!(sec.chars().count() <= MAX_HEADING_CHARS);
        }
    }

    #[test]
    fn excessive_heading_count_fails_before_full_section_allocation() {
        let many_headings = "#\n".repeat(300_000);
        let err = diff_words_with_limits(
            &many_headings,
            "",
            &DiffOptions::default(),
            RunLimits::none(),
        )
        .unwrap_err();
        assert!(
            matches!(err, BridgeError::PayloadTooLarge { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn long_sentence_uses_full_word_count_for_scale_classification() {
        // 200 changed 2-letter words (600 chars) + 400 unchanged 7-letter words (3200 chars):
        // truncated <=1024-char prefix sees ~200/253 (79% >= 60%, false Sentence),
        // while untruncated sentence sees 200/600 (33.3% < 60%, true Inline).
        let changed_old: Vec<String> = (0..200)
            .map(|i| {
                let a = (b'a' + (i / 26) as u8) as char;
                let b = (b'a' + (i % 26) as u8) as char;
                format!("{a}{b}")
            })
            .collect();
        let changed_new: Vec<String> = (0..200)
            .map(|i| {
                let a = (b'A' + (i / 26) as u8) as char;
                let b = (b'A' + (i % 26) as u8) as char;
                format!("{a}{b}")
            })
            .collect();
        let tail_words: Vec<String> = (0..400)
            .map(|i| {
                let c1 = (b'a' + ((i / 26) % 26) as u8) as char;
                let c2 = (b'a' + (i % 26) as u8) as char;
                format!("tailk{c1}{c2}")
            })
            .collect();
        let tail = tail_words.join(" ");
        let base = format!("{} {tail}.", changed_old.join(" "));
        let edited = format!("{} {tail}.", changed_new.join(" "));
        let res = diff_words(&base, &edited, &DiffOptions::default());
        assert_eq!(res.hunks.len(), 1);
        assert!(res.hunks[0].old_sentence.chars().count() <= MAX_SENTENCE_CHARS);
        assert_eq!(res.hunks[0].scale, EditScale::Inline);
    }

    // The per-span walks the cursor replaced, kept as the reference answer.
    fn sentence_bounds_with_limits(
        c: &[char],
        s0: usize,
        e0: usize,
        limits: RunLimits<'_>,
    ) -> Result<(usize, usize), BridgeError> {
        let mut s = s0;
        let mut steps = 0usize;
        while s > 0 {
            steps += 1;
            if steps % CHECKPOINT_INTERVAL == 0 {
                limits.check()?;
            }
            let p = c[s - 1];
            if p == '\n' || (ws(p) && word_before_ends(c, s - 1)) {
                break;
            }
            s -= 1;
        }
        let mut e = e0;
        let range_ends = e0 > s0 && (e0 == c.len() || ws(c[e0])) && word_before_ends(c, e0);
        if !range_ends {
            while e < c.len() {
                steps += 1;
                if steps % CHECKPOINT_INTERVAL == 0 {
                    limits.check()?;
                }
                let ch = c[e];
                if ch == '\n' || (ws(ch) && word_before_ends(c, e)) {
                    break;
                }
                e += 1;
            }
        }
        Ok((s, e))
    }

    fn paragraph_text_with_limits(
        c: &[char],
        s0: usize,
        e0: usize,
        limits: RunLimits<'_>,
    ) -> Result<String, BridgeError> {
        let is_break_at = |i: usize| i + 1 < c.len() && c[i] == '\n' && c[i + 1] == '\n';
        let mut s = s0;
        let mut steps = 0usize;
        while s > 0 && !(s >= 2 && c[s - 1] == '\n' && c[s - 2] == '\n') {
            steps += 1;
            if steps % CHECKPOINT_INTERVAL == 0 {
                limits.check()?;
            }
            s -= 1;
        }
        let mut e = e0;
        while e < c.len() && !is_break_at(e) {
            steps += 1;
            if steps % CHECKPOINT_INTERVAL == 0 {
                limits.check()?;
            }
            e += 1;
        }
        Ok(c[s..e].iter().collect::<String>().trim().to_string())
    }

    fn ends_with_sentence(s: &str) -> bool {
        tokenize(s)
            .iter()
            .rev()
            .find(|t| is_word(t))
            .is_some_and(|t| ends_sentence(t))
    }

    /// Small xorshift generator: fixed seeds, no dependency.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % n as u64).unwrap_or(0)
        }
    }

    fn random_text(rng: &mut Rng) -> Vec<char> {
        const PARTS: &[&str] = &[
            "가", "나다.", "word", "end.", "왜?", "네!\"", "(끝.)", "다.」", " ", "  ", "\t", "\n",
            "\n\n", "\n\n\n", " \n", "3.5", ".", ")", "\u{3000}", "a",
        ];
        let n = 1 + rng.below(24);
        (0..n)
            .flat_map(|_| PARTS[rng.below(PARTS.len())].chars())
            .collect()
    }

    #[test]
    fn block_cursor_matches_the_per_span_walk() -> Result<(), BridgeError> {
        let limits = RunLimits::none();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..600 {
            let c = random_text(&mut rng);
            // Every single span, looked up on its own.
            for s in 0..=c.len() {
                for e in s..=c.len() {
                    let text: String = c[s..e].iter().collect();
                    assert_eq!(
                        sentence_bounds(&mut BlockCursor::new(), &c, s, e, limits)?,
                        sentence_bounds_with_limits(&c, s, e, limits)?,
                        "{c:?} {s}..{e}"
                    );
                    assert_eq!(
                        covers_paragraph(&mut BlockCursor::new(), &c, s, e, limits)?,
                        paragraph_text_with_limits(&c, s, e, limits)? == text.trim(),
                        "{c:?} {s}..{e}"
                    );
                    assert_eq!(
                        last_word_ends_sentence(&c, s, e),
                        ends_with_sentence(&text),
                        "{c:?} {s}..{e}"
                    );
                }
            }
            // Random ascending spans through one shared cursor, as the diff loop uses it.
            for _ in 0..8 {
                let mut sentences = BlockCursor::new();
                let mut paragraphs = BlockCursor::new();
                let mut at = 0usize;
                while at <= c.len() {
                    let s = at + rng.below(3);
                    let e = s + rng.below(4);
                    if e > c.len() {
                        break;
                    }
                    let text: String = c[s..e].iter().collect();
                    assert_eq!(
                        sentence_bounds(&mut sentences, &c, s, e, limits)?,
                        sentence_bounds_with_limits(&c, s, e, limits)?,
                        "{c:?} {s}..{e}"
                    );
                    if rng.below(2) == 0 {
                        assert_eq!(
                            covers_paragraph(&mut paragraphs, &c, s, e, limits)?,
                            paragraph_text_with_limits(&c, s, e, limits)? == text.trim(),
                            "{c:?} {s}..{e}"
                        );
                    }
                    at = e + rng.below(2);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn block_edges_are_walked_once_however_many_spans_share_the_block() -> Result<(), BridgeError> {
        // One line without a sentence end, edited at every fourth word.
        let c: Vec<char> = "w k pad pad2 ".repeat(4000).chars().collect();
        let steps = std::cell::Cell::new(0usize);
        let looked_at = |i: usize| {
            steps.set(steps.get() + 1);
            sentence_break(&c, i)
        };
        let mut cursor = BlockCursor::new();
        for s in (0..c.len()).step_by(13) {
            let bounds = cursor.bounds(
                c.len(),
                s,
                s + 1,
                |i| looked_at(i - 1),
                looked_at,
                RunLimits::none(),
            )?;
            assert_eq!(bounds, (0, c.len()));
        }
        assert!(
            steps.get() <= 3 * c.len(),
            "{} steps for {} chars",
            steps.get(),
            c.len()
        );
        Ok(())
    }
}
