//! Edit-Eval scoring engine comparing AI candidate edits against human reference edits
//! anchored to the same base draft.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};
use similar::{capture_diff_slices, capture_diff_slices_deadline, Algorithm, DiffTag};

use crate::core::diff::{
    check_result_bytes, diff_words_with_limits, round4, CancelToken, DiffOptions, EditHunk,
    RunLimits, CHECKPOINT_INTERVAL, MAX_RESULT_BYTES,
};
use crate::core::text::{is_word, normalize, strip_ws, tokenize};
use crate::error::BridgeError;

/// Raw alignment counts between reference (human truth) and candidate (model) edit hunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompareCounts {
    pub truth_hunks: usize,
    pub candidate_hunks: usize,
    /// Number of reference hunks overlapped by at least one candidate hunk on base coordinates.
    pub spot_hits: usize,
    /// Number of reference hunks matched in both base span and non-whitespace replacement text.
    pub same_edit: usize,
    /// Number of candidate hunks touching areas the human reference did not modify (over-edits).
    pub candidate_only: usize,
    /// Number of reference hunks missed completely by the candidate.
    pub missed_truth: usize,
}

/// Complete scoring summary for a single `(draft, candidate, reference)` triple.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditEvalSummary {
    #[serde(flatten)]
    pub counts: CompareCounts,
    /// Spot-level precision: `(candidate_hunks - candidate_only) / candidate_hunks`.
    pub spot_precision: Option<f64>,
    /// Spot-level recall: `spot_hits / truth_hunks`.
    pub spot_recall: Option<f64>,
    /// Harmonic mean of `spot_precision` and `spot_recall`.
    pub spot_f1: Option<f64>,
    /// Exact-edit precision: `same_edit / candidate_hunks`.
    pub exact_precision: Option<f64>,
    /// Exact-edit recall: `same_edit / truth_hunks`.
    pub exact_recall: Option<f64>,
    /// Harmonic mean of `exact_precision` and `exact_recall`.
    pub exact_f1: Option<f64>,
    /// Fraction of base draft non-space characters edited by the human reference.
    pub reference_edit_rate: f64,
    /// Fraction of base draft non-space characters edited by the AI candidate.
    pub candidate_edit_rate: f64,
    /// Fraction of base draft non-space characters preserved by the AI candidate.
    pub candidate_preservation_rate: f64,
    /// Absolute difference between candidate and reference edit rates.
    pub edit_rate_delta: f64,
    /// Character-level edit distance between `candidate` and `reference`.
    pub char_edit_distance: usize,
    /// Word/eojeol-level edit distance between `candidate` and `reference`.
    pub word_edit_distance: usize,
    /// `true` when both character- and word-level distances were computed with exact
    /// Levenshtein DP; `false` when either fell back to the Myers-anchored approximation
    /// (`a_len * b_len > EXACT_LEVENSHTEIN_CELL_LIMIT`).
    pub distance_is_exact: bool,
    /// Normalized character similarity (`1.0 - char_edit_distance / max_len`) in `[0.0, 1.0]`.
    pub normalized_edit_similarity: f64,
    /// Whether both `(draft -> reference)` and `(draft -> candidate)` diffs roundtripped cleanly.
    pub roundtrip_ok: bool,
}

/// Alignment pair linking a reference hunk to overlapping candidate hunk(s).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitAlignment {
    pub truth_id: usize,
    pub candidate_ids: Vec<usize>,
    pub same_edit: bool,
}

/// Per-section alignment breakdown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionComparison {
    pub index: Option<usize>,
    pub heading: Option<String>,
    #[serde(flatten)]
    pub counts: CompareCounts,
}

/// Full structured output of `evaluate_edit`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditEvalResult {
    pub summary: EditEvalSummary,
    pub sections: Vec<SectionComparison>,
    pub hits: Vec<HitAlignment>,
    pub candidate_only_ids: Vec<usize>,
    pub missed_truth_ids: Vec<usize>,
    pub truth_hunks: Vec<EditHunk>,
    pub candidate_hunks: Vec<EditHunk>,
}

/// One sample inside a `batch_benchmark` request.
///
/// `deny_unknown_fields` mirrors the `additionalProperties: false` in the `batch_benchmark`
/// item schema in `src/tools.rs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchSample {
    pub id: String,
    pub draft: String,
    pub candidate: String,
    pub reference: String,
    /// Optional BCP-47-style language tag.
    ///
    /// Omission is allowed (the field defaults to `None`), but an explicit JSON `null` is
    /// rejected: the tool schema declares `"language": { "type": "string" }`, and `null` does
    /// not satisfy `type: string`. Schema/serde parity (P2-13) requires both layers to agree.
    #[serde(default, deserialize_with = "deserialize_option_not_null")]
    pub language: Option<String>,
}

/// Deserializes an optional typed field while rejecting an explicit JSON `null`.
///
/// `#[serde(default)]` handles a missing property; this helper is only invoked when the
/// property is present, so erroring on `null` (rather than yielding `None`) keeps Serde aligned
/// with JSON Schema field types (`string`, `integer`, `boolean`) across all tool arguments.
pub(crate) fn deserialize_option_not_null<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    use serde::de::Error as _;
    let value = Option::<T>::deserialize(deserializer)?;
    match value {
        Some(v) => Ok(Some(v)),
        None => Err(D::Error::custom(
            "explicit null is not allowed for optional typed field (omit the field instead)",
        )),
    }
}

/// Per-sample summary inside `BatchBenchmarkResult`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchSampleResult {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub summary: EditEvalSummary,
}

/// Aggregate metrics across a batch of evaluation samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchAggregate {
    pub sample_count: usize,
    pub total_truth_hunks: usize,
    pub total_candidate_hunks: usize,
    pub total_spot_hits: usize,
    pub total_same_edit: usize,
    pub total_candidate_only: usize,
    pub micro_spot_precision: Option<f64>,
    pub micro_spot_recall: Option<f64>,
    pub micro_spot_f1: Option<f64>,
    pub macro_spot_f1: Option<f64>,
    pub macro_exact_f1: Option<f64>,
    pub mean_candidate_edit_rate: f64,
    pub mean_candidate_preservation_rate: f64,
    pub mean_normalized_edit_similarity: f64,
    pub total_char_edit_distance: usize,
    pub all_roundtrip_ok: bool,
    /// `true` when every sample reported an exact (non-approximated) edit distance.
    pub distance_is_exact: bool,
}

/// Output of `batch_benchmark`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchBenchmarkResult {
    pub aggregate: BatchAggregate,
    pub samples: Vec<BatchSampleResult>,
}

/// Checks whether two half-open base-coordinate spans overlap.
/// Pure insertions (`start == end`) act as points inside `[other_start, other_end)`.
pub fn spans_overlap(a: [usize; 2], b: [usize; 2]) -> bool {
    let ([a0, a1], [b0, b1]) = (a, b);
    match (a0 == a1, b0 == b1) {
        (true, true) => a0 == b0,
        (true, false) => b0 <= a0 && a0 < b1,
        (false, true) => a0 <= b0 && b0 < a1,
        (false, false) => a0 < b1 && b0 < a1,
    }
}

/// Evaluates an AI candidate revision against a human reference revision on the same draft.
pub fn evaluate_edit(
    draft: &str,
    candidate: &str,
    reference: &str,
    opt: &DiffOptions,
) -> EditEvalResult {
    match evaluate_edit_with_cancel(draft, candidate, reference, opt, None) {
        Ok(result) => result,
        // `None` never cancels, so this path is unreachable; return an empty result defensively.
        Err(_) => {
            let empty = CompareCounts {
                truth_hunks: 0,
                candidate_hunks: 0,
                spot_hits: 0,
                same_edit: 0,
                candidate_only: 0,
                missed_truth: 0,
            };
            EditEvalResult {
                summary: EditEvalSummary {
                    counts: empty,
                    spot_precision: None,
                    spot_recall: None,
                    spot_f1: None,
                    exact_precision: None,
                    exact_recall: None,
                    exact_f1: None,
                    reference_edit_rate: 0.0,
                    candidate_edit_rate: 0.0,
                    candidate_preservation_rate: 1.0,
                    edit_rate_delta: 0.0,
                    char_edit_distance: 0,
                    word_edit_distance: 0,
                    distance_is_exact: true,
                    normalized_edit_similarity: 1.0,
                    roundtrip_ok: false,
                },
                sections: Vec::new(),
                hits: Vec::new(),
                candidate_only_ids: Vec::new(),
                missed_truth_ids: Vec::new(),
                truth_hunks: Vec::new(),
                candidate_hunks: Vec::new(),
            }
        }
    }
}

/// Cancellation-aware variant of [`evaluate_edit`].
///
/// Returns [`BridgeError::Canceled`] when `cancel` is observed set between samples/stages.
pub fn evaluate_edit_with_cancel(
    draft: &str,
    candidate: &str,
    reference: &str,
    opt: &DiffOptions,
    cancel: Option<&AtomicBool>,
) -> Result<EditEvalResult, BridgeError> {
    let limits = RunLimits::none().with_cancel(CancelToken::from_opt(cancel));
    evaluate_edit_with_limits(draft, candidate, reference, opt, limits)
}

/// Deadline- and cancellation-aware variant of [`evaluate_edit`].
///
/// The budget is threaded into both underlying diffs and the edit-distance DP, polled every
/// [`CHECKPOINT_INTERVAL`] iterations, and the serialized result is byte-capped.
pub fn evaluate_edit_with_limits(
    draft: &str,
    candidate: &str,
    reference: &str,
    opt: &DiffOptions,
    limits: RunLimits<'_>,
) -> Result<EditEvalResult, BridgeError> {
    limits.check()?;
    let truth_diff = diff_words_with_limits(draft, reference, opt, limits)?;
    let cand_diff = diff_words_with_limits(draft, candidate, opt, limits)?;

    let truth = &truth_diff.hunks;
    let cand = &cand_diff.hunks;

    let mut hits = Vec::new();
    let mut missed_truth_ids = Vec::new();
    let mut cand_touch_truth = vec![false; cand.len()];

    // Both hunk lists are already sorted by base start (diff emits them in ascending order).
    // A single linear two-pointer merge finds all overlapping candidate hunks in O(R + C).
    let mut ci = 0usize;
    for (ti, t) in truth.iter().enumerate() {
        if ti % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        // Skip candidate hunks whose end precedes this truth hunk's start; hunks on both sides
        // are emitted in ascending base order, so they can never overlap leftover truth hunks.
        while ci < cand.len() && cand[ci].base_chars[1] < t.base_chars[0] {
            ci += 1;
        }
        let mut k = ci;
        let mut ids: Vec<usize> = Vec::new();
        let mut same_edit = false;
        while k < cand.len() {
            let m = &cand[k];
            if m.base_chars[0] > t.base_chars[1] {
                break;
            }
            if spans_overlap(t.base_chars, m.base_chars) {
                cand_touch_truth[k] = true;
                ids.push(m.id);
                same_edit |= is_same_edit(t, m);
            }
            k += 1;
        }
        if ids.is_empty() {
            missed_truth_ids.push(t.id);
        } else {
            hits.push(HitAlignment {
                truth_id: t.id,
                candidate_ids: ids,
                same_edit,
            });
        }
    }

    let candidate_only_ids: Vec<usize> = cand
        .iter()
        .zip(&cand_touch_truth)
        .filter(|(_, touched)| !**touched)
        .map(|(m, _)| m.id)
        .collect();

    let counts = CompareCounts {
        truth_hunks: truth.len(),
        candidate_hunks: cand.len(),
        spot_hits: hits.len(),
        same_edit: hits.iter().filter(|h| h.same_edit).count(),
        candidate_only: candidate_only_ids.len(),
        missed_truth: missed_truth_ids.len(),
    };

    let matched_cand = counts.candidate_hunks.saturating_sub(counts.candidate_only);
    let spot_precision = ratio(matched_cand, counts.candidate_hunks);
    let spot_recall = ratio(counts.spot_hits, counts.truth_hunks);

    let exact_precision = ratio(counts.same_edit, counts.candidate_hunks);
    let exact_recall = ratio(counts.same_edit, counts.truth_hunks);

    // Explicit complete-miss policy: the human reference made edits (R > 0) but the candidate
    // made none (C == 0). Precision is vacuously undefined, so a naive `f1_score` would return
    // `None` and silently drop this sample from macro averages. Such a complete miss is a hard
    // failure and must score exactly `0.0` in both spot and exact F1, included in the mean.
    let complete_miss = counts.truth_hunks > 0 && counts.candidate_hunks == 0;
    let (spot_f1, exact_f1) = if complete_miss {
        (Some(0.0), Some(0.0))
    } else {
        (
            f1_score(spot_precision, spot_recall),
            f1_score(exact_precision, exact_recall),
        )
    };

    let cand_norm = if opt.normalize_input {
        normalize(candidate)
    } else {
        candidate.to_string()
    };
    let ref_norm = if opt.normalize_input {
        normalize(reference)
    } else {
        reference.to_string()
    };

    limits.check()?;
    // Exactness is decided from the *actual* path taken, not re-derived from raw lengths:
    // any short-circuit (identical inputs, one empty side) yields a distance that is
    // deterministically exact even when the inputs are far past the DP cell limit. Only a
    // genuine Myers-anchored fallback over a large cell sets `false`.
    let char_out = fast_char_edit_distance_with(limits, &cand_norm, &ref_norm)?;
    let word_out = word_edit_distance_with(limits, &cand_norm, &ref_norm)?;
    let char_dist = char_out.distance;
    let word_dist = word_out.distance;
    let distance_is_exact = char_out.is_exact && word_out.is_exact;
    let max_chars = cand_norm.chars().count().max(ref_norm.chars().count());
    let norm_sim = if max_chars == 0 {
        1.0
    } else {
        round4((1.0_f64 - (char_dist as f64 / max_chars as f64)).clamp(0.0, 1.0))
    };

    let summary = EditEvalSummary {
        counts,
        spot_precision,
        spot_recall,
        spot_f1,
        exact_precision,
        exact_recall,
        exact_f1,
        reference_edit_rate: truth_diff.summary.edit_rate,
        candidate_edit_rate: cand_diff.summary.edit_rate,
        candidate_preservation_rate: cand_diff.summary.preservation_rate,
        edit_rate_delta: round4((cand_diff.summary.edit_rate - truth_diff.summary.edit_rate).abs()),
        char_edit_distance: char_dist,
        word_edit_distance: word_dist,
        distance_is_exact,
        normalized_edit_similarity: norm_sim,
        roundtrip_ok: truth_diff.summary.roundtrip_ok && cand_diff.summary.roundtrip_ok,
    };

    limits.check()?;
    let sections =
        build_section_comparisons_with_limits(truth, cand, &hits, &candidate_only_ids, limits)?;

    let result = EditEvalResult {
        summary,
        sections,
        hits,
        candidate_only_ids,
        missed_truth_ids,
        truth_hunks: truth_diff.hunks,
        candidate_hunks: cand_diff.hunks,
    };
    check_result_bytes(&result)?;
    Ok(result)
}

/// Evaluates multiple `(draft, candidate, reference)` samples and returns micro/macro aggregates.
pub fn batch_benchmark(samples: &[BatchSample], opt: &DiffOptions) -> BatchBenchmarkResult {
    batch_benchmark_with_limits(samples, opt, RunLimits::none()).unwrap_or_else(|_| {
        BatchBenchmarkResult {
            aggregate: empty_aggregate(samples.len()),
            samples: Vec::new(),
        }
    })
}

/// Cancellation-aware variant of [`batch_benchmark`].
///
/// Polls `cancel` between samples and returns [`BridgeError::Canceled`] so a canceled A2A task
/// stops consuming CPU mid-batch.
pub fn batch_benchmark_with_cancel(
    samples: &[BatchSample],
    opt: &DiffOptions,
    cancel: Option<&AtomicBool>,
) -> Result<BatchBenchmarkResult, BridgeError> {
    let limits = RunLimits::none().with_cancel(CancelToken::from_opt(cancel));
    batch_benchmark_with_limits(samples, opt, limits)
}

/// Deadline- and cancellation-aware variant of [`batch_benchmark`].
///
/// The same budget (including a single shared wall-clock deadline) is forwarded to every sample,
/// so one slow sample cannot extend a canceled or expired batch. The aggregate result is also
/// byte-capped.
pub fn batch_benchmark_with_limits(
    samples: &[BatchSample],
    opt: &DiffOptions,
    limits: RunLimits<'_>,
) -> Result<BatchBenchmarkResult, BridgeError> {
    let mut results = Vec::with_capacity(samples.len());
    let mut total_truth = 0usize;
    let mut total_cand = 0usize;
    let mut total_spot_hits = 0usize;
    let mut total_same_edit = 0usize;
    let mut total_cand_only = 0usize;
    let mut total_char_dist = 0usize;
    let mut sum_edit_rate = 0.0f64;
    let mut sum_pres_rate = 0.0f64;
    let mut sum_norm_sim = 0.0f64;
    let mut spot_f1s = Vec::new();
    let mut exact_f1s = Vec::new();
    let mut all_roundtrip_ok = true;
    let mut all_exact = true;
    let mut est_bytes = 512usize;

    for (idx, s) in samples.iter().enumerate() {
        limits.check()?;
        let eval = evaluate_edit_with_limits(&s.draft, &s.candidate, &s.reference, opt, limits)?;
        let sm = &eval.summary;
        total_truth += sm.counts.truth_hunks;
        total_cand += sm.counts.candidate_hunks;
        total_spot_hits += sm.counts.spot_hits;
        total_same_edit += sm.counts.same_edit;
        total_cand_only += sm.counts.candidate_only;
        total_char_dist += sm.char_edit_distance;
        sum_edit_rate += sm.candidate_edit_rate;
        sum_pres_rate += sm.candidate_preservation_rate;
        sum_norm_sim += sm.normalized_edit_similarity;
        if let Some(v) = sm.spot_f1 {
            spot_f1s.push(v);
        }
        if let Some(v) = sm.exact_f1 {
            exact_f1s.push(v);
        }
        all_roundtrip_ok &= sm.roundtrip_ok;
        all_exact &= sm.distance_is_exact;
        let sample_res = BatchSampleResult {
            id: s.id.clone(),
            language: s.language.clone(),
            summary: eval.summary,
        };
        est_bytes = est_bytes.saturating_add(
            sample_res.id.len() + sample_res.language.as_deref().map_or(0, str::len) + 320,
        );
        if est_bytes > crate::core::diff::MAX_RESULT_BYTES {
            return Err(BridgeError::PayloadTooLarge {
                limit: crate::core::diff::MAX_RESULT_BYTES,
                actual: est_bytes,
            });
        }
        results.push(sample_res);
        limits.notify_batch_sample(idx + 1);
    }

    let n = samples.len();
    let micro_prec = ratio(total_cand.saturating_sub(total_cand_only), total_cand);
    let micro_rec = ratio(total_spot_hits, total_truth);
    // Match single-sample complete-miss semantics (`R > 0, C == 0`): micro F1 must be `Some(0.0)`,
    // never `None`, when human edits exist across the batch and zero candidate edits were made.
    let micro_f1 = if total_truth > 0 && total_cand == 0 {
        Some(0.0)
    } else {
        f1_score(micro_prec, micro_rec)
    };

    let aggregate = BatchAggregate {
        sample_count: n,
        total_truth_hunks: total_truth,
        total_candidate_hunks: total_cand,
        total_spot_hits,
        total_same_edit,
        total_candidate_only: total_cand_only,
        micro_spot_precision: micro_prec,
        micro_spot_recall: micro_rec,
        micro_spot_f1: micro_f1,
        macro_spot_f1: mean_opt(&spot_f1s),
        macro_exact_f1: mean_opt(&exact_f1s),
        mean_candidate_edit_rate: if n == 0 {
            0.0
        } else {
            round4(sum_edit_rate / n as f64)
        },
        mean_candidate_preservation_rate: if n == 0 {
            1.0
        } else {
            round4(sum_pres_rate / n as f64)
        },
        mean_normalized_edit_similarity: if n == 0 {
            1.0
        } else {
            round4(sum_norm_sim / n as f64)
        },
        total_char_edit_distance: total_char_dist,
        all_roundtrip_ok,
        distance_is_exact: all_exact,
    };

    let result = BatchBenchmarkResult {
        aggregate,
        samples: results,
    };
    check_result_bytes(&result)?;
    Ok(result)
}

fn empty_aggregate(sample_count: usize) -> BatchAggregate {
    BatchAggregate {
        sample_count,
        total_truth_hunks: 0,
        total_candidate_hunks: 0,
        total_spot_hits: 0,
        total_same_edit: 0,
        total_candidate_only: 0,
        micro_spot_precision: None,
        micro_spot_recall: None,
        micro_spot_f1: None,
        macro_spot_f1: None,
        macro_exact_f1: None,
        mean_candidate_edit_rate: 0.0,
        mean_candidate_preservation_rate: 1.0,
        mean_normalized_edit_similarity: 1.0,
        total_char_edit_distance: 0,
        all_roundtrip_ok: false,
        distance_is_exact: true,
    }
}

/// Returns `true` when the character-level distance between `a` and `b` is computed exactly.
pub fn char_distance_is_exact(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    // `saturating_mul` never wraps, so an overflow saturates to `usize::MAX` and reports inexact.
    a.chars().count().saturating_mul(b.chars().count()) <= EXACT_LEVENSHTEIN_CELL_LIMIT
}

/// Returns `true` when the word/eojeol-level distance between `a` and `b` is computed exactly.
pub fn word_distance_is_exact(a: &str, b: &str) -> bool {
    let aw: Vec<&str> = tokenize(a).into_iter().filter(|t| is_word(t)).collect();
    let bw: Vec<&str> = tokenize(b).into_iter().filter(|t| is_word(t)).collect();
    aw == bw || aw.len().saturating_mul(bw.len()) <= EXACT_LEVENSHTEIN_CELL_LIMIT
}

#[derive(Default)]
struct SectionAgg {
    index: Option<usize>,
    heading: Option<String>,
    truth_in: usize,
    cand_in: usize,
    spot_hits: usize,
    same_edit: usize,
    cand_only: usize,
}

fn get_or_insert_sec<'a>(
    by_sec: &'a mut BTreeMap<usize, SectionAgg>,
    idx: Option<usize>,
    heading: &Option<String>,
    est_bytes: &mut usize,
) -> Result<&'a mut SectionAgg, BridgeError> {
    let key = idx.map_or(0, |v| v.saturating_add(1));
    match by_sec.entry(key) {
        std::collections::btree_map::Entry::Vacant(slot) => {
            *est_bytes = est_bytes.saturating_add(heading.as_deref().map_or(0, str::len) + 128);
            if *est_bytes > MAX_RESULT_BYTES {
                return Err(BridgeError::PayloadTooLarge {
                    limit: MAX_RESULT_BYTES,
                    actual: *est_bytes,
                });
            }
            Ok(slot.insert(SectionAgg {
                index: idx,
                heading: heading.clone(),
                ..SectionAgg::default()
            }))
        }
        std::collections::btree_map::Entry::Occupied(entry) => Ok(entry.into_mut()),
    }
}

fn build_section_comparisons_with_limits(
    truth: &[EditHunk],
    cand: &[EditHunk],
    hits: &[HitAlignment],
    cand_only_ids: &[usize],
    limits: RunLimits<'_>,
) -> Result<Vec<SectionComparison>, BridgeError> {
    let mut by_sec: BTreeMap<usize, SectionAgg> = BTreeMap::new();
    let mut truth_sec_by_id: HashMap<usize, Option<usize>> = HashMap::with_capacity(truth.len());
    let mut est_bytes = 0usize;

    for (i, t) in truth.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let entry = get_or_insert_sec(&mut by_sec, t.section_index, &t.section, &mut est_bytes)?;
        entry.truth_in += 1;
        truth_sec_by_id.insert(t.id, t.section_index);
    }

    let mut cand_only_set: HashSet<usize> = HashSet::with_capacity(cand_only_ids.len());
    for (i, &id) in cand_only_ids.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        cand_only_set.insert(id);
    }

    for (i, m) in cand.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let entry = get_or_insert_sec(&mut by_sec, m.section_index, &m.section, &mut est_bytes)?;
        entry.cand_in += 1;
        if cand_only_set.contains(&m.id) {
            entry.cand_only += 1;
        }
    }

    for (i, hit) in hits.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        if let Some(&sec_idx) = truth_sec_by_id.get(&hit.truth_id) {
            if let Some(entry) = by_sec.get_mut(&sec_idx.map_or(0, |v| v.saturating_add(1))) {
                entry.spot_hits += 1;
                if hit.same_edit {
                    entry.same_edit += 1;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(by_sec.len());
    for (i, (_, agg)) in by_sec.into_iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        out.push(SectionComparison {
            index: agg.index,
            heading: agg.heading,
            counts: CompareCounts {
                truth_hunks: agg.truth_in,
                candidate_hunks: agg.cand_in,
                spot_hits: agg.spot_hits,
                same_edit: agg.same_edit,
                candidate_only: agg.cand_only,
                missed_truth: agg.truth_in.saturating_sub(agg.spot_hits),
            },
        });
    }
    Ok(out)
}

fn is_same_edit(t: &EditHunk, m: &EditHunk) -> bool {
    t.base_chars == m.base_chars && strip_ws(&t.new) == strip_ws(&m.new)
}

fn ratio(n: usize, d: usize) -> Option<f64> {
    (d > 0).then(|| round4(n as f64 / d as f64))
}

fn f1_score(precision: Option<f64>, recall: Option<f64>) -> Option<f64> {
    match (precision, recall) {
        (Some(p), Some(r)) if (p + r) > 0.0 => Some(round4(2.0 * p * r / (p + r))),
        (Some(_), Some(_)) => Some(0.0),
        _ => None,
    }
}

fn mean_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(round4(vals.iter().sum::<f64>() / vals.len() as f64))
    }
}

const EXACT_LEVENSHTEIN_CELL_LIMIT: usize = 500_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DistanceOutcome {
    distance: usize,
    is_exact: bool,
}

fn capture_diff_limited<'a, T: PartialEq + Ord + std::hash::Hash>(
    limits: RunLimits<'_>,
    a: &'a [T],
    b: &'a [T],
) -> Result<Vec<similar::DiffOp>, BridgeError> {
    limits.check()?;
    let ops = match limits.similar_deadline() {
        Some(dl) => capture_diff_slices_deadline(Algorithm::Myers, a, b, Some(dl)),
        None => capture_diff_slices(Algorithm::Myers, a, b),
    };
    limits.check()?;
    Ok(ops)
}

fn fast_char_edit_distance_with(
    limits: RunLimits<'_>,
    a: &str,
    b: &str,
) -> Result<DistanceOutcome, BridgeError> {
    limits.check()?;
    if a == b {
        return Ok(DistanceOutcome {
            distance: 0,
            is_exact: true,
        });
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len().saturating_mul(bc.len()) <= EXACT_LEVENSHTEIN_CELL_LIMIT {
        return Ok(DistanceOutcome {
            distance: levenshtein_slice_limited(limits, &ac, &bc)?,
            is_exact: true,
        });
    }
    let ops = capture_diff_limited(limits, &ac, &bc)?;
    let mut total = 0usize;
    for (idx, op) in ops.into_iter().enumerate() {
        if idx % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        let (tag, old_r, new_r) = op.as_tag_tuple();
        if tag == DiffTag::Equal {
            continue;
        }
        let sub_a = &ac[old_r];
        let sub_b = &bc[new_r];
        if sub_a.len().saturating_mul(sub_b.len()) <= EXACT_LEVENSHTEIN_CELL_LIMIT {
            total += levenshtein_slice_limited(limits, sub_a, sub_b)?;
        } else {
            total += sub_a.len().max(sub_b.len());
        }
    }
    // P2-08: piecewise Myers partitioning is greedy/anchored rather than globally optimal
    // (e.g. "a"*1000+"X" vs "X"+"b"*1000 matches "X" -> 2000 instead of 1001), so any
    // unequal non-short-circuit run past `EXACT_LEVENSHTEIN_CELL_LIMIT` is approximate (`false`).
    Ok(DistanceOutcome {
        distance: total,
        is_exact: false,
    })
}

fn word_edit_distance_with(
    limits: RunLimits<'_>,
    a: &str,
    b: &str,
) -> Result<DistanceOutcome, BridgeError> {
    limits.check()?;
    let aw: Vec<&str> = tokenize(a).into_iter().filter(|t| is_word(t)).collect();
    let bw: Vec<&str> = tokenize(b).into_iter().filter(|t| is_word(t)).collect();
    if aw == bw {
        return Ok(DistanceOutcome {
            distance: 0,
            is_exact: true,
        });
    }
    if aw.len().saturating_mul(bw.len()) <= EXACT_LEVENSHTEIN_CELL_LIMIT {
        return Ok(DistanceOutcome {
            distance: levenshtein_slice_limited(limits, &aw, &bw)?,
            is_exact: true,
        });
    }
    let ops = capture_diff_limited(limits, &aw, &bw)?;
    let mut dist = 0usize;
    for (idx, op) in ops.into_iter().enumerate() {
        if idx % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        if op.tag() != DiffTag::Equal {
            let (_, o, n) = op.as_tag_tuple();
            dist += o.len().max(n.len());
        }
    }
    Ok(DistanceOutcome {
        distance: dist,
        is_exact: false,
    })
}

/// Fast character-level edit distance: exact Levenshtein when `a.len() * b.len() <= 500_000`,
/// and Myers-anchored chunk Levenshtein for very large texts so latency stays sub-millisecond.
pub fn fast_char_edit_distance(a: &str, b: &str) -> usize {
    fast_char_edit_distance_with(RunLimits::none(), a, b)
        .map(|o| o.distance)
        .unwrap_or(0)
}

/// Word/eojeol-level Levenshtein distance between two texts.
pub fn word_edit_distance(a: &str, b: &str) -> usize {
    word_edit_distance_with(RunLimits::none(), a, b)
        .map(|o| o.distance)
        .unwrap_or(0)
}

fn levenshtein_slice_limited<T: PartialEq>(
    limits: RunLimits<'_>,
    a: &[T],
    b: &[T],
) -> Result<usize, BridgeError> {
    if a.is_empty() {
        return Ok(b.len());
    }
    if b.is_empty() {
        return Ok(a.len());
    }
    // Keep the inner DP buffer sized to the shorter slice.
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut prev: Vec<usize> = (0..=short.len()).collect();
    let mut curr = vec![0usize; short.len() + 1];

    for (i, lc) in long.iter().enumerate() {
        if i % CHECKPOINT_INTERVAL == 0 {
            limits.check()?;
        }
        curr[0] = i + 1;
        for (j, sc) in short.iter().enumerate() {
            if j % (CHECKPOINT_INTERVAL * 16) == (CHECKPOINT_INTERVAL * 16 - 1) {
                limits.check()?;
            }
            let cost = usize::from(lc != sc);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    Ok(prev[short.len()])
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn overlap_semantics_match_half_open_and_point_insertions() {
        assert!(spans_overlap([0, 5], [4, 8]));
        assert!(!spans_overlap([0, 5], [5, 8]));
        assert!(!spans_overlap([5, 5], [0, 5]));
        assert!(spans_overlap([0, 0], [0, 5]));
        assert!(spans_overlap([3, 3], [3, 3]));
        assert!(!spans_overlap([3, 3], [4, 4]));
        assert!(spans_overlap([2, 6], [4, 4]));
    }

    #[test]
    fn evaluate_edit_computes_precision_recall_f1_and_edit_distance() {
        let draft =
            "## Sec 1\n\n자료를 세 갈래로 나누었다. 8건이 모두 같았다.\n\n## Sec 2\n\n결과를 잰다.";
        let reference = "## Sec 1\n\n자료를 세 갈래로 분류하였다. 8건이 모두 동일하였다.\n\n## Sec 2\n\n결과를 측정한다.";
        let candidate = "## Sec 1\n\n자료를 세 갈래로 분류하였다. 8건이 모두 같다.\n\n## Sec 2\n\n결과를 잰다. 덧붙임.";

        let res = evaluate_edit(draft, candidate, reference, &DiffOptions::default());
        assert_eq!(res.summary.counts.truth_hunks, 3);
        assert_eq!(res.summary.counts.candidate_hunks, 3);
        assert_eq!(res.summary.counts.spot_hits, 2);
        assert_eq!(res.summary.counts.same_edit, 1);
        assert_eq!(res.summary.counts.candidate_only, 1);
        assert_eq!(res.summary.counts.missed_truth, 1);
        assert_eq!(res.summary.spot_recall, Some(0.6667));
        assert_eq!(res.summary.spot_precision, Some(0.6667));
        assert_eq!(res.summary.spot_f1, Some(0.6667));
        assert_eq!(res.summary.exact_f1, Some(0.3333));
        assert!(res.summary.char_edit_distance > 0);
        assert!(res.summary.roundtrip_ok);
    }

    #[test]
    fn perfect_candidate_scores_one_point_zero() {
        let draft = "The API response was slow and unreliable.";
        let reference = "The API response was fast and reliable.";
        let res = evaluate_edit(draft, reference, reference, &DiffOptions::default());
        assert_eq!(res.summary.spot_f1, Some(1.0));
        assert_eq!(res.summary.exact_f1, Some(1.0));
        assert_eq!(res.summary.char_edit_distance, 0);
        assert_eq!(res.summary.word_edit_distance, 0);
        assert_eq!(res.summary.normalized_edit_similarity, 1.0);
    }

    #[test]
    fn macro_f1_counts_complete_miss_as_zero() {
        let draft = "The API response was slow and unreliable.";
        let reference = "The API response was fast and reliable.";
        // Candidate made no edits at all: a complete miss of the human reference edits.
        let res = evaluate_edit(draft, draft, reference, &DiffOptions::default());
        assert_eq!(res.summary.counts.truth_hunks, 1);
        assert_eq!(res.summary.counts.candidate_hunks, 0);
        assert_eq!(res.summary.spot_f1, Some(0.0));
        assert_eq!(res.summary.exact_f1, Some(0.0));

        let samples = vec![
            BatchSample {
                id: "hit".into(),
                draft: draft.into(),
                candidate: reference.into(),
                reference: reference.into(),
                language: Some("en".into()),
            },
            BatchSample {
                id: "miss".into(),
                draft: draft.into(),
                candidate: draft.into(),
                reference: reference.into(),
                language: Some("en".into()),
            },
        ];
        let out = batch_benchmark(&samples, &DiffOptions::default());
        // Mean of 1.0 and 0.0 -- the miss is counted, not silently skipped.
        assert_eq!(out.aggregate.macro_spot_f1, Some(0.5));
        assert_eq!(out.aggregate.macro_exact_f1, Some(0.5));
    }

    #[test]
    fn distance_is_exact_flags_exact_and_approximate_paths() {
        let draft = "Alpha beta gamma.";
        let reference = "Alpha delta gamma.";
        let small = evaluate_edit(draft, reference, reference, &DiffOptions::default());
        assert!(small.summary.distance_is_exact);
        assert!(char_distance_is_exact("abc", "abd"));
        assert!(word_distance_is_exact("a b c", "a d c"));
    }

    #[test]
    fn two_pointer_overlap_scan_matches_brute_force() {
        // Sorted candidate hunks on base coordinates; verify the linear scan against a reference.
        let base = "000 111 222 333 444 555 666 777 888 999".to_string();
        let reference = "000 AAA 222 BBB 444 CCC 666 DDD 888 EEE".to_string();
        let candidate = "000 XXX 222 BBB 444 XXX 666 YYY 888 EEE".to_string();
        let res = evaluate_edit(&base, &candidate, &reference, &DiffOptions::default());
        let truth = &res.truth_hunks;
        for t in truth {
            let expected: Vec<usize> = res
                .candidate_hunks
                .iter()
                .filter(|m| spans_overlap(t.base_chars, m.base_chars))
                .map(|m| m.id)
                .collect();
            if expected.is_empty() {
                assert!(res.missed_truth_ids.contains(&t.id));
            } else {
                let hit = res
                    .hits
                    .iter()
                    .find(|h| h.truth_id == t.id)
                    .expect("hit alignment present");
                assert_eq!(hit.candidate_ids, expected);
            }
        }
        assert!(res.summary.roundtrip_ok);
    }

    #[test]
    fn cooperative_cancel_aborts_evaluation_and_batch() {
        let flag = AtomicBool::new(true);
        let err = evaluate_edit_with_cancel(
            "Alpha beta.",
            "Alpha gamma.",
            "Alpha delta.",
            &DiffOptions::default(),
            Some(&flag),
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::Canceled(_)));

        let samples = vec![BatchSample {
            id: "s".into(),
            draft: "Alpha beta.".into(),
            candidate: "Alpha gamma.".into(),
            reference: "Alpha delta.".into(),
            language: None,
        }];
        let err = batch_benchmark_with_cancel(&samples, &DiffOptions::default(), Some(&flag))
            .unwrap_err();
        assert!(matches!(err, BridgeError::Canceled(_)));
    }

    #[test]
    fn batch_benchmark_aggregates_multiple_samples() {
        let samples = vec![
            BatchSample {
                id: "s1".into(),
                draft: "Alpha beta gamma.".into(),
                candidate: "Alpha delta gamma.".into(),
                reference: "Alpha delta gamma.".into(),
                language: Some("en".into()),
            },
            BatchSample {
                id: "s2".into(),
                draft: "성능이 매우 느렸다.".into(),
                candidate: "성능이 꽤 빨랐다.".into(),
                reference: "성능이 매우 빨랐다.".into(),
                language: Some("ko".into()),
            },
        ];
        let out = batch_benchmark(&samples, &DiffOptions::default());
        assert_eq!(out.aggregate.sample_count, 2);
        assert!(out.aggregate.all_roundtrip_ok);
        assert_eq!(out.aggregate.micro_spot_f1, Some(1.0));
    }

    #[test]
    fn myers_split_past_cell_limit_always_reports_inexact() {
        // Counterexample for piecewise-Myers exactness:
        // "a"*1000 + "X" vs "X" + "b"*1000 exceeds EXACT_LEVENSHTEIN_CELL_LIMIT, matches "X",
        // and sums two linear chunk distances (1000 + 1000 = 2000) instead of optimal 1001.
        let a = format!("{}X", "a".repeat(1000));
        let b = format!("X{}", "b".repeat(1000));
        let out = fast_char_edit_distance_with(RunLimits::none(), &a, &b).unwrap();
        assert_eq!(out.distance, 2000);
        assert!(!out.is_exact);

        let ev = evaluate_edit("base", &a, &b, &DiffOptions::default());
        assert!(!ev.summary.distance_is_exact);
    }

    #[test]
    fn many_sections_comparison_stays_linear_and_bounds_excessive_sections() {
        // 128 sections x multiple edits must aggregate cleanly without nested quadratic slowdowns.
        let mut draft_parts = Vec::with_capacity(128);
        let mut cand_parts = Vec::with_capacity(128);
        let mut ref_parts = Vec::with_capacity(128);
        for i in 0..128 {
            draft_parts.push(format!("# S{i}\nalpha{i} keep omega{i}."));
            cand_parts.push(format!("# S{i}\nbeta{i} keep omega{i}."));
            ref_parts.push(format!("# S{i}\nbeta{i} keep omega{i}."));
        }
        let draft = draft_parts.join("\n\n");
        let cand = cand_parts.join("\n\n");
        let reference = ref_parts.join("\n\n");
        let res = evaluate_edit_with_limits(
            &draft,
            &cand,
            &reference,
            &DiffOptions::default(),
            RunLimits::none(),
        )
        .unwrap();
        assert_eq!(res.sections.len(), 128);
        assert_eq!(res.summary.exact_f1, Some(1.0));

        // Excessive headings in reference/draft must fail boundedly via PayloadTooLarge.
        let oversized = "#\n".repeat(300_000);
        let err = evaluate_edit_with_limits(
            &oversized,
            "",
            "",
            &DiffOptions::default(),
            RunLimits::none(),
        )
        .unwrap_err();
        assert!(
            matches!(err, BridgeError::PayloadTooLarge { .. }),
            "{err:?}"
        );

        // Direct check on section-comparison aggregation limit (`MAX_RESULT_BYTES`).
        let giant_heading = "H".repeat(1_000_000);
        let hunks: Vec<EditHunk> = (0..20usize)
            .map(|i| EditHunk {
                id: i,
                kind: crate::core::diff::EditKind::Replace,
                scale: crate::core::diff::EditScale::Inline,
                spacing_only: false,
                paragraph: 0,
                section: Some(giant_heading.clone()),
                section_index: Some(i),
                base_chars: [i, i + 1],
                edited_chars: [i, i + 1],
                old: "a".into(),
                new: "b".into(),
                old_sentence: "a".into(),
                new_sentence: "b".into(),
                ctx_before: String::new(),
                ctx_after: String::new(),
            })
            .collect();
        let sec_err =
            build_section_comparisons_with_limits(&hunks, &[], &[], &[], RunLimits::none())
                .unwrap_err();
        assert!(
            matches!(
                sec_err,
                BridgeError::PayloadTooLarge {
                    limit: MAX_RESULT_BYTES,
                    ..
                }
            ),
            "{sec_err:?}"
        );
    }

    #[test]
    fn complete_miss_single_and_batch_score_zero_micro_and_macro_f1() {
        let single = evaluate_edit(
            "The bridge stayed idle.",
            "The bridge stayed idle.",
            "The bridge remained active.",
            &DiffOptions::default(),
        );
        assert!(single.summary.counts.truth_hunks > 0);
        assert_eq!(single.summary.counts.candidate_hunks, 0);
        assert_eq!(single.summary.spot_f1, Some(0.0));
        assert_eq!(single.summary.exact_f1, Some(0.0));

        let batch = batch_benchmark(
            &[
                BatchSample {
                    id: "miss-1".to_string(),
                    language: Some("en".to_string()),
                    draft: "Alpha one two.".to_string(),
                    candidate: "Alpha one two.".to_string(),
                    reference: "Alpha three two.".to_string(),
                },
                BatchSample {
                    id: "miss-2".to_string(),
                    language: Some("ko".to_string()),
                    draft: "문서가 길었다.".to_string(),
                    candidate: "문서가 길었다.".to_string(),
                    reference: "문서가 짧았다.".to_string(),
                },
            ],
            &DiffOptions::default(),
        );
        assert!(batch.aggregate.total_truth_hunks >= 2);
        assert_eq!(batch.aggregate.total_candidate_hunks, 0);
        assert_eq!(batch.aggregate.micro_spot_f1, Some(0.0));
        assert_eq!(batch.aggregate.macro_spot_f1, Some(0.0));
        assert_eq!(batch.aggregate.macro_exact_f1, Some(0.0));
    }
}
