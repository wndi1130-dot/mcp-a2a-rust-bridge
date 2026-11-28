//! Edit-Eval scoring engine comparing AI candidate edits against human reference edits
//! anchored to the same base draft.

use serde::{Deserialize, Serialize};
use similar::{capture_diff_slices, Algorithm, DiffTag};

use crate::core::diff::{diff_words, round4, DiffOptions, EditHunk};
use crate::core::text::{is_word, normalize, strip_ws, tokenize};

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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchSample {
    pub id: String,
    pub draft: String,
    pub candidate: String,
    pub reference: String,
    #[serde(default)]
    pub language: Option<String>,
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
    let truth_diff = diff_words(draft, reference, opt);
    let cand_diff = diff_words(draft, candidate, opt);

    let truth = &truth_diff.hunks;
    let cand = &cand_diff.hunks;

    let mut hits = Vec::new();
    let mut missed_truth_ids = Vec::new();
    let mut cand_touch_truth = vec![false; cand.len()];

    for t in truth {
        let ids: Vec<usize> = cand
            .iter()
            .enumerate()
            .filter(|(_, m)| spans_overlap(t.base_chars, m.base_chars))
            .map(|(k, m)| {
                cand_touch_truth[k] = true;
                m.id
            })
            .collect();
        if ids.is_empty() {
            missed_truth_ids.push(t.id);
        } else {
            let same_edit = cand.iter().any(|m| is_same_edit(t, m));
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
    let spot_f1 = f1_score(spot_precision, spot_recall);

    let exact_precision = ratio(counts.same_edit, counts.candidate_hunks);
    let exact_recall = ratio(counts.same_edit, counts.truth_hunks);
    let exact_f1 = f1_score(exact_precision, exact_recall);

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

    let char_dist = fast_char_edit_distance(&cand_norm, &ref_norm);
    let word_dist = word_edit_distance(&cand_norm, &ref_norm);
    let max_chars = cand_norm.chars().count().max(ref_norm.chars().count());
    let norm_sim = if max_chars == 0 {
        1.0
    } else {
        round4((1.0 - (char_dist as f64 / max_chars as f64)).clamp(0.0, 1.0))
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
        normalized_edit_similarity: norm_sim,
        roundtrip_ok: truth_diff.summary.roundtrip_ok && cand_diff.summary.roundtrip_ok,
    };

    let sections = build_section_comparisons(truth, cand, &hits, &candidate_only_ids);

    EditEvalResult {
        summary,
        sections,
        hits,
        candidate_only_ids,
        missed_truth_ids,
        truth_hunks: truth_diff.hunks,
        candidate_hunks: cand_diff.hunks,
    }
}

/// Evaluates multiple `(draft, candidate, reference)` samples and returns micro/macro aggregates.
pub fn batch_benchmark(samples: &[BatchSample], opt: &DiffOptions) -> BatchBenchmarkResult {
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

    for s in samples {
        let eval = evaluate_edit(&s.draft, &s.candidate, &s.reference, opt);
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
        results.push(BatchSampleResult {
            id: s.id.clone(),
            language: s.language.clone(),
            summary: eval.summary,
        });
    }

    let n = samples.len();
    let micro_prec = ratio(total_cand.saturating_sub(total_cand_only), total_cand);
    let micro_rec = ratio(total_spot_hits, total_truth);
    let micro_f1 = f1_score(micro_prec, micro_rec);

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
    };

    BatchBenchmarkResult {
        aggregate,
        samples: results,
    }
}

fn build_section_comparisons(
    truth: &[EditHunk],
    cand: &[EditHunk],
    hits: &[HitAlignment],
    cand_only_ids: &[usize],
) -> Vec<SectionComparison> {
    let mut keys: Vec<(Option<usize>, Option<String>)> = Vec::new();
    for h in truth.iter().chain(cand) {
        if !keys.iter().any(|(i, _)| *i == h.section_index) {
            keys.push((h.section_index, h.section.clone()));
        }
    }
    keys.sort_by_key(|(i, _)| i.map_or(0, |v| v + 1));
    keys.into_iter()
        .map(|(index, heading)| {
            let in_sec = |h: &EditHunk| h.section_index == index;
            let truth_in = truth.iter().filter(|h| in_sec(h)).count();
            let cand_in = cand.iter().filter(|h| in_sec(h)).count();
            let spot_hits = hits
                .iter()
                .filter(|p| truth.iter().any(|t| t.id == p.truth_id && in_sec(t)))
                .count();
            let same_edit = hits
                .iter()
                .filter(|p| p.same_edit && truth.iter().any(|t| t.id == p.truth_id && in_sec(t)))
                .count();
            let cand_only = cand
                .iter()
                .filter(|m| in_sec(m) && cand_only_ids.contains(&m.id))
                .count();
            SectionComparison {
                index,
                heading,
                counts: CompareCounts {
                    truth_hunks: truth_in,
                    candidate_hunks: cand_in,
                    spot_hits,
                    same_edit,
                    candidate_only: cand_only,
                    missed_truth: truth_in.saturating_sub(spot_hits),
                },
            }
        })
        .collect()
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

/// Fast character-level edit distance: exact Levenshtein when `a.len() * b.len() <= 500_000`,
/// and Myers-anchored chunk Levenshtein for very large texts so latency stays sub-millisecond.
pub fn fast_char_edit_distance(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len().saturating_mul(bc.len()) <= EXACT_LEVENSHTEIN_CELL_LIMIT {
        return levenshtein_slice(&ac, &bc);
    }
    let ops = capture_diff_slices(Algorithm::Myers, &ac, &bc);
    let mut total = 0usize;
    for op in ops {
        let (tag, old_r, new_r) = op.as_tag_tuple();
        if tag == DiffTag::Equal {
            continue;
        }
        let sub_a = &ac[old_r];
        let sub_b = &bc[new_r];
        if sub_a.len().saturating_mul(sub_b.len()) <= EXACT_LEVENSHTEIN_CELL_LIMIT {
            total += levenshtein_slice(sub_a, sub_b);
        } else {
            total += sub_a.len().max(sub_b.len());
        }
    }
    total
}

/// Word/eojeol-level Levenshtein distance between two texts.
pub fn word_edit_distance(a: &str, b: &str) -> usize {
    let aw: Vec<&str> = tokenize(a).into_iter().filter(|t| is_word(t)).collect();
    let bw: Vec<&str> = tokenize(b).into_iter().filter(|t| is_word(t)).collect();
    if aw == bw {
        return 0;
    }
    if aw.len().saturating_mul(bw.len()) <= EXACT_LEVENSHTEIN_CELL_LIMIT {
        return levenshtein_slice(&aw, &bw);
    }
    let ops = capture_diff_slices(Algorithm::Myers, &aw, &bw);
    ops.into_iter()
        .filter(|op| op.tag() != DiffTag::Equal)
        .map(|op| {
            let (_, o, n) = op.as_tag_tuple();
            o.len().max(n.len())
        })
        .sum()
}

fn levenshtein_slice<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    // Keep the inner DP buffer sized to the shorter slice.
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut prev: Vec<usize> = (0..=short.len()).collect();
    let mut curr = vec![0usize; short.len() + 1];

    for (i, lc) in long.iter().enumerate() {
        curr[0] = i + 1;
        for (j, sc) in short.iter().enumerate() {
            let cost = usize::from(lc != sc);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[short.len()]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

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
}
