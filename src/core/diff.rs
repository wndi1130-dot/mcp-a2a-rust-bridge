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

use std::ops::Range;

use serde::{Deserialize, Serialize};
use similar::{capture_diff_slices, Algorithm, DiffOp, DiffTag};

use crate::core::text::{
    chars_nospace, ends_sentence, is_para_break, is_word, normalize, strip_ws, tokenize, CLOSERS,
    TERMINATORS,
};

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

/// Computes a multilingual word-boundary diff with roundtrip verification and section statistics.
pub fn diff_words(base: &str, edited: &str, opt: &DiffOptions) -> DiffResult {
    let base_owned;
    let edited_owned;
    let (base_ref, edited_ref) = if opt.normalize_input {
        base_owned = normalize(base);
        edited_owned = normalize(edited);
        (base_owned.as_str(), edited_owned.as_str())
    } else {
        (base, edited)
    };

    let hunks = diff_texts_raw(base_ref, edited_ref, opt);
    let roundtrip_ok = apply_hunks(base_ref, &hunks).as_deref() == Some(edited_ref);
    let violations = boundary_violations(base_ref, edited_ref, &hunks);
    let summary = summarize(&hunks, base_ref, edited_ref, roundtrip_ok, violations.len());
    let sections = section_stats(base_ref, &hunks);

    DiffResult {
        hunks,
        summary,
        sections,
    }
}

/// Extracts word-boundary-aligned edit hunks without re-normalizing the inputs.
pub fn diff_texts_raw(base: &str, edited: &str, opt: &DiffOptions) -> Vec<EditHunk> {
    let oc: Vec<char> = base.chars().collect();
    let nc: Vec<char> = edited.chars().collect();
    let raw = char_changes(base, edited, &oc, &nc);
    let words = expand_to_words(&raw, &oc, &nc);
    let merged = merge_gaps(&words, &oc, &nc, opt.merge_gap_words);

    let para_prefix = para_prefix(&oc);
    let headings = headings(&oc);

    merged
        .iter()
        .enumerate()
        .map(|(i, sp)| {
            let old: String = oc[sp.os..sp.oe].iter().collect();
            let new: String = nc[sp.ns..sp.ne].iter().collect();
            let kind = if sp.os == sp.oe {
                EditKind::Insert
            } else if sp.ns == sp.ne {
                EditKind::Delete
            } else {
                EditKind::Replace
            };
            let (ss, se) = sentence_bounds(&oc, sp.os, sp.oe);
            let (ts, te) = sentence_bounds(&nc, sp.ns, sp.ne);
            let old_sentence: String = oc[ss..se].iter().collect();
            let new_sentence: String = nc[ts..te].iter().collect();
            let scale = classify(&oc, sp, &old, &new, &old_sentence);
            let section_index = section_of(&headings, sp.os);
            EditHunk {
                id: i + 1,
                kind,
                scale,
                spacing_only: old != new && strip_ws(&old) == strip_ws(&new),
                paragraph: para_prefix[sp.os],
                section: section_index.map(|k| headings[k].1.clone()),
                section_index,
                base_chars: [sp.os, sp.oe],
                edited_chars: [sp.ns, sp.ne],
                old,
                new,
                old_sentence: old_sentence.trim().to_string(),
                new_sentence: new_sentence.trim().to_string(),
                ctx_before: ctx_before(&oc, sp.os, opt.context_words),
                ctx_after: ctx_after(&oc, sp.oe, opt.context_words),
            }
        })
        .collect()
}

/// Applies `hunks` to `base` and reconstructs the edited text. Returns `None` if any hunk
/// range is out-of-order, out-of-bounds, or mismatches `base`.
pub fn apply_hunks(base: &str, hunks: &[EditHunk]) -> Option<String> {
    let oc: Vec<char> = base.chars().collect();
    let mut out = String::new();
    let mut cur = 0usize;
    for h in hunks {
        let [s, e] = h.base_chars;
        if s < cur || s > e || e > oc.len() || oc[s..e].iter().collect::<String>() != h.old {
            return None;
        }
        out.extend(&oc[cur..s]);
        out.push_str(&h.new);
        cur = e;
    }
    out.extend(&oc[cur..]);
    Some(out)
}

/// Returns IDs of any hunks whose edges split the interior of a word/eojeol.
/// By construction of `diff_texts_raw`, this must always be empty.
pub fn boundary_violations(base: &str, edited: &str, hunks: &[EditHunk]) -> Vec<usize> {
    let oc: Vec<char> = base.chars().collect();
    let nc: Vec<char> = edited.chars().collect();
    let at_edge = |c: &[char], i: usize| i == 0 || i >= c.len();
    let left_ok = |c: &[char], s: usize| at_edge(c, s) || ws(c[s - 1]) || ws(c[s]);
    let right_ok = |c: &[char], e: usize| at_edge(c, e) || ws(c[e]) || ws(c[e - 1]);
    hunks
        .iter()
        .filter(|h| {
            let [os, oe] = h.base_chars;
            let [ns, ne] = h.edited_chars;
            let in_range = oe <= oc.len() && ne <= nc.len() && os <= oe && ns <= ne;
            !in_range
                || !left_ok(&oc, os)
                || !right_ok(&oc, oe)
                || !left_ok(&nc, ns)
                || !right_ok(&nc, ne)
        })
        .map(|h| h.id)
        .collect()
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
    let oc: Vec<char> = base.chars().collect();
    let hs = headings(&oc);
    let mut segs: Vec<(Option<usize>, usize, usize)> = Vec::new();
    let first = hs.first().map_or(oc.len(), |h| h.0);
    if first > 0 {
        segs.push((None, 0, first));
    }
    for (k, (start, _)) in hs.iter().enumerate() {
        let line_end = oc[*start..]
            .iter()
            .position(|&c| c == '\n')
            .map_or(oc.len(), |p| start + p);
        let next = hs.get(k + 1).map_or(oc.len(), |h| h.0);
        segs.push((Some(k), line_end, next));
    }
    segs.into_iter()
        .map(|(idx, a, b)| {
            let chars = oc[a..b].iter().filter(|c| !c.is_whitespace()).count();
            let n = hunks.iter().filter(|h| h.section_index == idx).count();
            SectionStat {
                index: idx,
                heading: idx.map(|k| hs[k].1.clone()),
                base_chars_nospace: chars,
                hunk_count: n,
                hunks_per_1000_chars: per_1000(n, chars),
            }
        })
        .collect()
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

fn char_changes(base: &str, edited: &str, oc: &[char], nc: &[char]) -> Vec<Span> {
    let ol: Vec<&str> = base.split_inclusive('\n').collect();
    let nl: Vec<&str> = edited.split_inclusive('\n').collect();
    let ol_start = line_starts(&ol);
    let nl_start = line_starts(&nl);
    let line_ops = capture_diff_slices(Algorithm::Patience, &ol, &nl);
    let mut out = Vec::new();
    for (o, n) in cursor_changes(&line_ops) {
        let (a, b) = (ol_start[o.start], ol_start[o.end]);
        let (c, d) = (nl_start[n.start], nl_start[n.end]);
        let ops = capture_diff_slices(Algorithm::Myers, &oc[a..b], &nc[c..d]);
        for (x, y) in cursor_changes(&ops) {
            out.push(Span {
                os: a + x.start,
                oe: a + x.end,
                ns: c + y.start,
                ne: c + y.end,
            });
        }
    }
    out
}

fn line_starts(lines: &[&str]) -> Vec<usize> {
    let mut v = Vec::with_capacity(lines.len() + 1);
    let mut acc = 0usize;
    for l in lines {
        v.push(acc);
        acc += l.chars().count();
    }
    v.push(acc);
    v
}

/// Tracks sequential cursor positions across diff ops so opposite-side indices never drift
/// on pure insert/delete ops produced by Patience diff.
fn cursor_changes(ops: &[DiffOp]) -> Vec<(Range<usize>, Range<usize>)> {
    let (mut oi, mut ni) = (0usize, 0usize);
    let mut out: Vec<(Range<usize>, Range<usize>)> = Vec::new();
    for op in ops {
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
    out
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

fn expand_to_words(raw: &[Span], oc: &[char], nc: &[char]) -> Vec<Span> {
    let mut left: Vec<Span> = Vec::with_capacity(raw.len());
    for &sp in raw {
        let mut cur = sp;
        while glue_left(&cur, oc, nc) {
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
    while i < left.len() {
        let mut cur = left[i];
        i += 1;
        loop {
            let mut changed = false;
            while glue_right(&cur, oc, nc) {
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
    out
}

fn merge_gaps(spans: &[Span], oc: &[char], nc: &[char], max_gap_words: usize) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::with_capacity(spans.len());
    for &sp in spans {
        if let Some(last) = out.last_mut() {
            let gap: String = oc[last.oe..sp.os].iter().collect();
            let old_left: String = oc[last.os..last.oe].iter().collect();
            let new_left: String = nc[last.ns..last.ne].iter().collect();
            let left_ends = ends_with_sentence(&old_left) || ends_with_sentence(&new_left);
            if !left_ends && gap_mergeable(&gap, max_gap_words) {
                last.oe = sp.oe;
                last.ne = sp.ne;
                continue;
            }
        }
        out.push(sp);
    }
    out
}

fn ends_with_sentence(s: &str) -> bool {
    tokenize(s)
        .iter()
        .rev()
        .find(|t| is_word(t))
        .is_some_and(|t| ends_sentence(t))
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

fn sentence_bounds(c: &[char], s0: usize, e0: usize) -> (usize, usize) {
    let mut s = s0;
    while s > 0 {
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
            let ch = c[e];
            if ch == '\n' || (ws(ch) && word_before_ends(c, e)) {
                break;
            }
            e += 1;
        }
    }
    (s, e)
}

fn para_prefix(c: &[char]) -> Vec<usize> {
    let mut out = Vec::with_capacity(c.len() + 1);
    let mut count = 0usize;
    let mut nl_in_run = 0usize;
    let mut counted_run = false;
    for &ch in c {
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
    out
}

fn paragraph_text(c: &[char], s0: usize, e0: usize) -> String {
    let is_break_at = |i: usize| i + 1 < c.len() && c[i] == '\n' && c[i + 1] == '\n';
    let mut s = s0;
    while s > 0 && !(s >= 2 && c[s - 1] == '\n' && c[s - 2] == '\n') {
        s -= 1;
    }
    let mut e = e0;
    while e < c.len() && !is_break_at(e) {
        e += 1;
    }
    c[s..e].iter().collect::<String>().trim().to_string()
}

fn classify(oc: &[char], sp: &Span, old: &str, new: &str, old_sentence: &str) -> EditScale {
    let has_break = |s: &str| tokenize(s).iter().any(|t| is_para_break(t));
    if has_break(old) || has_break(new) {
        return EditScale::Paragraph;
    }
    let old_toks = tokenize(old);
    let new_toks = tokenize(new);
    let ow = old_toks.iter().filter(|t| is_word(t)).count();
    if sp.oe > sp.os && ow >= 3 && paragraph_text(oc, sp.os, sp.oe) == old.trim() {
        return EditScale::Paragraph;
    }
    let ot = old_toks.iter().filter(|t| ends_sentence(t)).count();
    let nt = new_toks.iter().filter(|t| ends_sentence(t)).count();
    if ot != nt || ot >= 2 || nt >= 2 {
        return EditScale::Sentence;
    }
    let sent_words = tokenize(old_sentence).iter().filter(|t| is_word(t)).count();
    if ow >= 3 && ow * 10 >= sent_words.max(1) * 6 {
        return EditScale::Sentence;
    }
    EditScale::Inline
}

fn headings(c: &[char]) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < c.len() {
        let start = i;
        while i < c.len() && c[i] != '\n' {
            i += 1;
        }
        if c.get(start) == Some(&'#') {
            out.push((
                start,
                c[start..i].iter().collect::<String>().trim().to_string(),
            ));
        }
        i += 1;
    }
    out
}

const CTX_WINDOW: usize = 400;

fn ctx_before(c: &[char], at: usize, n_words: usize) -> String {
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
    toks[k..].concat().trim().to_string()
}

fn ctx_after(c: &[char], at: usize, n_words: usize) -> String {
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
    toks[..k].concat().trim().to_string()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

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
    fn empty_base_insertion_roundtrips() {
        let res = diff_words("", "새 문장입니다.", &DiffOptions::default());
        assert_eq!(res.hunks.len(), 1);
        assert_eq!(res.hunks[0].kind, EditKind::Insert);
        assert!(res.summary.roundtrip_ok);
        assert_eq!(res.summary.edit_rate, 1.0);
        assert_eq!(res.summary.preservation_rate, 0.0);
    }
}
