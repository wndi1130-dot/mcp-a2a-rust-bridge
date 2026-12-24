//! Pure domain core: multilingual word-boundary diff and LLM edit evaluation.
//!
//! All functions in this module are pure and deterministic: no filesystem, network, or system clock access.

pub mod diff;
pub mod eval;
pub mod text;

pub use diff::{
    apply_hunks, apply_hunks_with_limits, boundary_violations, boundary_violations_with_limits,
    diff_texts_raw_with_cancel, diff_texts_raw_with_limits, diff_words, diff_words_with_cancel,
    diff_words_with_limits, section_stats, CancelToken, Deadline, DiffOptions, DiffResult,
    DiffSummary, EditHunk, EditKind, EditScale, RunLimits, SectionStat, MAX_HEADING_CHARS,
    MAX_HUNKS, MAX_RESULT_BYTES, MAX_SENTENCE_CHARS,
};
pub use eval::{
    batch_benchmark, batch_benchmark_with_cancel, batch_benchmark_with_limits,
    char_distance_is_exact, evaluate_edit, evaluate_edit_with_cancel, evaluate_edit_with_limits,
    word_distance_is_exact, BatchAggregate, BatchBenchmarkResult, BatchSample, BatchSampleResult,
    CompareCounts, EditEvalResult, EditEvalSummary, HitAlignment, SectionComparison,
};
pub use text::{chars_nospace, normalize, strip_ws, tokenize};
