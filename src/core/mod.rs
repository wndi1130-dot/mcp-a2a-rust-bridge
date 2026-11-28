//! Pure domain core: multilingual word-boundary diff and LLM edit evaluation.
//!
//! All functions in this module are pure and deterministic: no filesystem, network, or system clock access.

pub mod diff;
pub mod eval;
pub mod text;

pub use diff::{
    apply_hunks, boundary_violations, diff_words, section_stats, DiffOptions, DiffResult,
    DiffSummary, EditHunk, EditKind, EditScale, SectionStat,
};
pub use eval::{
    batch_benchmark, evaluate_edit, BatchAggregate, BatchBenchmarkResult, BatchSample,
    BatchSampleResult, CompareCounts, EditEvalResult, EditEvalSummary, HitAlignment,
    SectionComparison,
};
pub use text::{chars_nospace, normalize, strip_ws, tokenize};
