//! Built-in Rust core micro-benchmark runner (`mcp-a2a-bridge bench`).

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::core::{diff_words, evaluate_edit, DiffOptions};
use crate::error::BridgeError;

/// Hard ceiling on `--iterations` to prevent unbounded sample allocation and runaway runtime.
pub const MAX_BENCH_ITERATIONS: usize = 1_000_000;

/// One tier entry in the multilingual benchmark corpus (`evals/corpus.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusEntry {
    pub tier: String,
    pub language: String,
    pub draft: String,
    pub candidate: String,
    pub reference: String,
}

/// Measured latency & throughput statistics for one benchmark tier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierBenchStats {
    pub tier: String,
    pub language: String,
    pub draft_chars: usize,
    pub iterations: usize,
    pub diff_total_ms: f64,
    pub diff_ops_per_sec: f64,
    pub diff_p50_us: f64,
    pub diff_p95_us: f64,
    pub eval_total_ms: f64,
    pub eval_ops_per_sec: f64,
    pub eval_p50_us: f64,
    pub eval_p95_us: f64,
    pub roundtrip_ok: bool,
}

/// Complete Rust core benchmark report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreBenchReport {
    pub engine: String,
    pub version: String,
    pub iterations: usize,
    pub tiers: Vec<TierBenchStats>,
}

/// Built-in default corpus when `--corpus` is not supplied.
pub fn default_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry {
            tier: "short".to_string(),
            language: "ko+en".to_string(),
            draft: "## 요약\n\n분산 에이전트 브리지는 프로토콜변환 지연이 꽤 길었다. The gateway processed requests slowly under load.".to_string(),
            candidate: "## 요약\n\n분산 에이전트 브리지는 프로토콜 변환 지연이 다소 길었다. The gateway processed requests quickly under load.".to_string(),
            reference: "## 요약\n\n분산 에이전트 브리지는 프로토콜 변환 지연이 매우 짧았다. The gateway handled requests quickly under peak load.".to_string(),
        },
        CorpusEntry {
            tier: "medium".to_string(),
            language: "ko+en".to_string(),
            draft: "## Architecture\n\n멀티 에이전트 파이프라인에서는 MCP와 A2A 프로토콜을 동시에지원해야 한다. 기존 구현은 외부 HTTP 프레임워크에 크게의존하여 빌드 시간이 길어졌다.\n\n## Evaluation\n\nThe evaluation harness compares AI draft outputs against human copy-editing revisions. Word boundary alignment prevents Korean spacing fixes from shifting sentence spans. All metrics are reported in structured JSON for downstream orchestration.".to_string(),
            candidate: "## Architecture\n\n멀티 에이전트 파이프라인에서는 MCP와 A2A 프로토콜을 동시에 지원해야 한다. 기존 구현은 외부 HTTP 프레임워크에 크게 의존하여 빌드 시간이 길어졌다.\n\n## Evaluation\n\nThe evaluation harness compares AI draft outputs against human copy-editing revisions. Word-boundary alignment stops Korean spacing fixes from shifting sentence spans. All metrics are emitted in structured JSON for downstream orchestration.".to_string(),
            reference: "## Architecture\n\n멀티 에이전트 파이프라인에서는 MCP와 A2A 프로토콜을 함께 지원해야 한다. 기존 구현은 무거운 외부 HTTP 프레임워크에 의존하여 빌드 시간이 길어졌다.\n\n## Evaluation\n\nThe evaluation engine scores AI candidate revisions against human ground-truth edits. Word-boundary alignment stops Korean spacing corrections from shifting sentence spans. Every metric is emitted in deterministic JSON for downstream orchestration.".to_string(),
        },
        CorpusEntry {
            tier: "long".to_string(),
            language: "ko+en".to_string(),
            draft: build_long_text(
                "## Section {i}\n\n에이전트 간 상호운용성은 표준프로토콜 준수와 예측 가능한 상태 전이에 달려 있다. Line-anchored Patience diff followed by character Myers diff guarantees zero mid-word splits across Korean eojeol and English tokens.\n\n",
                12,
            ),
            candidate: build_long_text(
                "## Section {i}\n\n에이전트 간 상호운용성은 표준 프로토콜 준수와 명확한 상태 전이에 달려 있다. Line-anchored Patience diff followed by character Myers diff guarantees zero mid-word cuts across Korean eojeol and English words.\n\n",
                12,
            ),
            reference: build_long_text(
                "## Section {i}\n\n에이전트 간 상호운용성은 표준 프로토콜 준수와 검증 가능한 상태 전이에 달려 있다. Line-anchored Patience diff plus character Myers diff ensures zero mid-word splits across Korean eojeol and English words.\n\n",
                12,
            ),
        },
    ]
}

fn build_long_text(template: &str, repeats: usize) -> String {
    let mut out = String::new();
    for i in 1..=repeats {
        out.push_str(&template.replace("{i}", &i.to_string()));
    }
    out
}

/// Runs warmup and timed iterations over `corpus` and returns latency/throughput metrics.
///
/// `iterations` must be in `1..=MAX_BENCH_ITERATIONS`; larger values return a clean
/// [`BridgeError::InvalidInput`] instead of attempting a multi-gigabyte `Vec::with_capacity`.
pub fn run_core_benchmark(
    corpus: &[CorpusEntry],
    iterations: usize,
) -> Result<CoreBenchReport, BridgeError> {
    run_core_benchmark_with_cancel(corpus, iterations, None)
}

/// Cancellation-aware variant of [`run_core_benchmark`].
///
/// The cooperative flag is polled every 64 iterations; setting it aborts with
/// [`BridgeError::Canceled`].
pub fn run_core_benchmark_with_cancel(
    corpus: &[CorpusEntry],
    iterations: usize,
    cancel: Option<&AtomicBool>,
) -> Result<CoreBenchReport, BridgeError> {
    if iterations == 0 {
        return Err(BridgeError::InvalidInput(
            "iterations must be >= 1".to_string(),
        ));
    }
    if iterations > MAX_BENCH_ITERATIONS {
        return Err(BridgeError::InvalidInput(format!(
            "iterations must be <= {MAX_BENCH_ITERATIONS}, got {iterations}"
        )));
    }
    let opt = DiffOptions::default();
    let warmup = iterations.min(10);
    let mut tiers = Vec::with_capacity(corpus.len());

    for entry in corpus {
        check_bench_cancel(cancel)?;
        for _ in 0..warmup {
            let _ = black_box(diff_words(
                black_box(&entry.draft),
                black_box(&entry.reference),
                black_box(&opt),
            ));
            let _ = black_box(evaluate_edit(
                black_box(&entry.draft),
                black_box(&entry.candidate),
                black_box(&entry.reference),
                black_box(&opt),
            ));
        }

        let mut diff_samples_us = Vec::with_capacity(iterations);
        let mut all_rt_ok = true;
        let diff_start = Instant::now();
        for i in 0..iterations {
            if i % 64 == 0 {
                check_bench_cancel(cancel)?;
            }
            let t0 = Instant::now();
            let res = black_box(diff_words(
                black_box(&entry.draft),
                black_box(&entry.reference),
                black_box(&opt),
            ));
            let ok = res.summary.roundtrip_ok && res.summary.boundary_violation_count == 0;
            let dt = t0.elapsed().as_secs_f64() * 1_000_000.0;
            all_rt_ok &= ok;
            diff_samples_us.push(dt);
        }
        let diff_total_ms = diff_start.elapsed().as_secs_f64() * 1_000.0;

        let mut eval_samples_us = Vec::with_capacity(iterations);
        let eval_start = Instant::now();
        for i in 0..iterations {
            if i % 64 == 0 {
                check_bench_cancel(cancel)?;
            }
            let t0 = Instant::now();
            let res = black_box(evaluate_edit(
                black_box(&entry.draft),
                black_box(&entry.candidate),
                black_box(&entry.reference),
                black_box(&opt),
            ));
            let ok = res.summary.roundtrip_ok;
            let dt = t0.elapsed().as_secs_f64() * 1_000_000.0;
            all_rt_ok &= ok;
            eval_samples_us.push(dt);
        }
        let eval_total_ms = eval_start.elapsed().as_secs_f64() * 1_000.0;

        let diff_ops = iterations as f64 / (diff_total_ms / 1_000.0).max(1e-9);
        let eval_ops = iterations as f64 / (eval_total_ms / 1_000.0).max(1e-9);

        tiers.push(TierBenchStats {
            tier: entry.tier.clone(),
            language: entry.language.clone(),
            draft_chars: entry.draft.chars().count(),
            iterations,
            diff_total_ms: round3(diff_total_ms),
            diff_ops_per_sec: round2(diff_ops),
            diff_p50_us: round2(percentile(&mut diff_samples_us, 0.50)),
            diff_p95_us: round2(percentile(&mut diff_samples_us, 0.95)),
            eval_total_ms: round3(eval_total_ms),
            eval_ops_per_sec: round2(eval_ops),
            eval_p50_us: round2(percentile(&mut eval_samples_us, 0.50)),
            eval_p95_us: round2(percentile(&mut eval_samples_us, 0.95)),
            roundtrip_ok: all_rt_ok,
        });
    }

    Ok(CoreBenchReport {
        engine: "rust-mcp-a2a-bridge".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        iterations,
        tiers,
    })
}

fn check_bench_cancel(cancel: Option<&AtomicBool>) -> Result<(), BridgeError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err(BridgeError::Canceled(
            "benchmark canceled cooperatively".to_string(),
        ))
    } else {
        Ok(())
    }
}

fn percentile(samples: &mut [f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() - 1) as f64 * p).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_and_excessive_iterations_cleanly() {
        let corpus = default_corpus();
        let err = run_core_benchmark(&corpus, 0).unwrap_err();
        assert!(matches!(err, BridgeError::InvalidInput(_)));

        // Must return cleanly instead of attempting a huge `Vec::with_capacity`.
        let err = run_core_benchmark(&corpus, MAX_BENCH_ITERATIONS + 1).unwrap_err();
        assert!(matches!(err, BridgeError::InvalidInput(_)));
        let msg = err.to_string();
        assert!(msg.contains(&MAX_BENCH_ITERATIONS.to_string()), "{msg}");
    }

    #[test]
    fn small_run_produces_roundtripping_tiers() {
        let corpus = default_corpus();
        let report = run_core_benchmark(&corpus, 3).expect("bench runs");
        assert_eq!(report.iterations, 3);
        assert_eq!(report.tiers.len(), 3);
        assert!(report.tiers.iter().all(|t| t.roundtrip_ok));
    }

    #[test]
    fn cooperative_cancel_aborts_benchmark() {
        let corpus = default_corpus();
        let flag = AtomicBool::new(true);
        let err = run_core_benchmark_with_cancel(&corpus, 10, Some(&flag)).unwrap_err();
        assert!(matches!(err, BridgeError::Canceled(_)));
    }
}
