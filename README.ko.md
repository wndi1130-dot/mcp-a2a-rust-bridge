# mcp-a2a-rust-bridge

[![CI](https://github.com/wndi1130-dot/mcp-a2a-rust-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/wndi1130-dot/mcp-a2a-rust-bridge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.78%2B-orange.svg)](Cargo.toml)
[![Unsafe](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](src/lib.rs)

[English Documentation (README.md)](README.md)

**단일 제로-언세이프(zero-unsafe) Rust 코어 엔진을 두 가지 표준 에이전트 프로토콜 — Anthropic MCP (JSON-RPC 2.0 stdio)와 Google A2A (HTTP/1.1 + Agent Card) — 로 동시 노출하는 크로스랭귀지 멀티에이전트 브리지입니다.**

2026년 멀티에이전트 아키텍처는 두 계층의 표준 상호운용성을 동시에 요구합니다.
1. **MCP (Model Context Protocol)**: IDE·코딩 에이전트·Python/TypeScript 오케스트레이터에서 자식 프로세스 stdio 파이프로 저지연 도구 호출(중문 기준 왕복 p50 1.850 ms, 코어 diff 22.0~241.2 µs).
2. **Google A2A (Agent2Agent)**: HTTP 서비스 탐색(`/.well-known/agent.json`)과 상태 전이 이력을 갖춘 에이전트 간 작업 위임(`tasks/send`, `tasks/get`, `message/send`).

`mcp-a2a-rust-bridge`는 외부 HTTP/비동기 프레임워크 의존성 없이(`std::net::TcpListener` + `getrandom`/`serde`/`serde_json`/`similar`, 전체 Cargo.lock 엔트리 17개) Windows·Linux·macOS 전 플랫폼에서 빌드되는 단일 바이너리로 두 프로토콜을 제공하며, 실전 LLM 문서 교정 평가 문제를 범용화한 **다국어(한국어 어절·영어 단어) 정밀 Diff & Edit-Eval 채점 엔진**을 탑재했습니다.

![mcp-a2a-rust-bridge architecture](docs/architecture.svg)

---

## 주요 기능

- **순수 결정론적 Rust 도메인 코어 (`src/core/`)**
  - `diff_words`: 줄 단위 Patience 닻 + 글자 단위 Myers diff + 고정점 어절 경계 확장으로 한국어 띄어쓰기 교정(`갈래로나누었다.` → `갈래로 나누었다.`)에서도 어절 중간 절단 0건 및 무손실 복원(`apply_hunks`)을 보장합니다.
  - `evaluate_edit`: 동일 AI 초안 위에서 모델 수정본과 사람 정답본을 비교해 위치 정밀도/재현율/F1(`spot_*`), 내용 완전 일치 F1(`exact_*`), 편집률·보존률, 과잉 수정(`candidate_only`), 누락 수정, 문자·어절 편집 거리를 계산합니다.
  - `batch_benchmark`: 복수 `(draft, candidate, reference)` 샘플을 일괄 채점해 micro/macro F1과 보존률 평균을 반환합니다.
- **프로토콜 1 — 표준 MCP JSON-RPC 2.0 stdio 서버 (`mcp-a2a-bridge mcp`)**
  - `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call` 지원.
  - 표준 NDJSON과 `Content-Length` 프레이밍 자동 감지, 4 MiB 프레임 상한, 명시적 세션 상태 머신(`Uninitialized → Initializing → Ready → Closed`), stdin EOF 시 깔끔한 종료.
- **프로토콜 2 — 표준 Google A2A HTTP/1.1 서버 (`mcp-a2a-bridge a2a`)**
  - `GET /.well-known/agent.json` (`/.well-known/agent-card.json` 별칭 포함): 3종 스킬과 입출력 모드를 담은 표준 Google A2A Agent Card 반환.
  - `POST /`: JSON-RPC 2.0 `tasks/send`, `message/send`, `tasks/get`, `tasks/cancel`.
  - `GET /health`: 상태 및 작업 원장 텔레메트리 반환.
  - 견고한 표준라이브러리 HTTP 서버: 소켓 읽기/쓰기 5초 타임아웃, 헤더 16 KiB·본문 2 MiB 상한(`413` 사전 거부), RAII 동시 연결 상한(32, 초과 시 `503`), 논블로킹 `accept()` + 10ms 폴링 및 loopback 깨우기 종료, 선택적 `--idle-timeout-secs`, 메모리 상한이 보장된 인메모리 `TaskLedger`(`submitted → working → completed | failed | canceled`, 진행 중 작업 보호 + 종단 작업 FIFO 축출).
- **무의존성 크로스랭귀지 E2E 레퍼런스 클라이언트**
  - Python 3 표준라이브러리 클라이언트: [`clients/python/demo_client.py`](clients/python/demo_client.py)
  - Node.js ESM 클라이언트: [`clients/node/demo_client.mjs`](clients/node/demo_client.mjs)

---

## 빠른 시작

### 1. 빌드 및 테스트

```bash
cargo fmt -- --check
cargo clippy --all-targets -- -D warnings
cargo test -j 2
cargo build --release -j 2
```

### 2. MCP stdio 서버 실행

```bash
./target/release/mcp-a2a-bridge mcp
```

### 3. Google A2A HTTP 서버 실행

```bash
./target/release/mcp-a2a-bridge a2a --bind 127.0.0.1:8787
```

### 4. Python / Node 크로스랭귀지 E2E 검증 실행

```bash
python clients/python/demo_client.py
node clients/node/demo_client.mjs
```

---

## 실측 벤치마크

`Windows 11 AMD64`, `rustc 1.100.1 --release`, `Python 3.13.13` 환경에서 한국어+영어 이중언어 코퍼스([`evals/corpus.json`](evals/corpus.json)) 각 300회 반복 실측 결과입니다. 상세 수치와 재현 절차는 [`evals/BENCHMARK_REPORT.md`](evals/BENCHMARK_REPORT.md)와 [`evals/results.json`](evals/results.json)을 참고하세요.

### Rust 코어 vs 순수 Python `difflib` 기준선

| 구간 (한+영) | 글자 수 | `diff_words` Rust p50 | `diff_words` Python p50 | Diff 배속 | `evaluate_edit` Rust p50 | `evaluate_edit` Python p50 | Eval 배속 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short` | 95 | 22.0 µs (41,868 ops/s) | 144.7 µs (6,613 ops/s) | **6.33×** | 69.0 µs (13,341 ops/s) | 359.8 µs (2,632 ops/s) | **5.07×** |
| `medium` | 498 | 152.7 µs (5,969 ops/s) | 2,113.4 µs (445 ops/s) | **13.40×** | 825.9 µs (1,188 ops/s) | 8,031.9 µs (122 ops/s) | **9.75×** |
| `long` | 2,504 | 241.2 µs (3,851 ops/s) | 6,201.6 µs (156 ops/s) | **24.75×** | 1,135.1 µs (852 ops/s) | 99,652.4 µs (10 ops/s) | **87.25×** |

### 실제 프로토콜 왕복 지연 (중문 한+영 문서, 100회 호출)

| 전송 계층 | 작업 | p50 지연 | p95 지연 | 처리량 |
|---|---|---:|---:|---:|
| **MCP stdio (NDJSON)** | `tools/call` (`evaluate_edit`) | **1.850 ms** | **2.710 ms** | 515.1 req/s |
| **Google A2A HTTP/1.1** | `POST /` `tasks/send` (비풀링 `urllib`) | **10.883 ms** | **22.923 ms** | 79.7 req/s |

---

## 엔지니어링 품질 기준 및 문서

- 전체 크레이트 `#![forbid(unsafe_code)]`, 런타임·라이브러리 경로 `unwrap`/`expect`/`panic` 컴파일 타임 차단(`#![deny(...)]`).
- Rust 단위 시험 90건 + 실 프로세스·동시성 통합 시험 11건 = **총 101건 통과**, GitHub Actions(Ubuntu + Windows)에서 Python/Node 실제 E2E까지 자동 검증.
- [`docs/STATE_MACHINE_AUDIT.md`](docs/STATE_MACHINE_AUDIT.md): 7칸 상태 기계 검수표.
- [`DECISIONS.md`](DECISIONS.md): 주요 아키텍처 의사결정 기록(ADR).
- [`AGENTS.md`](AGENTS.md): 코딩 에이전트용 불변조건·모듈 맵.

## 라이선스

MIT — Copyright (c) 2026 Seokhwan An. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
