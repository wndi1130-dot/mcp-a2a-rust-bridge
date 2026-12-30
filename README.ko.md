<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/brand/hero-dark.svg">
  <img src=".github/brand/hero-light.svg" alt="mcp-a2a-rust-bridge. Rust 엔진 하나를 MCP와 A2A 두 방식으로 내놓음. 가운데 덩어리 하나에 모양이 다른 플러그 두 개가 달렸고, 네모난 MCP 플러그와 둥근 A2A 플러그가 각자 맞는 소켓에 꽂힌 그림." width="100%">
</picture>

# mcp-a2a-rust-bridge

[![CI](https://github.com/wndi1130-dot/mcp-a2a-rust-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/wndi1130-dot/mcp-a2a-rust-bridge/actions/workflows/ci.yml)

에이전트가 도구를 부르는 방식은 두 가지가 있음. MCP(Model Context Protocol)는 내 PC에서 도구를 띄워 표준 입출력으로 주고받고, A2A(Agent2Agent)는 HTTP로 다른 에이전트에게 일을 맡김. 어느 쪽으로 불러도 같은 Rust 엔진이 답하게 하고 싶어서 실행 파일 하나로 묶었고, HTTP나 비동기 프레임워크는 안 썼음. 엔진은 초안과 AI가 고친 글, 사람이 고친 글을 한국어는 어절, 영어는 단어 단위로 견줘 보고 AI 수정이 사람 수정에 얼마나 가까웠는지 점수를 매김.

[프로토콜 설명](docs/protocols.md) · [속도 측정](docs/benchmarks.md) · [설계 결정](DECISIONS.md) · [English](README.md)

## 한눈에 보기

| | |
|---|---|
| 도구 | `diff_words`, `evaluate_edit`, `batch_benchmark` |
| MCP | 표준 입출력으로 JSON-RPC 2.0을 주고받음. NDJSON과 `Content-Length` 프레이밍 둘 다 받음 |
| A2A | HTTP/1.1. Agent Card는 `/.well-known/agent.json`에 있고 `tasks/send`, `tasks/get`, `message/send`, `tasks/cancel`을 받음 |
| 안전 | `#![forbid(unsafe_code)]`를 걸었고, Clippy로 `unwrap`·`expect`·`panic`을 막아 둠 |
| 의존성 | `getrandom`, `serde`, `serde_json`, `similar` |
| 시험 | Rust 시험 101건(단위 90, 통합 11)이 Ubuntu와 Windows CI에서 통과함. Python·Node로 짠 종단 간 클라이언트도 따로 있음 |

2026년 12월에 잰 속도는 어떤 PC에서 어떤 설정으로 쟀는지까지 [docs/benchmarks.md](docs/benchmarks.md)에 적어 뒀음.

## 시작하기

Rust 툴체인이 있어야 함. `Cargo.toml`에는 `rust-version = "1.78"`이 적혀 있고, CI는 stable로 빌드함. Python 3과 Node.js는 데모 클라이언트를 돌릴 때만 필요함.

```bash
cargo build --release
```

MCP 서버로 띄우면 표준 입출력으로 주고받음.

```bash
./target/release/mcp-a2a-bridge mcp
```

Claude Desktop이나 Cursor 같은 MCP 호스트에는 아래처럼 등록하면 됨.

```json
{
  "mcpServers": {
    "edit-eval-bridge": {
      "command": "/path/to/mcp-a2a-bridge",
      "args": ["mcp"]
    }
  }
}
```

A2A HTTP 서버로 띄우고 Agent Card를 읽어 보려면 이렇게 함.

```bash
./target/release/mcp-a2a-bridge a2a --bind 127.0.0.1:8787
curl -s http://127.0.0.1:8787/.well-known/agent.json
```

curl로 `tasks/send`를 보내는 전체 예시는 [docs/protocols.md](docs/protocols.md#example-send-a-task-with-curl)에 있음.

두 프로토콜이 처음부터 끝까지 도는지는 Python과 Node 클라이언트로 확인할 수 있음.

```bash
python clients/python/demo_client.py
node clients/node/demo_client.mjs
```

## 안에서 도는 순서

```mermaid
flowchart LR
  H[MCP 호스트] -- stdio --> M[src/mcp.rs]
  P[A2A 클라이언트] -- HTTP --> A[src/a2a]
  M --> T[src/tools.rs]
  A --> T
  T --> C[src/core: 비교와 채점]
```

두 서버 모두 `src/tools.rs`에 있는 같은 도구 표를 부름. 그래서 거기에 도구를 하나 더하면 MCP `tools/list`와 A2A Agent Card에 같이 나타나고, 어느 쪽으로 불러도 같은 숫자가 돌아옴.

## 못 하는 것

- HTTP/2, TLS, chunked 요청 본문은 안 받음. 필요하면 앞에 리버스 프록시를 두면 됨([DECISIONS.md](DECISIONS.md)의 ADR-001).
- A2A 서버는 기본으로 루프백 주소에만 열림. 다른 주소에 열려면 `--allow-nonlocal`과 `--auth-token`을 둘 다 줘야 함.
- 작업은 메모리에만 들고 있어서 서버를 다시 켜면 사라짐. 작업 목록은 기본 1024건까지 담고, 꽉 차면 끝난 작업 가운데 오래된 것부터 지움.
- A2A 작업 `id`는 한 번만 받음. 같은 `id`로 다시 보내면 `-32602`가 돌아옴.
- CI는 Ubuntu와 Windows에서만 돌림. 다른 플랫폼에서는 시험해 보지 않았음.

## 더 보기

- [docs/protocols.md](docs/protocols.md): 메서드, 상한값, 옵션 전부와 구조 그림
- [docs/benchmarks.md](docs/benchmarks.md): Rust와 Python `difflib` 속도 비교, 프로토콜 왕복 시간
- [docs/STATE_MACHINE_AUDIT.md](docs/STATE_MACHINE_AUDIT.md): 상태가 남는 흐름과 동시에 도는 흐름을 7칸 표로 점검한 기록
- [DECISIONS.md](DECISIONS.md): 설계 결정 기록(ADR)
- [AGENTS.md](AGENTS.md): 코딩 에이전트가 꼭 지켜야 할 규칙과 모듈 지도

## 라이선스

MIT. Copyright (c) 2026 Seokhwan An. 원문은 [LICENSE](LICENSE)에 있음.

<sub>[귀제비](https://wndi1130-dot.github.io/)가 만들었음</sub>
