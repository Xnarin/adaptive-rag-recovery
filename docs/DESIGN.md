# `adaptive-rag-recovery` 최종 동결 설계서 (v2.1)

> **한 줄 정의:** 법무·계약·약관 검토팀을 위해 계약서 검색 과정에서 발생하는 **문서 선택·청킹·랭킹 실패를 분해**하고, 런타임에 관측 가능한 근거 상태만으로 **재검색 여부·복구 전략·답변 거절을 결정**하는 Hybrid RAG 백엔드 (`FastAPI` + `PostgreSQL/pgvector`).
>
> **핵심 면접 메시지 3축:**
> 1. **검색 엔지니어링** — 검색 실패가 어디서 발생하는지 어떻게 단계별로 밝혀냈는가?
> 2. **Agent 엔지니어링** — LLM에게 재검색/복구 판단을 맡기는 것이 규칙 기반(`if`)보다 실제로 유리했는가? (Oracle 상한선 대비)
> 3. **백엔드 엔지니어링** — 동시 요청에서 발생한 실제 병목을 어떻게 관측하고 해결했는가?

---

## 1. 비즈니스 문제 정의 & 데이터셋 기준선

### 1.1 왜 `Abstention`과 `Fail-Closed`가 필수인가?
- **대상 도메인:** 사내 법무·계약·보험 약관 검토팀의 계약서 조항 Q&A.
- **비용 비대칭:** 없는 조항을 지어내거나 해지·면책 조건을 반대로 안내하는 **오답(환각) 비용**이, 근거 부족 시 `ABSTAIN`을 반환해 **담당자에게 에스컬레이션하는 비용**보다 압도적으로 크다.
- **따라서 목표는 단순 Recall 극대화가 아니라:** *(1) 근거를 찾되 실패 시 최소 비용으로 복구하고, (2) 복구 후에도 근거가 부족하면 추측하지 않고 거절하며, (3) 검증된 원문 인용만 반환하는 것*이다.

### 1.2 `LegalBench-RAG-mini` 실측 스펙 및 원 논문 기준선 검증

| 서브 데이터셋 | 문서 유형 | Mini 문서 수 | Mini 총 글자 수 | 문서당 평균 글자 수 | Mini 질문 수 | 비중 (글자 수) |
|---|---|---:|---:|---:|---:|---:|
| **PrivacyQA** | 앱 개인정보처리방침 | **7** | `176,864` | ~25,266 | 194 | 2.0% |
| **ContractNLI** | 비밀유지계약서 (NDA) | **18** | `184,267` | ~10,237 | 194 | 2.1% |
| **CUAD** | 일반 상업 계약서 | **29** | `1,211,773` | ~41,785 | 194 | 14.0% |
| **MAUD** | M&A 합병 계약서 | **18** | **`7,109,200`** | **~394,956** | 194 | **81.9%** |
| **합계** | **4개 법률 도메인** | **72** | **`8,682,104`** | ~120,585 | **776** | **100%** |

- **원 논문(`arXiv:2408.10343`, OpenAI `text-embedding-3-large` 기준) 정확한 수치 구분:**
  - **Table 4 (`Naive` 고정 500자, overlap 0):** 문자 단위 `Char-Recall@4 = 21.30%` *(질문 정답률이 아니라 문자 스팬 재현율)*
  - **Table 5 (`RCTS` 500자, overlap 0):** 문자 단위 `Char-Recall@4 = 16.90%`
  - **우리 프로젝트의 `A0` 기준선:** `Qwen/Qwen3-Embedding-0.6B`를 사용하므로 원 논문 수치를 그대로 인용하지 않고, **동일한 Naive 고정 500자 분할로 `A0`를 직접 실측**한다.
- **데이터 확보 및 고정:** HuggingFace 바이트 동일 미러(`awinml/legalbench-rag`) 또는 공식 Dropbox에서 확보 후 1일 차에 72문서 + 776질문을 `splits/manifest.json`과 `frozen.sha256`으로 고정.

### 1.3 사전 차단하는 평가·DB 6대 함정

| # | 함정 | 해결책 (코드·테스트로 강제) |
|---|---|---|
| **1** | **공식 평가 코드의 중첩 스팬 이중 집계 버그**<br>(`run_benchmark.py`에서 `validate_snippet_list` 주석 처리) | `tests/test_metrics_union.py`에 **최소 반례(`Recall > 1.0` 재현)**를 먼저 증명하고, 동일 파일 스팬 **구간 병합(Interval Union)**으로 `0 <= Recall, Precision <= 1` 강제 |
| **2** | **청크 크기 부풀리기 착시** (`StrucChunk` Table 8·9) | 고정 `k` 외에 **동일 문자 예산 `Recall@B` (`B = 2000, 4000, 8000`자)**를 주 지표로 고정 |
| **3** | **헤더 주입 시 원본 문자 오프셋 드리프트** | DB에 `raw_text`(원본 슬라이스 불변)와 `indexed_text`(헤더 포함 검색용) 분리 저장. 72문서 전수 `raw_content[s:e] == raw_text` 단위 테스트 |
| **4** | **질문 속 계약서명 + MAUD 81.9% 편중** | 실패를 **Stage 1 (`Doc Hit@k`)**과 **Stage 2 (`Conditional Span Recall`)**로 분리 계측 |
| **5** | **랜덤 분할 누수 & 문서 내 질문 상관성** | **문서 단위 계층 분할**(`dev 29문서 / eval 43문서`, PrivacyQA `3:4`) + **문서 클러스터 부트스트랩 95% CI & 순열 검정** |
| **6** | **정답 데이터 유출(Label Leakage) 위험** | `Gate`/`Router`가 **런타임 관측 가능 상태(`ObservableState`)**만 입력받도록 Pydantic 타입 레벨에서 정답 필드 원천 차단 + 누수 단위 테스트 |

---

## 2. 핵심 연구 질문 (3대 축)

1. **Track A — 검색 실패 분해:** 72개 계약서에서 Naive 고정 500자 검색(`A0`)이 실패하는 원인은 **문서 미적중(Stage 1) · 조항 절단(Stage 2) · 범용 리랭커 역전(Stage 3)** 중 어디에 얼마나 분포하며, 동일 문자 예산(`4,000`자)에서 각 개선 단계(`Header`, `StrucChunk`, `Hybrid RRF`, `Reranker`)의 순수 기여도는 얼마인가?
2. **Track B — 복구 의사결정 (프로젝트 최우선 핵심):** 검색이 불완전할 때 **① 재검색 여부 판단(Trigger)**과 **② 복구 행동 선택(Action)**을 각각 규칙(`B2`)과 LLM(`B3a`/`B3b`)에 맡기면, 1-pass(`B0`) · 무조건 재검색(`B1`) · 이론적 상한선 `Oracle(B4)` 대비 **`ΔRecall@4000`, `Recovery/Regression Rate@τ`, `Abstention F1`, `Cost per Query / Successful Retrieval`**이 어떻게 달라지는가?
3. **Track C — 백엔드 성능·동시성 병목:** `FastAPI` + `pgvector` 환경에서 `Exact Scan` vs `HNSW`의 정확도·지연 트레이드오프는 어떠하며, 동시 요청(`c = 1, 5, 10, 30`) 시 **실제 병목이 어디서 발생하고(관측 우선)** 개선 후 `p95`와 처리량이 얼마나 좋아지는가?

---

## 3. 시스템 아키텍처 & 스코프 경계

> [!IMPORTANT]
> **3주 완주를 위한 명확한 스코프 경계**
> - **필수 (Core):** `LegalBench-RAG-mini`, Track A 실패 분해, `Recall@4000`, Hybrid RRF, 리랭커 역전 분석, Track B `B0/B1/B2/B3a/B3b/B4(Oracle)`, 답변 거절 40건 & 인용 검증, `FastAPI + pgvector:pg17`, 동시성·지연시간 병목 계측 및 해결, `Exact vs HNSW` 기본 비교.
> - **선택 (시간 남으면):** `POST /v1/query/stream`(Fail-Closed Stage-SSE), 판별기(NLI/LLM-judge) 교차검증, 쿼리 캐시 *(단, 병목 관측 후 실제 효과가 증명될 때만 도입)*.
> - **제외 (v1 범위 밖):** 전체 코퍼스(`79M`자) 확장, `LangGraph`, `Redis`, `MCP`, `ACL`, `GraphRAG/Neo4j`, 별도 프론트엔드.

```mermaid
flowchart TD
    subgraph Offline["1. 오프라인 인제스션 (로컬 청킹 + Colab GPU 배치 캐시)"]
        RAW["원본 .txt (72건)"] --> CHUNK["청킹 (Naive 500자 / StrucChunk, raw_offset 불변)"]
        CHUNK --> CACHE["Colab GPU 배치 임베딩 (Qwen3-0.6B, 1024d) -> .parquet 캐시"]
        CACHE --> PG[("PostgreSQL 17 + pgvector 0.8 + tsvector GIN + pg_trgm")]
    end

    subgraph Online["2. 온라인 복구 의사결정 파이프라인 (FastAPI)"]
        Q["사용자 질의"] --> P1["Pass 1: Hybrid Search (pgvector + tsvector RRF, 4,000자 예산)"]
        PG --> P1
        P1 --> OBS["ObservableState 생성 (정답 정보 0%, 런타임 신호만)"]
        OBS --> DEC{"Trigger & Action 결정 (B0 / B1 / B2 / B3a / B3b)"}
        DEC -- "ANSWER" --> GEN["Structured Answer + Verbatim Quote 생성 (Haiku 5.5)"]
        DEC -- "FILTER_DOCUMENT" --> T1["문서 제목 trgm 매칭 -> 문서 필터 재검색"]
        DEC -- "EXPAND_NEIGHBORS" --> T2["상위 청크 인접 조항(chunk_index ± 1) 확장"]
        DEC -- "REWRITE_QUERY" --> T3["법률 키워드 중심 재질의 + Hybrid 재검색"]
        DEC -- "ABSTAIN" --> ABS["ABSTAIN 반환"]
        T1 --> GEN
        T2 --> GEN
        T3 --> GEN
        GEN --> VERIFY{"결정론적 인용 검증 (Validity: 원문 quote 일치)"}
        VERIFY -- "통과" --> OUT["JSON 응답 + Stage Trace (Fail-Closed)"]
        VERIFY -- "미검증" --> ABS
    end
```

### 3.1 기술 스택 & 컴퓨트 역할 분리

| 계층 | 선택 기술 | 비고 |
|---|---|---|
| **Runtime & API** | `Python 3.12+`, `FastAPI`, `Pydantic v2`, `uvicorn`, `uv` | 비동기 백엔드, 엄격한 입출력 스키마 |
| **Database** | **`pgvector/pgvector:pg17`** (단일 Docker 컨테이너) | `pgvector 0.8+`(`hnsw.iterative_scan`) + `tsvector` GIN + `pg_trgm`, `psycopg[binary,pool]` v3 async |
| **Embedding (`$0`, `1024d` 통일)** | 주 모델: **`Qwen/Qwen3-Embedding-0.6B`** (`1024d`, `32K`)<br>비교군 (`Track A-E`): **`BAAI/bge-m3`** (`1024d`, Colab GPU) · **`gemini-embedding-001`** (`output_dimensionality=1024` MRL + L2 정규화, Gemini Free Tier) | 오프라인 대량 배치는 Colab GPU / API로 `.parquet` 캐시(`(embedder_id, sha256(indexed_text))` 키). 라이브 단건 질의는 로컬 CPU(또는 API) 인코딩 *(정확도·지연·NDA 보안 트레이드오프 비교!)* |
| **Reranker (`$0`, 진단용)** | **`Qwen/Qwen3-Reranker-0.6B`** (`0.6B`, `32K`) | Colab GPU 배치로 Track A `A4a/A4b` 역전 진단 전용 |
| **Generation & Router LLM** | **`Claude Haiku 5.5`** (`anthropic` SDK) | Track B 생성(`B0~B3b`) 및 라우터(`B3a/B3b`). 비용은 실측 후 리포트에 기록 *(사전 추정치: 수 달러 이내 소액)* |
| **Observability & CI** | JSONL Stage Trace (`logs/traces.jsonl`), `pytest` + `ruff` + `mypy` + 불변식 하네스 + GitHub Actions | Mock Embedder/LLM 기반 `$0` 자동 회귀 테스트 + `pgvector:pg17` 통합 테스트 |

---

## 4. 데이터베이스 스키마 & 핵심 SQL (`sql/schema.sql`)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE documents (
    id              BIGSERIAL PRIMARY KEY,
    file_path       TEXT NOT NULL UNIQUE,
    sub_dataset     TEXT NOT NULL,                 -- privacy_qa | contractnli | cuad | maud
    doc_title       TEXT NOT NULL,                 -- 파일명 + 도입부 기반 정규화 제목
    content_sha256  TEXT NOT NULL,
    char_length     INTEGER NOT NULL,
    raw_content     TEXT NOT NULL,                 -- 오프셋 무결성 기준 원문
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_documents_title_trgm ON documents USING gin (doc_title gin_trgm_ops);

CREATE TABLE chunks (
    id              BIGSERIAL PRIMARY KEY,
    document_id     BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    index_profile   TEXT NOT NULL,                 -- 'naive_500' | 'naive_500_hdr' | 'struct_hdr'
    embedder_id     TEXT NOT NULL,                 -- 'qwen3-0.6b' | 'bge-m3' | 'gemini-001'
    chunk_index     INTEGER NOT NULL,              -- 문서 내 순차 번호 (EXPAND_NEIGHBORS용)
    section_path    TEXT NOT NULL DEFAULT '',
    start_char      INTEGER NOT NULL,
    end_char        INTEGER NOT NULL,
    raw_text        TEXT NOT NULL,                 -- 불변: documents.raw_content[start_char:end_char]
    indexed_text    TEXT NOT NULL,                 -- 검색/임베딩용 ([Document | Section] + raw_text)
    embedding       vector(1024) NOT NULL,         -- 모든 비교 임베더 1024d 통일 (L2 정규화)
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', indexed_text)) STORED,
    CONSTRAINT chk_span_valid CHECK (start_char >= 0 AND end_char > start_char),
    CONSTRAINT uq_chunk_profile_emb_seq UNIQUE (document_id, index_profile, embedder_id, chunk_index)
);
CREATE INDEX idx_chunks_profile_emb_doc ON chunks (index_profile, embedder_id, document_id, chunk_index);
CREATE INDEX idx_chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX idx_chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
```

- **Hybrid RRF 쿼리 핵심:** `SET LOCAL hnsw.iterative_scan = strict_order;` + `SET LOCAL hnsw.ef_search = %(ef_search)s;`를 트랜잭션 내에서 지정해 `FILTER_DOCUMENT`(`document_id = ANY(...)`) 시 HNSW 필터 기아를 방지하고, `Exact Scan` 비교 실험 시에는 `SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = off;`로 동일 쿼리 경로를 공정 비교한다.

---

## 5. 런타임 관측 가능 상태(`ObservableState`) & 복구 행동 설계 (누수 원천 차단)

### 5.1 정답 유출 차단 계약 (`src/adaptive_rag/agent/state.py`)

| 구분 | 포함 항목 |
|---|---|
| **허용 (`ObservableState`)** | `query`(원질의), `catalog_doc_matches`(질의와 `documents.doc_title`의 `pg_trgm` 상위 매칭 목록 — 실제 서비스에서도 공개된 문서 카탈로그), Pass 1 검색 청크(`chunk_id`, `doc_title`, `section_path`, `raw_text`, `cosine_sim`, `fts_score`, `rrf_score`), 점수 분포 요약(`top1_sim`, `top1_rrf - top5_rrf` 마진, 상위 청크 문서 집중도), 텍스트 패턴 신호(교차 참조 표현 `"as defined in Section..."` / 문장 경계 절단 여부) |
| **엄격 금지 (타입에 부재)** | `gold_file_path`, `gold_spans`, `actual_recall`, `oracle_failure_type` — `eval/` 계층에만 존재하며 `agent/` 모듈은 평가 라벨을 import하지 못하도록 단위 테스트로 강제 |

### 5.2 5-액션 공간 (종료 2종 + 복구 도구 3종, `MAX_RETRIES = 1`, 최종 문맥 `4,000`자 통일)

| 액션 | 의도된 발동 조건 (런타임 관측 신호만 사용) | 실행 동작 |
|---|---|---|
| **`ANSWER`** | 상위 문서 일치 + 점수 마진 충분 + 조항 완결 | Pass 1 문맥(`4,000`자)으로 답변 생성 |
| **`FILTER_DOCUMENT`** | 질의 내 계약서/당사자명이 카탈로그(`pg_trgm`)에는 고신뢰 매칭되나 Pass 1 상위 청크의 `doc_title`과 불일치 | 매칭된 후보 `document_id`(상위 1~2건)로 필터링해 Hybrid 재검색 → 최종 `4,000`자 패킹 |
| **`EXPAND_NEIGHBORS`** | 문서는 일치하나 상위 청크에 문장 경계 절단 또는 인접 맥락 부족 신호 존재 | 상위 청크의 `chunk_index ± 1` 후보를 최대 `6,000`자까지 수집한 뒤, **최종 생성기 전달 및 `Recall@4000` 평가는 모든 실험군과 동일하게 `4,000`자로 재패킹 통일** |
| **`REWRITE_QUERY`** | 문서 불일치도 절단 신호도 없으나 `top1_sim` / `fts_score`가 낮고 점수 마진이 편평(용어 불일치) | 핵심 법률 키워드·동의어로 재질의해 Sparse 비중을 높인 Hybrid 재검색 → 최종 `4,000`자 패킹 |
| **`ABSTAIN`** | 카탈로그 매칭 문서 부재 또는 재탐색 후에도 근거 신호 임계치 미달 | 추측하지 않고 `ABSTAIN` + 사유 반환 |

> [!NOTE]
> **원거리 조항 참조(`Section 15.3` 등) 대응 원칙:** 지금 당장 `FOLLOW_REFERENCE` 도구를 미리 추가하지 않는다. 1주차(4~7일) `dev` 실패 원인 분석에서 원거리 조항 참조 실패 비중이 실제로 유의미하게 관측될 때만 데이터 근거로 추가를 검토한다.

---

## 6. 3-Track 실험 설계 (무누수 분할 · 1요인 분리 · 통계 검정)

### 6.1 무누수 개발-동결-평가 프로토콜 (`splits/manifest.json` 고정)
- **문서 단위 계층 분할:** 질의를 소속 문서 기준으로 `dev` **29문서 (~314문항)** / `eval` **43문서 (~462문항)**로 분리 (`PrivacyQA 3:4`, `ContractNLI 7:11`, `CUAD 12:17`, `MAUD 7:11`).
- **검색 대상 코퍼스는 72문서 전체 유지:** `dev`와 `eval` 모두 DB 검색 인덱스는 **72문서 전체**를 유지해 검색 난이도(distractor 수)가 인위적으로 쉬워지는 것을 방지한다. *(단, `dev` 오류 분석·청커 설계·임계치 튜닝 단계에서는 `eval` 문서 본문 및 질의를 절대 열람하지 않는다.)*

| 단계 | 사용 질의 | 수행 작업 |
|---|---|---|
| **1. 개발** | `dev` 29문서 (~314문항) | Track A (`A0~A4b`) 비교 및 **우승 검색기 확정** + `B2` 규칙 임계치·`B3` 프롬프트 튜닝 |
| **2. 동결** | — | 우승 검색기·파라미터·프롬프트·코드 해시(`frozen.sha256`) 커밋 고정 |
| **3. 최종 평가** | `eval` 43문서 (~462문항) | **동결 후 단 1회 개봉**하여 Track A 및 Track B 전체 비교 보고 |

- **통계 검정:** 동일 문서 내 질문 상관성을 반영한 **문서 클러스터 부트스트랩 95% CI & 짝지은 순열 검정(양측 `α = 0.05`)**.

### 6.2 Track A — 검색 실패 분해 (비용 `$0`, 72문서 인덱스 유지)
- **`dev` 29문서 질의로 `A0~A4b` 비교 및 우승 검색기 선정 → 동결 후 `eval` 43문서 질의로 최종 수치 보고.**
- 모든 Arm은 동일 임베딩(`Qwen/Qwen3-Embedding-0.6B`, `1024d`)과 동일 문자 예산(`B = 2000, 4000, 8000`자)으로 비교한다.

| Arm | 구성 | 분리하는 요인 |
|---|---|---|
| **A0 (Baseline)** | **Naive 고정 500자 (overlap 0)** + Dense (`pgvector`) | 기준선 (`Qwen3-0.6B` 직접 실측) |
| **A1 (+Header)** | `A0` + `[Document \| Section]` 헤더를 `indexed_text`에 추가 | **Stage 1 (`Doc Miss`)** 해소의 순수 기여도 |
| **A2 (+StrucChunk)** | 조항 경계 기반 구조 인식 청킹(목표 500~1,000자, 상한 1,200자) + 헤더 + Dense | **Stage 2 (조항 절단 해소)**의 순수 기여도 |
| **A3 (+Hybrid RRF)** | `A2` + `pgvector` + `tsvector` RRF (`k=60`) | 법률 용어·고유명사 어휘 매칭의 순수 기여도 |
| **A4a (Rerank — Raw)** | `A0` Top-50 → `Qwen3-Reranker-0.6B` (Colab GPU) | 원 논문 범용 리랭커 역전 현상 재현 및 분해 |
| **A4b (Rerank — Enriched)** | `A3` Top-20 → `Qwen3-Reranker-0.6B` | 구조 청킹·헤더·좁은 후보 풀에서 리랭커 회복 여부 검증 |
| **A-E (Embedder 비교)** | `A2`/`A3` 청크 고정 + 임베더만 교체:<br>`qwen3-0.6b` vs `bge-m3` vs `gemini-embedding-001` (`1024d` MRL+L2) | 임베딩 모델 자체의 기여도 + 오픈소스 로컬 vs 상용 API(정확도·지연·NDA 데이터 약관) 트레이드오프 *(전체 행렬 3배 확장 금지 — 우승 청킹 1개 프로필에서만 1요인 비교)* |

### 6.3 Track B — 복구 의사결정 & 답변 거절 (프로젝트 최우선, 160문항)
- **평가셋 (`eval` 43문서에서만 추출):**
  - **답변 가능 120문항:** 4개 서브 데이터셋별 30문항 층화 추출.
  - **답변 불가 40문항 (`eval/unanswerable_40.jsonl`, 직접 제작·원문 전수 검증):** `U1` 20건(`eval`에 실존하는 계약서 + 그 계약서에 없는 조항), `U2` 10건(코퍼스에 없는 회사/계약서), `U3` 10건(계약서 본문 밖 정보).
- **1요인 순차 분리 비교 Arm (전부 `dev`에서 선정·동결한 Track A 우승 검색기 + 최종 `4,000`자 예산 통일):**

| Arm | 재검색 여부 판단 (Trigger) | 복구 행동 선택 (Action) | 인접 대조군 대비 분리하는 요인 |
|---|---|---|---|
| **B0** | 안 함 (1-Pass) | 없음 | 복구 없는 기준선 |
| **B1** | **항상 (Always-Retry)** | **규칙 (Rule Action)** *(매칭 없으면 기본값 `EXPAND_NEIGHBORS`)* | `B0` 대비 무조건 재검색의 비용·`Regression Rate` |
| **B2** | **규칙 (Rule Gate)** | **규칙 (Rule Action)** | `B1` 대비 **규칙 게이트만의 순수 효과** (행동 선택기 동일) |
| **B3a** | **LLM 판단** | **규칙 (Rule Action)** | `B2` 대비 **재검색 여부 판단을 LLM에 맡겼을 때의 순수 효과** |
| **B3b** | **LLM 판단** | **LLM 선택** | `B3a` 대비 **복구 도구 선택까지 LLM에 맡겼을 때의 순수 효과** |
| **B4 (Oracle)** | 정답 기준 최적 *(평가 전용)* | 정답 기준 최적 *(평가 전용)* | 행동 후보 공간의 **이론적 상한선** (도구 한계 vs 판단 한계 분리) |

> [!TIP]
> **결과 중립 원칙:** `B3b`가 `B2`를 이겨야 성공인 실험이 아니다. 만약 `B2`(규칙 기반)가 `B3b`(LLM 기반)보다 낮은 `Regression Rate`·비용·`p95`로 동등 이상의 복구 효율을 보인다면, 규칙 기반 정책을 채택하는 근거 자체를 핵심 엔지니어링 결론으로 제시한다.

- **Track B 핵심 지표 (연속·임계치·비용·인용 명확화):**
  1. **복구 의사결정 (문자 예산 `4,000`자 통일):**
     - **주 지표 (연속):** 평균 **`ΔRecall@4000`** (`Recall_final - Recall_pass1`) 및 최종 `Recall@4000`
     - **보조 지표 (사전 정의 임계치 `τ`, 기본 `τ = 0.80`):**
       - **`Recovery Rate@τ`**: `P(Recall_final >= τ | Recall_pass1 < τ)` (최초 실패 중 임계치 이상 복구 비율)
       - **`Regression Rate@τ`**: `P(Recall_final < τ | Recall_pass1 >= τ)` (최초 성공 중 임계치 미만 훼손 비율) + 연속 하락 비율 `P(Recall_final < Recall_pass1)` 병기
       - **`Unnecessary Retry Rate`**: 최초 성공(`Recall_pass1 >= τ`) 질의 중 불필요하게 재검색을 실행한 비율
     - **민감도 분석:** `τ ∈ {0.50, 0.80, 1.00}` 전 구간 결과를 함께 표로 보고해 임계치 선택에 결론이 흔들리지 않는지 검증.
  2. **비용·지연 지표 (평가 대상에 따른 3단 분리):**
     - **전체 평가셋 (160문항):** `Cost per Query`, `Cost per Successful Retrieval` (`Recall@4000 >= τ` 달성 1건당 비용), `p95 Latency`
     - **수동 검수 표본 (40문항):** `Cost per Correct Answer` *(실제 답변 정확도가 검증된 표본에서만 산출)*
  3. **답변 거절 & 인용 4단 분리:**
     - `Abstention Precision / Recall / F1` (100% 결정론적)
     - `Citation Validity` (100% 결정론적: 인용 `quote`가 전달 청크 원문에 실제 존재하는가 — 미검증 시 `ABSTAIN` Fail-Closed)
     - `Citation Gold-Span Overlap` (100% 결정론적: 인용 스팬이 정답 스팬과 겹치는가)
     - `Claim Support` (샘플 40문항 **Arm 라벨 블라인드 수동 검수**: 동일 질문의 각 Arm 답변을 실험군 이름을 가린 채 채점해 확증 편향 방지; 판별기 자동 교차검증은 시간 여유 시 후순위)


### 6.4 Track C — 백엔드 성능·동시성 병목 실험 (`eval/bench_backend.py`)
> [!TIP]
> **원칙: 병목을 먼저 계측한 뒤 해결책을 고른다.** 스레드풀 격리나 쿼리 캐시를 사전 확정하지 않고, 프로파일링 수치로 병목 지점(CPU 임베딩 이벤트 루프 블로킹 vs `psycopg` 풀 경합 vs `pgvector` 스캔)을 먼저 증명한 뒤 최소 개입으로 개선 전/후를 비교한다.

1. **기본 인덱스 트레이드오프:** Mini(`~1.5만` 청크)에서 **`Exact Scan` vs `HNSW (ef_search = 40, 100, 200)`**의 `Recall@4000`, `p50/p95` 지연, 인덱스 메모리 비교.
2. **동시 요청 부하 테스트:** `FastAPI` `/v1/query`(검색 + 단건 CPU 임베딩, LLM은 Mock 또는 고정 지연)에 동시 요청 **`c = 1, 5, 10, 30`**을 가해 단계별 지연 분해(`embed_ms`, `db_ms`, `queue_wait_ms`, `total_p95_ms`, `QPS`) → 확인된 1번 병목을 고쳐 Before/After 실측.

---

## 7. 디렉토리 구조 (`adaptive-rag-recovery/`)

```text
adaptive-rag-recovery/
├── .github/workflows/ci.yml        # ruff + pytest (pgvector 서비스 컨테이너, API $0)
├── docker-compose.yml              # pgvector/pgvector:pg17 단일 컨테이너
├── pyproject.toml                  # uv 관리 (fastapi, psycopg, pgvector, pydantic, pytest)
├── sql/schema.sql                  # documents / chunks / HNSW + GIN + trgm DDL
├── src/adaptive_rag/
│   ├── __init__.py
│   ├── config.py                   # Pydantic Settings (.env)
│   ├── db.py                       # async psycopg3 pool + iterative_scan / exact_scan 헬퍼
│   ├── ingestion/
│   │   ├── loader.py               # LegalBench-RAG-mini 로더 + 정규화 제목 추출
│   │   ├── chunker.py              # naive_500 vs structure_aware (오프셋 불변 보장)
│   │   ├── embedder.py             # .parquet 캐시 우선 조회 + 로컬 CPU 단건 인코딩
│   │   └── indexer.py              # SHA-256 멱등 증분 색인 + pgvector 벌크 적재
│   ├── retrieval/
│   │   ├── search.py               # Dense / Sparse / Hybrid RRF / FilterDoc / ExpandNeighbors
│   │   ├── reranker.py             # 캐시 조회 + Qwen3-Reranker-0.6B 어댑터
│   │   └── assembler.py            # 구간 병합 + 문자 예산(4,000자) 패킹
│   ├── agent/
│   │   ├── state.py                # ObservableState & Action 스키마 (정답 필드 원천 차단)
│   │   ├── policy.py               # B0 / B1 / B2(Rule) / B3a(LLM Trigger) / B3b(LLM Full)
│   │   ├── generator.py            # Claude Haiku 5.5 Structured Answer + Verbatim Validity 검증
│   │   └── pipeline.py             # End-to-End 오케스트레이터 + JSONL Stage Trace
│   └── api/
│       ├── app.py                  # FastAPI (/health, /v1/documents/ingest, /v1/query) [+ 선택: /stream]
│       └── schemas.py              # 요청/응답 Pydantic 모델
├── notebooks/
│   └── colab_gpu_precompute.ipynb  # Colab GPU 전용: Qwen3-0.6B 임베딩·리랭킹 .parquet 생성
├── eval/
│   ├── prepare_splits.py           # 72문서/776질문 고정 + 문서 단위 dev/eval 분할 + sha256
│   ├── metrics.py                  # Interval-Union Recall/Precision@B, Recovery/Regression, Cluster CI
│   ├── run_track_a.py              # A0~A4b 검색 실패 분해 리포트
│   ├── run_track_b.py              # B0~B3b + B4(Oracle) + 40 Unanswerable 평가
│   ├── bench_backend.py            # Exact vs HNSW + 동시 요청(1/5/10/30) 부하 벤치마크
│   └── unanswerable_40.jsonl       # 직접 작성·원문 검증한 답 없는 질문 40건
├── cache/                          # (.gitignore) Colab .parquet 캐시
├── splits/                         # manifest.json, dev_docs.txt, eval_docs.txt, frozen.sha256
├── results/                        # 최종 평가 JSON/표 + README 시각화 차트
└── tests/
    ├── test_chunker_offsets.py     # 72문서 raw_content[s:e] == raw_text 불변 검증
    ├── test_metrics_union.py       # 공식 코드 중첩 버그 반례(Recall > 1.0) & 구간 병합 검증
    ├── test_no_label_leakage.py    # ObservableState·policy가 정답 정보를 참조 불가함을 검증
    ├── test_db_hybrid_search.py    # pgvector 0.8 iterative_scan & RRF & FilterDoc 통합 테스트
    └── test_api_and_policy.py      # Mock LLM/Embedder 기반 FastAPI·Fail-Closed 인용 검증 테스트
```

---

## 8. 현실적인 3주(21일) 실행 로드맵

| 기간 | 핵심 마일스톤 | 완료 기준 (Definition of Done) |
|---|---|---|
| **1~3일**<br>*(기반 & 기준선)* | Repo 뼈대(`uv`, Docker `pgvector:pg17`, `sql/schema.sql`, CI), 72문서/776질문 고정(`prepare_splits.py`), `chunker.py`, `metrics.py`(공식 중첩 버그 반례 포함), `colab_gpu_precompute.ipynb`, `A0`(Naive 500자) `dev` 기준선 실측 | - `pytest`(오프셋 불변·버그 반례·DB 검색) 통과<br>- `dev` 29문서 질의(72문서 인덱스) `A0` 기준선 확보 |
| **4~7일**<br>*(Track A 검색 분해)* | `dev` 실패 원인 분해(Stage 1/2/원거리 참조 비중 확인), `A1(+Header)` → `A2(+StrucChunk)` → `A3(+Hybrid RRF)` → `A4a/A4b(Reranker)` `dev` 비교 및 **우승 검색기 선정** | - `dev` `A0~A4b` 실패 분해표 & 리랭커 역전 진단 완료<br>- `FOLLOW_REFERENCE` 추가 필요 여부 데이터로 확정 |
| **8~11일**<br>*(Track B 복구 정책)* | `ObservableState` + 누수 차단 테스트, 복구 도구 3종(최종 `4,000`자 재패킹 통일), `B0/B1/B2/B3a/B3b` 정책 및 `B4(Oracle)` 평가기 구현 | - `test_no_label_leakage.py` 통과<br>- `dev`에서 `B0~B4` 엔드투엔드 파이프라인 동작 검증 |
| **12~14일**<br>*(백엔드 & Track C)* | `FastAPI` (`/health`, `/v1/documents/ingest`, `/v1/query`), Fail-Closed 인용 검증, `bench_backend.py`: `Exact vs HNSW` 기본 비교 + 동시 요청(`1/5/10/30`) 병목 계측 및 1번 병목 개선 | - Mock 기반 API·인용 검증 CI 녹색 통과<br>- 동시성 병목 원인(ms 분해) & 개선 전/후 `p95` 확보 |
| **15~17일**<br>*(거절셋 & 동결)* | `unanswerable_40.jsonl` 작성·원문 전수 검증, `dev`에서 `B2` 규칙 임계치 및 `B3` 프롬프트 최종 확정, **검색기·파라미터·프롬프트·코드 해시(`frozen.sha256`) 동결** | - 거절셋 40건 원문 부재 검증 완료<br>- `frozen.sha256` 커밋 태그 고정 |
| **18~19일**<br>*(최종 Eval & 검수)* | **`eval` 43문서 질의 1회 개봉** (`Track A` + `Track B B0~B4`), 샘플 40문항 **Arm 블라인드 `Claim Support` 수동 검수**, 민감도 분석(`τ=50/80/100%`) 및 문서 클러스터 95% CI 산출 | - `Track A/B/C` 최종 결과표·신뢰구간·비용·`p95` 확정<br>- `Recovery/Regression` 임계치 강건성 검증 완료 |
| **20~21일**<br>*(리포트 & 재현성)* | 검색·Agent·백엔드 3대 질문 중심 README, 결과 시각화 그래프, 클린 환경 재현성 검증 | - README·차트·CI·재현 커맨드 완결 |

> [!NOTE]
> **시간 부족 시 축소 우선순위 (위에서부터 제외):** ① Stage-SSE (`/v1/query/stream`) → ② 리랭커 추가 실험(`A4b` 세부 변형) → ③ `HNSW` 세부 파라미터 튜닝.

