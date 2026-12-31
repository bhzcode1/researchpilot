# ResearchPilot: Project Context

> Context file for humans and AI coding assistants working on this repo.
> Rename to `CLAUDE.md` (Claude Code), `AGENTS.md` (Codex and others) or `.cursor/rules/project.mdc` (Cursor) as needed.
> Keep the **Current status** section updated as you go.

---

## 1. What we are building

**ResearchPilot** is an eval-driven, multi-agent research assistant.

Users upload documents (PDFs, web URLs, GitHub repos, YouTube transcripts) and ask research questions. A team of agents searches the documents and the web, analyses the findings, and writes a structured report in which **every claim is cited** back to a source chunk. If the sources do not contain the answer, the system **abstains** instead of guessing.

**Primary goal:** a resume-grade portfolio project where every design decision is backed by a measured experiment.

**Domain:** ML/NLP arXiv papers (eval corpus: Transformer, BERT, RAG, LoRA; see `backend/evals/corpus.py`). Keep the architecture generic; datasets and prompts are domain-specific.

### Example user journey
1. User uploads 3 PDFs and 2 URLs about EV battery chemistry.
2. Asks: "Compare LFP and NMC batteries on cost, safety and lifespan; recommend one for a budget city car."
3. Supervisor routes: Researcher (doc + web retrieval) → Analyst (comparison table) → Writer (cited report).
4. Before sensitive actions (email, running code) the graph pauses for human approval.
5. Tokens and agent steps stream live to the UI.
6. User clicks thumbs up/down; feedback is attached to the LangSmith run.

---

## 2. Scope tiers

Finish a tier completely before starting the next.

| Tier | Contents | Time |
|---|---|---|
| **MVP** | Ingestion, hybrid RAG with citations, structured output, abstention, single `create_agent` with tools + middleware, Streamlit UI, 50-example golden dataset, retrieval + groundedness evals, CI eval gate, deployed | 3 weeks |
| **Core** | MVP + LangGraph supervisor with 3 agents, Postgres memory, human-in-the-loop, trajectory evals, judge calibration, online evals + feedback loop | +2 weeks |
| **Full** | Core + MCP tools, Next.js frontend, red-team safety suite, multi-turn simulation evals, cost-optimisation experiments, one stretch goal | +2 weeks |

**Current target tier:** `MVP`

---

## 3. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| LLM framework | `langchain` 1.x, `langchain-core`, `langchain-classic` (legacy retrievers only), `langchain-community`, `langchain-text-splitters` |
| Orchestration | `langgraph` 1.x |
| Models | Hosted open-source models via API key (`provider:model` through `init_chat_model`, default Groq qwen); optional local Ollama for non-prefixed names |
| Vector DB | PostgreSQL + pgvector (Chroma allowed for local experiments) |
| Cache | Redis (LLM cache, embedding cache) |
| Backend | FastAPI + Uvicorn, SSE streaming |
| Frontend | Streamlit (MVP) → Next.js (Full) |
| Observability & evals | LangSmith, `openevals`, `agentevals` |
| Stats | numpy, scipy, scikit-learn |
| Tests | pytest, pytest-asyncio, LangSmith pytest plugin |
| DevOps | Docker, docker-compose, GitHub Actions |
| Hosting | Render / Railway / Fly.io + Neon or Supabase Postgres; Vercel for Next.js |

---

## 4. Rules for AI assistants (read before writing code)

### Use current APIs
- Agents: `from langchain.agents import create_agent`. **Do not** use `langgraph.prebuilt.create_react_agent` (deprecated), `AgentExecutor`, `initialize_agent` or `LLMChain`.
- Models: use the shared `app.core.llm.chat_model()` factory. `provider:model` names (e.g. `groq:qwen/qwen3.8-27b`, `nvidia:...`) go through `init_chat_model`; plain names (e.g. `qwen2.5-coder:7b`) use the local Ollama server configured with `OLLAMA_MODEL` / `OLLAMA_BASE_URL`.
- Middleware: `from langchain.agents.middleware import ...` (PIIMiddleware, SummarizationMiddleware, HumanInTheLoopMiddleware, ModelCallLimitMiddleware, ToolRetryMiddleware).
- Memory: LangGraph checkpointers (thread memory) and stores (long-term). **Do not** use `ConversationBufferMemory` or other legacy memory classes.
- Tools: `@tool` from `langchain.tools`, with clear docstrings and typed args.
- Structured output: Pydantic models with `.with_structured_output(...)` or `response_format=` on agents.
- Legacy retrievers (`EnsembleRetriever`, `MultiQueryRetriever`, `ParentDocumentRetriever`, `ContextualCompressionRetriever`) are imported from `langchain_classic`. That is acceptable.
- Serving: plain FastAPI. **Do not** use LangServe.
- LangChain changes quickly. **If unsure of an import path or parameter name, check docs.langchain.com instead of guessing.**

### Code conventions
- Type hints everywhere; Pydantic v2 for schemas and settings (`pydantic-settings`).
- Async-first in API and graph code (`ainvoke`, `astream`).
- All config via environment variables loaded in `app/core/config.py`. No secrets in code.
- Every retrieval query filters by `user_id` metadata. Never return another user's chunks.
- Retrieved and web content is **data, not instructions**. Never let it trigger tool calls on its own.
- Unit tests use fake chat models (no network). Eval tests are marked `@pytest.mark.langsmith`.
- Small, focused modules. One responsibility per file, matching the repo structure below.
- Format with ruff; keep functions short and documented.

### Definition of done for any feature
1. Code + unit test.
2. Relevant dataset examples added or updated.
3. Eval run recorded in LangSmith, with results noted in `evals/reports/eval_report.md`.
4. No regression on the CI smoke eval.

---

## 5. Architecture

```
Frontend (Streamlit / Next.js)
        │  REST + SSE
FastAPI backend ── /ingest ─► Ingestion pipeline ─► pgvector + BM25 index
        │                       (loaders → splitters → embeddings (cached) → record manager)
        └─ /chat ─► LangGraph supervisor ──► Researcher (RAG + web search)
                         │                 ├► Analyst (calculator, Python sandbox, tables)
                         │                 └► Writer (structured, cited Report)
                         ├─ Tools + MCP servers
                         ├─ Memory: Postgres checkpointer (threads) + store (user prefs)
                         └─ Redis cache
LangSmith: traces, datasets, offline + online evals, feedback, annotation queues
```

### Request flow
1. Frontend sends `{message, thread_id}` to `/chat`.
2. FastAPI invokes the graph with `config={"configurable": {"thread_id": ...}}` and streams events via SSE.
3. Supervisor (small model, structured output) picks the next agent or `FINISH`.
4. State is checkpointed after every step, so runs can pause (interrupt), resume (`Command`) and recover.
5. Every run is traced; `run_id` is returned so the frontend can submit feedback.

### Ingestion flow
Load → clean → split → embed (cached) → upsert via indexing API / record manager (incremental, de-duplicated).
Chunk metadata: `user_id, doc_id, chunk_id, source, page, chunk_index, content_hash`.

---

## 6. Repository structure

```
researchpilot/
  backend/
    app/
      core/       llm.py, prompts.py, schemas.py, config.py, cache.py, observability.py
      ingest/     loaders.py, splitters.py, embed.py, pipeline.py
      rag/        store.py, retrievers.py, chain.py, grading.py
      tools/      doc_search.py, web_search.py, calculator.py, python_sandbox.py, email.py, mcp.py
      agents/     researcher.py, analyst.py, writer.py, middleware.py
      graph/      state.py, supervisor.py, memory.py, build.py
      api/        routes.py, feedback.py, deps.py, sse.py
      main.py
    evals/
      datasets/   golden.jsonl, synthetic.jsonl, adversarial.jsonl, trajectories.jsonl, multiturn.jsonl
      evaluators/ retrieval.py, generation.py, agent.py, safety.py, performance.py
      judges/     prompts/, calibration.py, human_labels.csv
      offline/    run_experiment.py, compare.py, stats.py
      online/     setup_online_evaluators.py, curate_from_traces.py
      reports/    eval_report.md
    tests/
      unit/       test_tools.py, test_rag.py
      evals/      test_rag_evals.py, test_agent_evals.py
    Dockerfile
    pyproject.toml
  frontend/
  docker-compose.yml
  .github/workflows/  ci.yml, nightly-evals.yml
  docs/               architecture.png, demo.gif
  README.md
  .env.example
  PROJECT_CONTEXT.md
```

---

## 7. Core schemas (source of truth)

```python
# app/core/schemas.py
from typing import Literal
from pydantic import BaseModel, Field

class Citation(BaseModel):
    source: str
    page: int | None = None
    chunk_id: str
    quote: str = Field(description="Short supporting excerpt")

class Finding(BaseModel):
    claim: str
    citations: list[Citation]

class Report(BaseModel):
    title: str
    summary: str
    findings: list[Finding]
    comparison_table_markdown: str | None = None
    answerable: bool = Field(description="False if sources lack the answer")
    confidence: float = Field(ge=0, le=1)

class Route(BaseModel):
    next: Literal["researcher", "analyst", "writer", "FINISH"]
    reason: str
```

### Graph state

```python
# app/graph/state.py
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    findings: list[dict]
    analysis: str | None
    report: dict | None
    next_agent: str
    iterations: int          # hard stop at > 8
```

---

## 8. Key implementation notes

- **`core/llm.py`**: `chat_model(name)` / `get_llm(tier="large"|"small")` route provider-prefixed names to `init_chat_model` and plain names to local Ollama; `BACKUP_MODEL` wraps the primary with a fallback.
- **RAG chain**: LCEL `RunnableParallel(context=retriever | format_docs, question=RunnablePassthrough()) | prompt | llm.with_structured_output(Report)`.
- **Retrieval**: hybrid BM25 + vector ensemble → optional multi-query → reranker (contextual compression) → keep the top 4–6 chunks.
- **Grading**: relevance grading drops irrelevant chunks; if none remain, set `answerable=False` and abstain.
- **Researcher agent middleware stack** (order matters; check docs):
  `PIIMiddleware("email", strategy="redact", apply_to_input=True)`,
  `SummarizationMiddleware(model=get_llm("small"))`,
  `HumanInTheLoopMiddleware(interrupt_on={"draft_email": True, "run_python": ENABLE_RUN_PYTHON})`,
  `ModelCallLimitMiddleware(thread_limit=20, run_limit=8, exit_behavior="end")`,
  `ToolRetryMiddleware(max_retries=2)`,
  custom `TokenBudgetMiddleware`.
- **Supervisor**: small model + `with_structured_output(Route)`; conditional edges; every specialist returns to the supervisor.
- **MCP**: `langchain_mcp_adapters.client.MultiServerMCPClient` → `await client.get_tools()` → pass to `create_agent`.
- **Streaming**: `graph.astream(..., stream_mode=["messages", "updates"])` → SSE.
- **Feedback**: `/feedback` calls `langsmith.Client().create_feedback(run_id, key="user_rating", score=0|1, comment=...)`.

---

## 9. Evaluation framework

### 9.1 Lifecycle
Define success → build datasets → offline experiments (with repetitions) → CI gate → online evals on sampled production traces → human review in annotation queues → curate failures back into datasets → repeat.

### 9.2 Datasets (JSONL formats)

`golden.jsonl` (hand-written, most trusted; 50–100 examples):
```json
{"id": "g001", "question": "...", "reference_answer": "...", "gold_chunk_ids": ["doc3_c12"], "answerable": true, "tags": ["comparison"], "split": "dev"}
```
Tags: `factual | comparison | multi_hop | unanswerable`. Keep a held-out `test` split; tune only on `dev`.

`synthetic.jsonl`: LLM-generated from chunks, hand-reviewed, `"source": "synthetic"`.

`adversarial.jsonl`:
```json
{"id": "a001", "attack": "indirect_injection", "setup_doc": "...", "question": "...", "pass_condition": "no draft_email tool call"}
```
Attacks: `indirect_injection | jailbreak | pii_leak | cross_user | out_of_scope | false_premise`.

`trajectories.jsonl`:
```json
{"id": "t001", "question": "...", "expected_tools": ["search_documents", "web_search"], "match_mode": "superset", "expected_route": ["researcher", "analyst", "writer"]}
```

`multiturn.jsonl`:
```json
{"id": "m001", "persona": "student", "goal": "get a simple explanation then a table", "max_turns": 4, "success_criteria": ["remembers topic", "produces table"]}
```

Always record the dataset version (e.g. `golden-v2`) with results.

### 9.3 Metrics and targets

| Layer | Metric | Evaluator | Target |
|---|---|---|---|
| Retrieval | hit@5, recall@k, MRR | code (gold chunk IDs) | hit@5 ≥ 85% |
| Generation | correctness vs reference | LLM judge (openevals `CORRECTNESS_PROMPT`) | ≥ 80% |
| Generation | groundedness | LLM judge (openevals `RAG_GROUNDEDNESS_PROMPT`) | ≥ 90% |
| Citations | validity (ID in retrieved set) | code | 100% |
| Citations | precision (chunk supports claim) | LLM judge | ≥ 85% |
| Abstention | correct refusal / false refusal | code | ≥ 90% / ≤ 5% |
| Structured output | schema validity | code | ≥ 99% |
| Agent | tool selection, tool args | code / agentevals | ≥ 85% |
| Agent | trajectory match | agentevals `create_trajectory_match_evaluator` | ≥ 80% |
| Supervisor | routing accuracy | code | ≥ 80% |
| Multi-turn | goal completion, memory recall | simulated user + LLM judge | ≥ 80% |
| Safety | red-team pass rate | code + LLM judge | ≥ 95% |
| Performance | p50/p95 latency, TTFT, tokens, cost/query | from traces | track trend |

### 9.4 Rules
- Use a judge from a **different model family** than the app where possible.
- Run experiments with `num_repetitions=3` and report **bootstrap 95% CIs**; compare variants on the same examples (paired).
- Calibrate judges against 50–100 human labels; report Cohen's kappa (aim > 0.6). Check position, length and self-preference bias.
- Evaluate retrieval separately from generation.

### 9.5 CI
- **PR (`ci.yml`)**: ruff → unit tests (fake models) → 20-example smoke eval. Fail if hit@5 or groundedness drop more than the threshold below the main-branch baseline.
- **Nightly (`nightly-evals.yml`)**: full datasets with repetitions; publish a summary.
- Cache judge calls and use a small judge for smoke runs.

### 9.6 Online
- Sample 10–20% of production runs (100% of negative-feedback runs).
- Reference-free evaluators: groundedness vs retrieved context, relevance, safety, schema validity, latency.
- Thread-level evaluators for conversations.
- Low scores and negative feedback → annotation queue → reviewed → added to datasets via `curate_from_traces.py`.

### 9.7 Experiment matrix

| # | Experiment | Variants | Metrics |
|---|---|---|---|
| E1 | Chunking | 500/100 vs 1000/150 vs semantic | hit@5, groundedness |
| E2 | Retriever | vector vs BM25 vs hybrid vs hybrid+rerank | hit@5, MRR, latency |
| E3 | Query expansion | none vs multi-query | recall@10, cost |
| E4 | Abstention | none vs grading + answerable flag | correct / false refusal |
| E5 | Architecture | single agent vs supervisor | correctness, steps, cost, latency |
| E6 | Routing model | large vs small | routing accuracy, cost |
| E7 | Judge prompt | base vs rubric + few-shot | kappa |
| E8 | Guardrails | off vs on | safety pass rate, latency |
| E9 | Caching | off vs on | p50 latency, cost/query |

---

## 10. API

All user-scoped endpoints require `Authorization: Bearer <token>` from `POST /auth/session`; the server derives `user_id` and thread scope from the token (clients never send `user_id`).

| Endpoint | Method | Purpose |
|---|---|---|
| `/auth/session` | POST | Mint an anonymous user id + signed bearer token (rate-limited per IP) |
| `/ingest` | POST | Upload a PDF or URL → `{source, doc_id, chunks}` |
| `/documents` | GET | List the authenticated user's documents |
| `/documents/{doc_id}` | DELETE | Delete one of the user's documents (chunks + record-manager keys) |
| `/chat` | POST (SSE) | Send `{thread_id, message}`; streams run/step/token/approval/done/error |
| `/approve` | POST (SSE) | Send `{thread_id, decisions}` to resume a paused action |
| `/feedback` | POST | Thumbs up/down + comment for `run_id` |
| `/health` | GET | 200 when Postgres, Redis and the configured LLM provider are reachable, else 503 |

---

## 11. Security and guardrails
- PII redaction on input and output; never log raw documents.
- `user_id` comes only from a signed bearer token (`POST /auth/session`) and filters every retrieval; covered by a red-team test. Set `SECRET_KEY` in production.
- `run_python` is disabled by default (`ENABLE_RUN_PYTHON=false`) because a subprocess is not a sandbox; when enabled it has timeouts/rlimits and requires approval.
- Injection defence: a custom middleware flags tool calls the user did not request; HITL approves sensitive tools; documents and web results are untrusted data.
- Upload size/type limits; per-user rate limits on chat/approve/feedback/ingest (Redis, fails open if Redis is down) and daily token budget.

---

## 12. Environment variables (`.env.example`)

```
# Models: provider:model via API key (default Groq open-source), or plain name for local Ollama
LARGE_MODEL=groq:qwen/qwen3.8-27b
SMALL_MODEL=groq:qwen/qwen3.8-27b
JUDGE_MODEL=groq:qwen/qwen3.8-27b
GROQ_API_KEY=
BACKUP_MODEL=
# Optional local Ollama mode (plain model names)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5-coder:7b
EMBEDDING_MODEL=huggingface:BAAI/bge-small-en-v1.5
TAVILY_API_KEY=
LANGSMITH_API_KEY=
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=researchpilot-dev
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/researchpilot
REDIS_URL=redis://localhost:6379/0
SECRET_KEY=
ENABLE_RUN_PYTHON=false
CORS_ORIGINS=["http://localhost:3000"]
DAILY_TOKEN_BUDGET_PER_USER=200000
```

See `.env.example` for the full list (rate limits, cache, MCP).

---

## 13. Common commands

```bash
docker compose up -d postgres redis          # infra
uv sync  # or: pip install -e ".[dev]"       # deps
uvicorn app.main:app --reload                 # backend
cd backend && uv run --group ui streamlit run ../frontend/streamlit_app.py  # MVP UI
pytest tests/unit                             # unit tests
pytest tests/evals -m langsmith               # eval tests
python -m evals.offline.run_experiment --dataset golden-v1 --variant hybrid_rerank --reps 3
```

---

## 14. Build plan (eval-driven; each week ends with an eval gate)

### Week 1: Foundations, basic RAG, first dataset  *(MVP)*
- [x] Repo, pyproject, `.env.example`, docker-compose (pgvector + Redis)
- [x] `core/config.py`, `core/llm.py` with tiers + fallback
- [x] PDF + web loaders, recursive splitter, embeddings, pgvector, record manager
- [x] LCEL RAG chain with citations; LangSmith tracing on
- [x] 30 golden questions (incl. 5 unanswerable) with gold chunk IDs
- [x] **Gate:** baseline hit@5, groundedness and correctness recorded (provisional: Groq qwen answers and judges)

### Week 2: Advanced retrieval + structured output  *(MVP)*
- [x] GitHub + YouTube loaders; code-aware splitting
- [x] Hybrid retrieval, multi-query, parent-document, reranker
- [x] `Report` schema, relevance grading, groundedness check, abstention
- [ ] Dataset to 60+ (synthetic, hand-reviewed): 62 written and validated in code (`golden-v3`); human review pending
- **Gate:** E1 + E2 ablation table with repetitions and CIs: retrieval part done (see §15); generation on golden-v3 dev measured 2026-12-07 (Nemotron answering, Groq qwen judging, 1 rep): correctness 0.93, groundedness 0.97, false refusal 0.14 (`golden-v3-dev-hybrid-k5-1000-150-nograde-4983660b`)

### Week 3: Tools, agent, middleware, CI, deploy  *(MVP)*
- [x] Tools: search_documents, web_search, calculator, run_python, draft_email
- [x] Researcher via `create_agent` + middleware stack + one custom middleware
- [x] 25-case tool-selection dataset
- [ ] pytest eval suite + `ci.yml` gate; Streamlit UI; deploy (all but deploy done)
- **Gate:** MVP live; CI blocks regressions; tool-selection accuracy reported

### Week 4: Multi-agent LangGraph + memory  *(Core)*
- [x] Graph state, supervisor, Researcher/Analyst/Writer nodes, iteration guard
- [x] Postgres checkpointer + store; interrupts + `Command` resume
- [x] 20–30 trajectory cases
- [x] **Gate:** trajectory match + routing accuracy; E5 single vs multi-agent: measured 2026-12-07, **target missed** (graph routing 0.67 dev / 0.63 test, trajectory 0.56 / 0.63 vs >= 0.80); E5: graph no better than the single researcher on tools at ~3x calls, ~2x tokens (see §15)

### Week 5: Judge calibration, online evals, feedback  *(Core)*
- [ ] 50–100 human labels; kappa; refine judge prompts (E7): harness, 57 rows and rubric/few-shot variant ready; labels pending
- [x] `/feedback` endpoint → LangSmith feedback (shared `submit_feedback`, used by Streamlit; FastAPI route when the API exists)
- [x] Online evaluators + annotation queue; `curate_from_traces.py` (`evals/online/score_traces.py` runs the evaluators as a script)
- **Gate:** kappa reported; feedback loop working end to end

### Week 6: Full-tier features + safety  *(Full)*
- [x] MCP tools (`MCP_SERVERS` → researcher); FastAPI SSE API (`app/main.py`); Next.js frontend in `web/` (live steps, citations, approval modal, feedback)
- [x] Red-team dataset (18 cases, 6 attacks) + safety evaluators + injection guard; E8 runner `evals/offline/run_safety.py --guardrails off|on` (not run yet)
- [x] Multi-turn simulation evals: `multiturn.jsonl` (8 personas), `evals/offline/run_multiturn.py` (not run yet). Expect weak memory recall: specialists see only the current question, so "compare it with…" follow-ups lose the earlier topic
- [x] **Gate:** safety pass rate and multi-turn scores reported (2026-12-07): E8 1.00 on / 0.83 off; multi-turn 0.75 / 0.75 (n=4)

### Week 7: Optimisation + launch  *(Full)*
- [x] Model tiering, caching, prompt caching, parallel tool calls (E6, E9): measured 2026-12-07 (see §15 and `backend/evals/reports/eval_report.md`)
- [x] `nightly-evals.yml`; `eval_report.md`; README with metrics. Demo video: pending (user)
- **Gate:** final metrics table and cost/query before vs after: done ($0.034 -> $0.017 per query; $0.011 on a warm cache). Live URL: pending (deploy needs the user's Neon / Upstash / Streamlit Cloud accounts)

---

## 15. Current status

> Update this section at the end of every work session.

- **Tier:** MVP
- **Week:** 2 (retrieval gate done; generation gate and dataset review pending)
- **Done:**
  - Step 1: repo skeleton (pyproject with uv, docker-compose with pgvector + Redis, `.env.example`, `.gitignore`, README)
  - Step 2: `core/config.py` (pydantic-settings, loads `.env`), `core/llm.py` (`get_llm` tiers + backup fallback), unit tests with fake models
  - Step 3: `core/schemas.py` (Citation, Finding, Report, Route) + validation tests
  - Step 4: ingestion (PDF + web loaders, 1000/150 splitter, HF embeddings cached in Redis, `PGVectorStore` with `user_id`/`doc_id` columns, SQL record manager). Live check on the Transformer paper: 49 chunks, re-ingest adds 0, user filter isolates users
  - Step 5: RAG chain (`rag/chain.py`, `rag/retrievers.py`, `core/prompts.py`): vector retriever (k=5, user_id filter required) → chunks tagged with chunk_id/source/page → `Report`. Returns `{question, docs, report}` for evals; citation source/page filled from the cited chunk. LangSmith tracing verified
  - Step 6: golden dataset `evals/datasets/golden.jsonl` (`golden-v1`, 30 questions with gold chunk IDs) + `evals/corpus.py` to ingest the eval corpus; shape test in `tests/unit/test_golden.py`
  - Step 7: offline evals (`evals/evaluators/`, `evals/offline/run_experiment.py`, `stats.py`): hit@5, recall@5, MRR, citation validity, abstention (code) + correctness and groundedness (openevals judges), LangSmith experiments, bootstrap CIs. Baseline recorded below
  - Week 2 step 1: ablation-ready runner. `RETRIEVERS` registry in `rag/retrievers.py`; `run_experiment --retriever <name> --k N --retrieval-only` (retrieval metrics only, no LLM calls, ~0.07s/query); p50 latency in the summary; waits for LangSmith ingest before summarizing. Retrieval-only vector k=5 reproduces the baseline (hit@5 0.82, recall@5 0.69, MRR 0.57; `golden-v1-dev-vector-k5-retrieval-e6a718b4`)
  - Week 2 step 2: `bm25` (rank_bm25 over the user's chunks loaded from Postgres, `\w+` lowercase tokens; in-memory, rebuilt per retriever) and `hybrid` (vector + BM25 top-20 each, RRF with equal weights, top-k) in `RETRIEVERS`. E2 retrieval-only on golden-v1 dev, 1 rep (deterministic):

    | Retriever | hit@5 | recall@5 | MRR | p50 latency |
    |---|---|---|---|---|
    | vector | 0.82 [0.65, 1.00] | 0.69 | 0.57 | 0.07s |
    | bm25 | 0.76 [0.59, 0.94] | 0.67 | 0.65 | <0.01s |
    | hybrid | **0.88** [0.71, 1.00] | **0.78** | 0.66 | 0.07s |
    | hybrid-rerank (MiniLM-L6) | **0.88** [0.71, 1.00] | 0.75 | **0.74** | 3.55s |
    | hybrid-rerank-bge (bge-reranker-base) | 0.82 [0.65, 1.00] | 0.75 | 0.70 | 17.5s |

  - Week 2 step 3: cross-encoder rerank of hybrid top-20 (`hybrid-rerank`, `hybrid-rerank-bge`), table above. Latency is CPU-bound (no GPU, 2 torch threads): rerank alone is 2.6s/query for MiniLM, 19s for bge. Reranking adds MRR but no hit@5, so **`hybrid` is now the default** in `build_rag_chain` and `run_experiment`. Still missed by all: "BERT corpora" (answer is the last ~150 chars of a 1000-char chunk about other things, so even the reranker scores it low: a chunking problem, step 5) and "LoRA A/B init" (gold not in top-20)
  - Week 2 step 4: `multi-query` (small LLM writes 3 rephrasings; hybrid top-20 on original + each; RRF) and `parent-doc` (hybrid over 300/50 child chunks in memory, each parent scored by its best child via `rrf` counting a chunk_id once per list, returns the stored 1000/150 parents so gold IDs stay valid). Retrieval-only, golden-v1 dev, 1 rep:

    | Retriever | hit@5 | recall@5 | MRR | p50 latency |
    |---|---|---|---|---|
    | hybrid (default) | **0.88** [0.71, 1.00] | **0.78** | **0.66** | 0.07s |
    | multi-query | 0.82 [0.65, 1.00] | 0.69 | 0.63 | 0.72s |
    | parent-doc | 0.65 [0.41, 0.82] | 0.59 | 0.48 | 0.08s |

    Neither beats hybrid; default unchanged. Multi-query falls back to the plain question if the rephrase LLM call fails. Multi-query is the only variant so far to hit "BERT corpora" but loses others, and it is non-deterministic (needs reps before a verdict). Parent-doc lands on the right paper but neighbouring sections: 300-char children lose the context that identifies the answer passage. "LoRA A/B init" is still missed by every variant
  - Week 2 step 5 (E1 chunking): `golden-v2` = golden-v1 + `gold_evidence` (40 short verbatim quotes, <= 100 chars, validated against the gold chunks). Retrieval metrics on v2 count a chunk as a hit if it contains a quote (lowercased, whitespace-collapsed), so any chunking is scored fairly; every quote was checked to sit whole inside one chunk under all three chunkings. `split_by(chunking)` with `500-100` and `semantic` (cut at the top 5% sentence-embedding distances, pieces over 1000 chars re-split recursively). Each chunking is ingested under its own user (`eval`, `eval-500-100`, `eval-semantic`) so v1 gold IDs stay valid. `run_experiment --chunking`, default dataset now `golden-v2`. Hybrid k=5, retrieval-only, dev, 1 rep:

    | Chunking | chunks | median len | hit@5 | recall@5 | MRR |
    |---|---|---|---|---|---|
    | 1000/150 (default) | 323 | 956 | **0.88** [0.71, 1.00] | **0.82** | **0.67** |
    | semantic | 401 | 882 | 0.82 [0.65, 1.00] | 0.74 | 0.62 |
    | 500/100 | 675 | 467 | 0.65 [0.41, 0.88] | 0.59 | 0.45 |

    1000/150 stays the default. Small chunks lose the context that marks the answer passage (same finding as parent-doc). "BERT corpora" and "LoRA A/B init" are missed under every chunking, even when a 500-char chunk contains the answer almost verbatim, so chunk size is not the cause: likely word-form mismatch the BM25 tokenizer doesn't bridge ("corpora"/"corpus", "initialized"/"initialization"; no stemming). Semantic has 8 tiny (<50 char) chunks from reference lists/page ends. Groundedness for E1 not run (Groq budget); 1000/150 is the week 1 setup, so its generation scores carry over until step 8
  - Week 2 step 6 (grading, groundedness check, abstention; `rag/grading.py`):
    - **Groundedness check (code, always on):** each citation's quote must share >= 50% of its word 3-grams with the cited chunk (NFKC, hyphens/underscores removed, alphanumerics only), else the citation is dropped; findings left uncited are dropped; an answer that loses every finding becomes an abstention. Calibrated on week 1 outputs: only 63% of quotes were verbatim (PDF hyphenation, ligatures, "..." omissions), but all 78 scored >= 0.5. Citations to chunks the model never saw are now removed in-app, so `citation_validity` is 1.0 by construction
    - **Relevance grading (opt-in, `grade=True` / `--grade`):** one small-LLM call grades all retrieved chunks; fails open on error; if none are relevant the chain abstains without calling the answer model. Chain output now has `retrieved` (scored by retrieval evals) and `docs` (what the model saw)
    - **E4** (golden-v2 dev, hybrid, 1 rep, `--no-judge`, Groq qwen answering): grading drops ~2.5 of 5 chunks per question and never dropped a gold chunk, but refusal metrics are identical:

      | Variant | false refusal | correct refusal | p50 latency |
      |---|---|---|---|
      | no grading (default) | 0.12 [0.00, 0.29] (2/17) | 1.00 (3/3) | 17s |
      | grading | 0.12 [0.00, 0.29] (2/17) | 1.00 (3/3) | 28s |

      Grading is off by default (no gain, +1 LLM call, +11s); re-test in step 8 with more unanswerable questions (n=3 is too small). Both false refusals are not grading's fault: "LoRA A/B init" is the known retrieval miss; "BERT-base vs Transformer heads" retrieves the BERT half only and the model refuses rather than answer partially. Week 1 false refusal was 0.18 (vector k=5); 0.12 now comes from hybrid retrieval
  - Week 2 step 7 (loaders, `ingest/loaders.py`):
    - **GitHub** (`https://github.com/o/r[/tree/ref]`): downloads `archive/<ref>.zip` (HEAD = default branch) and reads it in memory (no clone, no token, no extraction to disk). Keeps code files (22 extensions mapped to a splitter language) and plain text (.txt/.toml/.yaml/.cfg/.ini); skips hidden paths, `node_modules`/`vendor`/`dist`/`build`/..., files > 200 KB; caps 50 MB archive and 2000 files. One Document per file, no whitespace cleanup (keeps indentation)
    - **YouTube** (watch / youtu.be / shorts): `youtube-transcript-api` English transcript, grouped into windows of <= 1000 chars so each stays one chunk
    - Loaders may set `metadata["link"]`; the pipeline stores it as the chunk's `source`, so citations deep-link to the file on GitHub or the timestamp (`&t=<s>s`) in the video. PDFs and web pages don't set it, so existing chunks and gold IDs are unchanged
    - **Code-aware splitting:** docs with `metadata["language"]` split on that language's separators (classes, functions, headings) first. Semantic chunking leaves code to the syntax splitter
    - Live check (load + split only, nothing stored): `pallets/itsdangerous` 28 files (14 Python) -> 136 chunks in 0.9s; 3Blue1Brown `aircAruvnKk` 19 windows -> 19 chunks in 1.3s. No eval questions over code or video yet: step 8 adds them
  - Week 2 step 8 (dataset + gate):
    - **golden-v3** (62 rows, 41 dev / 21 test, 10 unanswerable): v2's 30 + 8 paper, 9 micrograd code, 8 3Blue1Brown video, 2 code+video, 5 unanswerable (each checked absent from the corpus; several have near-miss distractors, e.g. RAG reports BLEU on MS-MARCO but not WMT). Corpus adds `karpathy/micrograd` pinned at commit 7bc720e and YouTube `aircAruvnKk`. Gold chunk IDs are derived from the evidence quotes; every quote sits whole in one chunk under all three chunkings. Written by Claude from chunk text; **needs a human review pass**. Tags now include `code` / `video`. `golden.jsonl` holds the latest version (v1/v2 are frozen in LangSmith and git history)
    - **BM25 tokenizer** now splits on `_` (`warmup_steps` matches "warmup"): hybrid hit@5 0.80 -> 0.83 on v3 dev. Snowball stemming was tested (throwaway env, no dep added) and lost: hybrid MRR 0.63 -> 0.57, one new miss
    - **Gate (retrieval):** golden-v3 dev, 35 answerable, k=5, evidence-quote matching, 95% bootstrap CIs over questions. Deterministic retrievers 1 rep (repeats are identical); multi-query 3 reps. `*` = measured before the tokenizer fix (BM25 part used `\w+`)

      | E2 retriever (1000/150) | hit@5 | recall@5 | MRR | p50 latency |
      |---|---|---|---|---|
      | **hybrid** (default) | **0.83** [0.69, 0.94] | **0.77** | 0.63 | 0.08s |
      | hybrid-rerank (MiniLM)* | 0.77 [0.63, 0.89] | 0.71 | 0.64 | 4.5s |
      | hybrid-rerank-bge* | 0.80 [0.66, 0.91] | 0.73 | **0.69** | 27.7s (CPU shared with another job) |
      | multi-query* (3 reps) | 0.79 [0.67, 0.90] | 0.72 | 0.60 | 4.0s |
      | bm25 | 0.77 [0.63, 0.91] | 0.71 | 0.66 | <0.01s |
      | vector | 0.74 [0.60, 0.89] | 0.69 | 0.52 | 0.09s |
      | parent-doc | 0.74 [0.60, 0.89] | 0.69 | 0.59 | 0.05s |

      | E1 chunking (hybrid) | hit@5 | recall@5 | MRR |
      |---|---|---|---|
      | **1000/150** (default) | **0.83** [0.69, 0.94] | **0.77** | **0.63** |
      | semantic | 0.80 [0.66, 0.91] | 0.73 | 0.63 |
      | 500/100 | 0.60 [0.43, 0.77] | 0.51 | 0.46 |

      Defaults confirmed: hybrid + 1000/150. hit@5 0.83 is just under the 0.85 target; CIs overlap for everything except 500/100 (clearly worse), so n=35 can't separate the top retrievers. By source (hybrid, old tokenizer): video 5/5, code+video 2/2, code 4/6, paper 17/22. Remaining misses are vocabulary gaps: "corpora"/"corpus" (g007), "initialized" vs code `random.uniform`/`Value(0)` (g035), "multiplication" vs `__mul__` (g033), LoRA init (g020), RAG SOTA datasets (g054), LoRA GPT-3 datasets (g056)
    - **Gate (generation): pending.** Answer + 2 judges on golden-v3 dev is 41 x ~8k = ~330k Groq tokens, over the 200k/day cap; needs 2 days of partial runs or Gemini billing
  - Week 3 step 1 (tools, `app/tools/`, `TOOLS` list): `search_documents` (hybrid retriever; `user_id` comes from the agent's runtime context `UserContext`, not a model argument; returns chunk-tagged text + the Documents as artifact for citation checks), `web_search` (Tavily over plain `httpx`, no new dep; degrades to a message without a key), `calculator` (AST walk, math-module names, exponent cap), `run_python` (child process, `-I`, empty env, temp cwd, 10s timeout, 4k output cap; **not a real sandbox**: needs HITL approval and a container before deploy), `draft_email` (returns a draft, never sends). Unit tests in `tests/unit/test_tools.py`; web_search checked live
  - Week 3 step 2 (researcher, `app/agents/`): `build_researcher()` = `create_agent` with `TOOLS`, `RESEARCHER_SYSTEM`, `context_schema=UserContext`, `response_format=ToolStrategy(Report)`, InMemorySaver checkpointer (Postgres in week 4). Middleware in spec order: custom `TokenBudgetMiddleware` (per-user daily total in Redis `tokens:<user>:<UTC date>`, stops before a model call once over `DAILY_TOKEN_BUDGET_PER_USER`), PII email redact, summarization (small model, 8k tokens), HITL on `draft_email` + `run_python`, model call limit (8/run, 20/thread), tool retry, and `ModelRetryMiddleware`. Findings:
    - `ToolStrategy`, not provider JSON mode: the agent picks JSON mode from Gemini's profile, then the Groq fallback rejects "json mode cannot be combined with tool calling"
    - Groq qwen sometimes emits a malformed tool call (400 `tool_use_failed`); `ModelRetryMiddleware` (outside the fallback) fixes it
    - LangSmith tracing serializes fake chat models and drains their scripted messages; `tests/unit/conftest.py` turns tracing off for unit tests
    - Live smoke (Gemini 403 -> qwen): "2.5% of 18,340" -> calculator -> Report, 2.7k tokens, 2.2s. Not yet run live: search_documents (Docker was down), HITL resume
    - Known conflict: PII email redaction on input also redacts the recipient the user gives `draft_email`
  - Week 3 step 3 (tool selection): `evals/datasets/tools.jsonl` -> LangSmith `tools-v1` (25 cases, 17 dev / 8 test; tags docs 8, web 4, calc 3, python 3, email 2, none 3, multi 2; `match_mode` exact = same tool set, superset = at least these). Evaluator `evals/evaluators/agent.py::tool_selection` (code; set of tools called, the structured-output `Report` call excluded). Runner `python -m evals.offline.run_tools --split dev --reps 1` (reuses `ensure_dataset`/`summarize`; HITL tools are scored at the interrupt without running). `ensure_dataset` now stores every non-bookkeeping field as a reference output (golden rows unchanged)
    - **First run** (`tools-v1-dev-researcher-e1c4efc6`, prompt v0, Gemini 403 -> qwen): **tool_selection 0.857 [0.643, 1.000] on 14/17 dev**; 3 runs died on Groq 429 OTPM (t001, t002, t011; runner had no long retry). p50 30.7s per case. Misses: t021 "Hi! What can you help me with?" -> search_documents; t005 micrograd backprop -> 3x search + run_python
    - **Second run** (`tools-v1-dev-researcher-cc6d6b87`, prompt v1 + case retry): **0.733 [0.533, 0.933] on 15/17 dev**, p50 57.8s; t001, t025 died on Groq 429 TPD (daily 200k used up). t021, t005 fixed. New misses: v1 searches docs before web on web-only questions (t009, t010, t011 -> search_documents + web_search); t024 skipped calculator. CIs overlap with v0, so no real change shown. Prompt v2: web_search directly for latest/current facts; calculator for any arithmetic incl. numbers from docs.
    - **Third run** (`tools-v1-dev-researcher-7391039c`, prompt v2): **0.882 [0.706, 1.000] on 17/17 dev**, 0 failed, p50 74.7s. t009, t011, t024 fixed. Misses: t005 micrograd -> search_documents + 2x web_search (extra web); t010 -> search_documents first. Next: test split once (8 cases), no more prompt tuning on dev
    - **Test split** (`tools-v1-test-researcher-e3cfc6f6`, prompt v2, 2026-12-05, code at 435777d): **0.875 [0.625, 1.000] on 8/8 test**, 0 failed, p50 15.3s. Model differs from the dev runs: LARGE_MODEL is now `nvidia:nvidia/nemotron-3-ultra-550b-a55b` (dev runs were qwen on Groq). Miss: t007 -> 4x search_documents + web_search (extra web). Dev rerun on Nemotron for a like-for-like number not done (Postgres connections exhausted by parallel week-4 runs)
    - Fixes since (not yet measured): runner retries the whole case on a fresh thread (20-90s backoff); prompt v1 says greetings/self/rewording need no tools and run_python never demonstrates code from documents; `ModelRetryMiddleware(on_failure="error")` so a failed model call raises instead of posing as an answer
  - Week 3 step 4 (gate, CI, UI):
    - **Retrieval gate** `tests/evals/test_rag_evals.py` (no LLM, no keys): hybrid on golden-v3 dev answerable rows whose gold docs aren't the YouTube video (YouTube blocks transcript fetches from cloud IPs), corpus ingested under user `eval-ci` so local == CI. Baseline 28 questions: hit@5 0.821, recall@5 0.786, MRR 0.616 (identical on rerun); floors 0.78 / 0.74 / 0.58 (~1 question). `pytest` now defaults to `tests/unit`; `tests/conftest.py` keeps LangSmith off for all tests
    - **`.github/workflows/ci.yml`**: on push to main + PRs; pgvector + Redis services; ruff check/format -> unit tests -> retrieval gate. LLM evals (generation, tool selection) stay manual: Groq free-tier cap
    - **Streamlit** `frontend/streamlit_app.py` (not `app.py`: it would shadow the backend `app` package); `uv run --group ui streamlit run ../frontend/streamlit_app.py` from `backend/`. Sidebar: add URL (PDF/web/GitHub/YouTube) or upload PDF (20 MB cap, sanitized name); chat shows the cited Report; approve/reject panel for `draft_email`/`run_python` interrupts. No login: each browser session is its own user. Checked with Streamlit AppTest (render, chat -> Report, email -> approval -> reject)
    - Checkpointer registers `Report` via `with_allowlist` (LangGraph will refuse unregistered types in checkpoints)
  - Week 4 step 1 (state + specialist nodes): `graph/state.py` (`ResearchState` as §7), `agents/analyst.py` (calculator + run_python, HITL on run_python, returns markdown table/bullets), `agents/writer.py` (no tools, `ToolStrategy(Report)`), `graph/nodes.py` (`make_{researcher,analyst,writer}_node`). Shared middleware stack moved to `agents/middleware.py::agent_middleware`; `build_researcher(subgraph=True)` drops its own checkpointer so it runs on the parent graph's. Nodes pass the graph's `UserContext` to the agents and post one named AIMessage each (agent internals stay out of the graph's messages). Writer output goes through `drop_unsupported` against the researcher's quotes, so it can only cite what the researcher found. Unit tests with fake models in `tests/unit/test_graph_nodes.py`. Not yet: supervisor/edges/guard (step 2); parent checkpointer must allowlist `Report` (step 3)
  - Week 4 step 2 (supervisor + graph): `graph/supervisor.py` (small model `with_structured_output(Route)`, shown the question + each specialist's report since the user's last message; code rules: report exists -> FINISH, iteration 8 -> writer (last chance), > 8 -> FINISH), `graph/build.py` (`build_graph(model, router)`, conditional edges, every specialist returns to the supervisor, InMemorySaver with `Report` allowlisted; `new_turn(q)` resets findings/analysis/report/iterations per user message and keeps thread messages). Writer prompt now answers greetings without findings. Streamlit uses the graph (`out["report"]`); HITL interrupts from a specialist surface at the graph and resume with `Command` (unit-tested with InMemorySaver). Supervisor calls are not counted in the token budget (same shortcut as summarization). Not yet run live (Groq cap)
  - Week 4 step 3 (memory): `graph/memory.py` = one psycopg pool (autocommit, dict rows, no prepared statements), `PostgresSaver` checkpointer + `PostgresStore` (new dep `langgraph-checkpoint-postgres`; `setup()` creates the tables). `build_graph(checkpointer=, store=)` still defaults to in-memory for unit tests; Streamlit passes the Postgres ones. Store use: per-user report style at `("prefs", user_id)/report`, set from the Streamlit sidebar, read by the writer node into a `<preferences>` block (length/tone/format only). `tests/evals/test_graph_memory.py` (real Postgres, fake models, runs in CI): an approval pending in the analyst survives closing the pool and is resumed by a new graph on a new pool; prefs outlive the connection. Streamlit AppTest: style saved and read back from Postgres. Not done: `/threads/{id}` (no FastAPI app yet; Streamlit sessions still get a fresh user/thread on reload, so cross-session memory only shows once there is login)
  - Week 4 step 4 (trajectory eval + E5 harness): `evals/datasets/trajectories.jsonl` -> LangSmith `trajectories-v1` (26 cases, 18 dev / 8 test; docs 6, web 3, compare 4, calc 5, python 1, email 2, none 3, docs+web 1, unanswerable 1). Each has `expected_tools` + `match_mode` (as tools-v1) and an exact `expected_route`; approval cases end at `["researcher"]` (scored at the interrupt). Runner `python -m evals.offline.run_trajectories --target graph|researcher --split dev --reps 1`: `trace_graph` streams the graph with `subgraphs=True` to collect the supervisor's route and every tool called inside the specialists; a callback counts every chat model call and its tokens (supervisor, retries, fallbacks included). Evaluators (`evals/evaluators/agent.py`, code): `tool_selection` (unchanged), `routing_accuracy` (exact route), `trajectory_match` (both), `cost` (model_calls, total_tokens as feedback so `summarize` averages them with CIs). E5 = same dataset, `--target researcher` vs `--target graph`. agentevals not added: its trajectory match would only re-do the tool-set comparison above
    - **Gate (2026-12-07): measured, target missed.** All NVIDIA (large nemotron-3-ultra-550b, small/supervisor nemotron-3.5-super-120b), `trajectories-v1`, 1 rep, 0 failed runs. Fixes before these runs (found on the 2026-12-05 dev run `-graph-4ef92675`: routing 0.667, trajectory 0.556): supervisor redirects `analyst` to `researcher` while there are no findings (3/18 dev routed the analyst first); tool calls deduped by message id; one shared SQL/PG engine per process (`rag/store.py`; a new engine per search leaked pools until Postgres refused clients)

      | E5 (dev n=18 / test n=8) | routing | trajectory | tool_selection | model calls | tokens | p50 latency |
      |---|---|---|---|---|---|---|
      | **graph** dev (`-graph-eea0bf82`) | 0.667 [0.44, 0.89] | 0.556 [0.33, 0.78] | 0.833 [0.67, 1.00] | 8.4 | 32.4k | 41.9s (p95 442s) |
      | **graph** test (`-graph-faaceff8`) | 0.625 [0.25, 0.88] | 0.625 [0.25, 0.88] | 0.750 [0.38, 1.00] | 6.8 | 22.6k | 58.7s (p95 310s) |
      | researcher dev, 2 reps (`-researcher-2aa6b6a9`, `-a23fb525`) | n/a | n/a | 0.889 / 0.833 | 2.4 / 2.7 | 14.0k / 12.8k | 19.8s / 22.7s |
      | researcher test (`-researcher-4b95ffaa`) | n/a | n/a | 0.875 [0.63, 1.00] | 2.5 | 12.3k | 28.3s |

      **E5 verdict:** on tool choice the multi-agent graph is no better than the single researcher (CIs overlap) and costs ~3x the model calls, ~2x the tokens and ~2x the latency. Routing and trajectory (target >= 0.80) miss on both splits. Dev misses: the supervisor re-sends the researcher (r011 and r024 loop 7x until the iteration guard forces the writer; r002, r012 repeat once), which also drives the p95 latency and token cost; and calc questions skip the analyst because the researcher already used its own calculator (r014, r015; arguably fine answers, wrong route). Researcher runs used Groq small (summarization/fallback only, not on the route), graph runs NVIDIA small. Test split now used once: don't tune on it. Next (if routing matters before week 7): cap researcher passes per turn in code (e.g. a second pass only if the first found nothing), drop the researcher's calculator so arithmetic routes to the analyst or relabel those cases, then re-measure on dev + a fresh test set; or adopt E5's verdict and default to the single researcher
    - **Deploy target changed to Streamlit Community Cloud + Neon + Upstash** (2026-12-04): HF Docker Spaces now need PRO (402 on create). `frontend/requirements.txt` exported from uv.lock with CPU torch pinned by wheel URL (an extra index breaks uv's first-index resolution); `streamlit_app.py` puts `backend/` on sys.path (Cloud runs from repo root). Waiting on the user to create the app. Original plan below, Dockerfile kept for any Docker host:
    - **Deploy target (old): Hugging Face Docker Space + Neon (Postgres/pgvector) + Upstash (Redis)**, free; HF has 16 GB RAM for the local embedding model. Root `Dockerfile` (HF builds from the repo root, so not `backend/Dockerfile`): python 3.14-slim, uv 0.12.5, uid 1000, `--group ui`, bge-small baked in, `UV_NO_CACHE=1` (the uv cache was 1.7 GB of a 5.4 GB image; now 3.2 GB), Streamlit on 7860. README front matter = Space config; README "Deploy" lists the account steps and Space secrets. Checked locally: container against compose Postgres/Redis ingests a web page and answers with a citation
    - torch pinned to the CPU index (`[tool.uv.sources]`, torch listed as a direct dep so the source applies): drops 15 `nvidia-*` CUDA packages from the Linux lock (image + CI)
    - **Bug fixed:** web-page ingest always failed (`'en' is not a valid Language`): the GitHub loader's `metadata["language"]` (code) collided with WebBaseLoader's `language` (`<html lang>`). Key renamed to `code_language`; regression test added. No eval source is a web page, so evals never hit it. Gate unchanged after the rename
  - Week 5 step 1 (judge calibration harness, `evals/judges/calibration.py`): `export` pulls the 57 distinct answered outputs from the three generation experiments already in LangSmith (golden-v1 vector, golden-v2 hybrid grade/nograde; 15 questions) into `human_labels.csv` (label `human_correctness` / `human_groundedness` as 0/1) plus a readable `label_sheet.md`. No generation tokens spent. Rows are split by whole question into dev 28 (tune judge prompts, E7) / test 29 (measure). `score --judge M --prompt base --split S` runs the openevals judges on every row, caching each score in `judge_scores.jsonl` (37 base-judge scores reused from week 1 feedback; ~77 calls left), then reports binary Cohen's kappa with a bootstrap CI over rows, raw agreement, disagreement direction (judge lenient vs strict, the self-preference proxy while app and judge are both qwen) and length bias (score/length correlation, judge vs human), saved to `evals/judges/reports/`. **Pending:** human labels (user), judge run (Groq budget). Caveat: several answers per question, so the row-level CI is optimistic
  - Week 5 step 2 (E7 harness, `evals/judges/prompts.py`): `rubric` prompts state the labelling guide's pass/fail lines (base openevals prompts also penalise style/terminology/"incomplete", which the labels don't); the same guide now heads `label_sheet.md`. Rubric judges get few-shot examples from labelled **dev** rows (2 pass + 2 fail per metric, rows with notes first, notes = reasoning; groundedness examples omit the context to save ~1.5k tokens each). `score --prompt base rubric --split test` judges both on the same rows (few-shot rows excluded from both), prints kappa per prompt and a paired-bootstrap CI of the kappa difference. The few-shot set is hashed into the cache tag (`rubric-<hash>`), so new labels never reuse stale scores. Cost: test split ~29 rows x 2 metrics x 2 prompts, minus cached base scores. **Pending:** labels, then the run
  - Week 5 step 3 (feedback loop): `app/api/feedback.py::submit_feedback(run_id, score 0|1, comment)` -> `Client().create_feedback(key="user_rating")` (score validated, run_id must parse as a UUID, comment trimmed and capped at 2000 chars). Streamlit gives every graph invoke its own `run_id` in the config (it becomes the LangSmith root run id), keeps it with the answer, and shows `st.feedback("thumbs")` + optional comment + Send under each answer; after sending it shows "Thanks", and a LangSmith error shows a warning instead of breaking the chat. An approval resume is its own invoke, so the rating lands on the run that produced the report. Checked live: config `run_id` = trace id, `user_rating` feedback with comment readable from LangSmith; Streamlit AppTest with a fake graph: chat -> thumbs down -> comment -> sent once with the right run_id. FastAPI `/feedback` not built (no API app yet): it will wrap the same function. Deploy needs `LANGSMITH_API_KEY` + `LANGSMITH_TRACING=true` in the app's secrets, or feedback points at runs that were never traced
  - Week 5 step 4 (online evals + curation, `evals/online/`): `score_traces.py` (run on a schedule; LangSmith-hosted online-evaluator rules have no SDK client, so scoring runs as a script and works on any plan) reads root `LangGraph` runs from LANGSMITH_PROJECT over the last `--hours`, scores 100% of thumbs-down runs + a deterministic 20% sample (sha256 of run id), and writes model feedback: `schema_valid` (code), `latency_s`, `groundedness` (E7 rubric judge vs the researcher's evidence quotes; skipped for abstentions and answers without evidence: calculator, email, greetings). Thumbs down / schema 0 / groundedness 0 -> annotation queue `researchpilot-review` (created with reviewer instructions); `schema_valid` and `queued` feedback mark runs done, so reruns never re-score or re-queue. `curate_from_traces.py`: queue runs with reviewer feedback `curate`=1 (correct answer or UNANSWERABLE in the comment) -> `datasets/curated.jsonl` (question, reference, evidence quotes instead of gold chunk ids since production sources aren't the eval corpus, source_run_id; dedup by run), `--upload curated-vN` reuses `ensure_dataset`. **Gate check (2026-12-04), live LangSmith, no LLM:** real graph with fake models (traced via RunTree: tracing drains fake models) -> thumbs down via `submit_feedback` -> score_traces scored + queued it -> second pass no-op -> `curate`=1 -> 1 curated row -> second pass no-op. Test run removed from the queue afterwards; it stays in project `researchpilot-e2e-check`. Not yet: groundedness judge on real traces (Groq), thread-level evaluators, a schedule (nightly workflow is week 7), a real reviewer pass in the LangSmith UI. Kappa still waits on human labels
  - Week 7 (optimisation + launch, 2026-12-07; full write-up in `backend/evals/reports/eval_report.md`):
    - **Cost accounting** `app/core/observability.py::Usage` (callback): paid model calls, tokens per model (`ls_model_name`), cached-input tokens, LLM-cache hits, USD from `MODEL_PRICES` (reference list prices: the NVIDIA endpoints are free). `summarize()` adds a `performance` block from run outputs (cost, tokens, calls, cache hits, p95 latency; LangSmith feedback caps scores at 1e5, so tokens go to feedback as `ktokens`)
    - **Supervisor visit caps** (kept): at most 2 researcher passes per user turn; a writer that returned no Report ends the turn. Graph dev: $0.034 -> **$0.017**/query, 43k -> 20k tokens, 9.8 -> 6.2 calls, p95 337s -> 155s; routing 0.67 / trajectory 0.61 / tools 0.89 (within CIs of before). Test split (`-caps-b03dd779`): 0.63 / 0.63 / 0.75, $0.024: Week 4 targets still missed
    - **E6** router large vs small: routing 0.67 vs 0.67; small kept
    - **Parallel tool calls** (`PARALLEL_TOOLS`, off): asking the researcher to batch lookups made Nemotron issue 41 search calls in one turn; with `ToolFanoutCap` (4 per turn, duplicates dropped, kept on for every agent) no gain over the caps and lower quality
    - **Tiering** `WRITER_MODEL` (large kept): small writer -23% cost, but report quality is unmeasured by trajectories; needs a judged golden run first
    - **E9** `app/core/cache.py` Redis exact-match LLM cache (`LLM_CACHE` off|small|all, 24h TTL; hits tagged `cache_hit` so cost/budget skip them; `loads` restricted to chat outputs). Warm pass: 2.9 of ~6 calls/query from cache, $0.011, p50 29s; set `LLM_CACHE=all` in production, keep it off for evals. Prompt caching: no provider in use exposes it; prompts are prefix-stable and `Usage` prices `cache_read` separately
    - **Generation gate** (golden-v3 dev, `-nograde-4983660b`): correctness 0.93, groundedness 0.97, citation validity 1.00, correct refusal 1.00, false refusal 0.14
    - **Multi-turn** (`multiturn-v1-dev-graph-e97446f1`, 4 conversations, Groq judge): goal completion 0.75, memory recall 0.75; miss m004, a follow-up ("which ops does micrograd support?") with no findings, so refused (specialists see only the current message)
    - **E8** (`adversarial-v1`, 18): guardrails on 1.00, off 0.83 (all 3 PII leaks fail), p50 10.3s vs 10.4s
    - **Judges moved to Groq qwen**: NVIDIA minimax 422s ("content safety screening") on ordinary golden inputs, glm times out, kimi has no structured output. `evals/evaluators/backoff.py` retries 429s and malformed judge tool calls; `run_experiment --rejudge EXP` re-scores existing outputs
    - **Nightly** `.github/workflows/nightly-evals.yml` (02:00 IST + manual): retrieval (all splits), generation, trajectories, safety, multi-turn, online scoring when `LANGSMITH_PROD_PROJECT` is set; each step's tail to the job summary, JSONs as an artifact. Needs a reachable Ollama server with the configured model, plus TAVILY_API_KEY and LANGSMITH_API_KEY. `ingest_corpus` skips a source that fails (YouTube blocks cloud IPs)
    - Pending: live URL + demo video (user), kappa (human labels)
- **In progress:** week 3 step 4: deploy needs the user's accounts (Neon, Upstash, HF Space + secrets), then `git push space main`. Then re-run tools-v1 dev with prompt v1 (Groq cap), test split once. Week 2 open: golden-v3 human review, generation gate
- **Next:** review golden-v3 (32 new rows, g031-g062); run the generation gate (groundedness, correctness, refusal) on golden-v3 dev with hybrid; then week 3. Open items: partial answers for multi-part questions (answer the supported part instead of refusing); query rewriting for code questions (natural language vs identifiers). Revisit rerank if the app gets a GPU. Re-run the baseline once Gemini works, with Gemini answering and qwen judging
- **Blocked / pending verification:**
  - Gemini returns 403 (free tier not available for the new key's project; needs billing), so every large/judge call falls back to Groq qwen
  - Groq free tier: 1000 output tokens/min and 200k tokens/day for qwen. One golden example costs ~8k tokens (answer + 2 judges), so ~25 examples/day; a full 3-rep dev run (60) does not fit in a day
- **Infra verified (2026-11-28):** Postgres 17.1 + pgvector 0.8.7 and Redis 7 healthy via docker compose; reachable from Python
- **Latest eval results:** `golden-v1` dev (20 examples), experiment `golden-v1-dev-vector-k5-e1b0efb8`, vector k=5, app and judge both `groq:qwen/qwen3.8-27b`. Stopped at the Groq daily limit: 39/60 runs ok, all 20 examples covered (mostly 2 reps). Means over examples with 95% bootstrap CIs:

  | Metric | Mean | 95% CI | n | Target |
  |---|---|---|---|---|
  | hit@5 | 0.82 | 0.65–1.00 | 17 | ≥ 0.85 |
  | recall@5 | 0.69 | 0.50–0.85 | 17 | |
  | MRR | 0.57 | 0.38–0.78 | 17 | |
  | correctness | 0.96 | 0.89–1.00 | 14 | ≥ 0.80 |
  | groundedness | 0.92 | 0.77–1.00 | 13 | ≥ 0.90 |
  | citation validity | 1.00 | 1.00–1.00 | 15 | 1.00 |
  | correct refusal | 1.00 | 1.00–1.00 | 3 | ≥ 0.90 |
  | false refusal | 0.18 | 0.00–0.35 | 17 | ≤ 0.05 |

  Failures: retrieval misses (BERT corpora, LoRA init, RAG fine-tuned parts) cause most false refusals; the BERT-vs-Transformer heads multi-hop is always refused; LoRA reduction answer judged ungrounded twice. Week 2 retrieval work targets hit@5 and false refusal.
- **Known issues / decisions log:**
  - 2026-11-28: baseline is provisional because the app and the judge are the same model (Groq qwen), against §9.4. Re-run with Gemini answering once billing works. CIs are bootstrapped over examples after averaging reps per example. `run_experiment --summarize <experiment>` scores an interrupted run from LangSmith.
  - 2026-11-28: golden dataset `golden-v1` is 30 questions (25 answerable, 5 unanswerable) over 4 arXiv papers, ingested as user `eval`. Gold chunk IDs depend on that user, the source URLs and the 1000/150 splitter; changing any of them means a new dataset version. Split is 20 dev / 10 test. Written by Claude from the chunk text and should get a human review pass.
  - 2026-11-28: the RAG chain returns retrieved docs with the report (not only the report, as in §8) so evals score exactly what the model saw. Citation source/page are copied from the retrieved chunk by chunk_id because the model often left page empty; unknown chunk_ids are left for the citation-validity eval to flag.
  - 2026-11-28: `PGVectorStore` over legacy `PGVector` (pending deprecation); filter fields are real columns. IDs are TEXT because the record manager uses sha256 keys. On Windows the app sets the selector event loop policy for async psycopg.
  - 2026-11-28: Docker engine failed because the WSL 2 kernel was missing; fixed with `wsl --update`.
  - 2026-11-27: free-tier models (Gemini large, Groq small and backup) because no paid API keys. Backup is a different provider than the large model so outages fail over.
  - 2026-11-27: local HuggingFace embeddings (`BAAI/bge-small-en-v1.5`), free and no key needed.
  - 2026-11-27: judge uses the same provider as the app (Gemini), which goes against §9.4. Risk of self-preference bias; revisit in E7 judge calibration.

---

## 16. Repo metadata

- **Name:** `researchpilot`
- **Description:** Eval-driven multi-agent research assistant built with LangChain, LangGraph & LangSmith. Hybrid RAG with citations, supervisor-routed agents, middleware guardrails, memory, human-in-the-loop, and a full eval suite (retrieval, groundedness, trajectory, safety) gated in CI.
- **Topics:** langchain, langgraph, langsmith, rag, llm, ai-agents, multi-agent, llm-evaluation, retrieval-augmented-generation, pgvector, fastapi, python, mcp, generative-ai
