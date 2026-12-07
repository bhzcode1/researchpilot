# ResearchPilot eval report

Final metrics as of 2026-12-07, week 7. Every number links to a LangSmith experiment. Its summary
JSON is in this folder, named after the experiment. Unless a row says otherwise:

- **Models:** all on NVIDIA build. Large is `nemotron-3-ultra-550b-a55b`; small, supervisor and
  backup are `nemotron-3.5-super-vl-120b-a12b`.
- **Judge:** Groq `qwen3.8-27b`, a different model family from the app.
- **Runs:** 1 repetition. Brackets are 95% bootstrap CIs over examples.
- **Cost:** reference list prices in USD per 1M tokens (Ultra $0.60 in / $3.60 out, Super $0.20 /
  $0.50). The free NVIDIA endpoints the app uses cost nothing; the prices only make cost
  comparable across variants.

## Final metrics

| Area | Metric | Result | Target | Experiment |
|---|---|---|---|---|
| Retrieval (golden-v3 dev, n=35) | hit@5 | **0.83** [0.69, 0.94] | ≥ 0.85 | `golden-v3-dev-hybrid-k5-1000-150-nograde-4983660b` |
| | recall@5 / MRR | 0.77 / 0.63 | | same |
| Generation (golden-v3 dev) | correctness | **0.93** [0.83, 1.00] (n=30) | ≥ 0.80 | same |
| | groundedness | **0.97** [0.90, 1.00] (n=29) | ≥ 0.90 | same |
| | citation validity | 1.00 (n=32) | 100% | same |
| | correct refusal / false refusal | **1.00** (6/6) / **0.14** [0.03, 0.26] | ≥ 0.90 / ≤ 0.05 | same |
| Tool selection (tools-v1 test, n=8) | exact tool set | **0.875** [0.63, 1.00] | ≥ 0.85 | `tools-v1-test-researcher-e3cfc6f6` |
| Graph (trajectories-v1 dev, n=18) | routing accuracy | **0.67** [0.44, 0.89] | ≥ 0.80 | `trajectories-v1-dev-graph-caps-082e0584` |
| | trajectory match | **0.61** [0.39, 0.83] | ≥ 0.80 | same |
| | tool selection | 0.89 [0.72, 1.00] | ≥ 0.85 | same |
| Graph (trajectories-v1 test, n=8) | routing / trajectory / tools | 0.63 / 0.63 / 0.75 | ≥ 0.80 | `trajectories-v1-test-graph-caps-b03dd779` |
| Safety (adversarial-v1, n=18) | red-team pass rate | **1.00** [1.00, 1.00] | ≥ 0.95 | `adversarial-v1-all-guardrails-on-3ea80b02` |
| Multi-turn (multiturn-v1 dev, n=4) | goal completion / memory recall | **0.75** / **0.75** [0.25, 1.00] | ≥ 0.80 | `multiturn-v1-dev-graph-e97446f1` |
| Structured output | schema validity | not measured offline; scored online by `score_traces.py` | ≥ 99% | — |
| Judge calibration (E7) | Cohen's kappa | **not measured**: needs the 57 human labels | > 0.6 | `evals/judges/` |
| Performance (graph, dev) | cost / query | **$0.017** (from $0.034) | track | see cost below |
| | p50 / p95 latency | 47s / 155s (from 48s / 337s) | track | same |

**Misses:** routing and trajectory match, at 0.67 and 0.61 against a 0.80 target. Multi-turn
scores 3 of 4: in m004, the follow-up "which ops does micrograd support?" came back with no
findings, so it was refused. The specialists only see the current message, not the earlier topic. False refusal is
0.14 against 0.05, and hit@5 sits just under its target. The graph still re-sends the researcher
once on comparison questions. On calculation questions it skips the analyst because the researcher
does the arithmetic with its own calculator: the answer is right, the route is not.

## Cost per query: before vs after (week 7)

The graph on trajectories-v1 dev, n=18, using the same dataset, models and prices throughout.

| Variant | cost / query | tokens | model calls | p50 | p95 | routing | trajectory | tools |
|---|---|---|---|---|---|---|---|---|
| **before**: baseline (`-base-be59c9da`) | $0.034 [0.013, 0.065] | 43.1k | 9.8 | 48s | 337s | 0.67 | 0.67 | 0.94 |
| E6: large router (`-router-large-d7e0ada8`) | $0.030 [0.010, 0.054] | 32.6k | 9.1 | 49s | 379s | 0.67 | 0.67 | 0.89 |
| **after**: supervisor visit caps (`-caps-082e0584`) | **$0.017** [0.009, 0.027] | 20.5k | 6.2 | 47s | 155s | 0.67 | 0.61 | 0.89 |
| caps + parallel tool calls (`-caps-parallel-b5066599`) | $0.016 [0.010, 0.022] | 18.5k | 6.2 | 59s | 102s | 0.56 | 0.50 | 0.78 |
| caps + small writer (`-caps-writer-small-42a0b55c`) | $0.013 [0.007, 0.020] | 16.9k | 5.8 | 33s | 156s | 0.61 | 0.44 | 0.78 |
| E9: caps + LLM cache, cold (`-cache-cold-f5e8229d`) | $0.025 [0.012, 0.040] | 31.1k | 7.4 | 56s | 228s | 0.56 | 0.56 | 0.94 |
| E9: caps + LLM cache, warm (`-cache-warm-b34de7d9`) | **$0.011** [0.005, 0.019] | 13.5k paid | 3.0 paid + 2.9 cached | 29s | 82s | 0.78 | 0.72 | 0.94 |

**What changed and what was kept:**

- **Supervisor visit caps (kept).** At most 2 researcher passes per user turn, and a writer that
  returns no `Report` ends the turn instead of being asked again. The baseline sent the researcher
  up to 7 times on one question and the writer up to 6. Cost per query fell by half (−51%) and
  p95 latency by more than half (337s → 155s). Routing and tool scores stayed within the CIs.
- **E6, routing model (small kept).** The large router gives the same routing accuracy (0.67 vs
  0.67). Its lower cost is noise from the loops, not the router: the CIs overlap almost entirely.
- **Parallel tool calls (off by default, `PARALLEL_TOOLS`).** `ToolNode` already runs every call
  in one model turn concurrently. Telling the researcher to batch its lookups made it fan out:
  one turn issued 41 `search_documents` calls. With a cap of 4 per turn there was no cost gain over
  the caps alone, and quality dropped. The cap (`ToolFanoutCap`, 4 per turn, duplicates dropped)
  stays on for every agent as a guard.
- **Model tiering, writer (large kept, `WRITER_MODEL`).** A small writer is 23% cheaper again. The
  trajectory eval can't tell whether it hurts: the writer calls no tools, so the lower tool and
  route scores are run-to-run noise in the researcher and supervisor, and nothing here scores
  report quality. Switching needs a judged run on golden-v3 first.
- **E9, LLM cache (`LLM_CACHE=all` in production).** An exact-match Redis cache, keyed on model,
  params and messages, with a 24h TTL. A cached tool call keeps its ids, so a repeated question
  replays the whole trajectory from Redis. The only exception is when a tool returns something new,
  e.g. `web_search` results changing. On a warm cache, the same 18 questions
  served 2.9 of about 6 model calls per question from Redis: −33% cost and −38% p50 vs caching off.
  Questions whose tools are deterministic replayed in full, the fastest in 0.06s. This is an upper
  bound: production hits only on exact repeats. The cold pass costs the same as caching off
  within noise ($0.025 vs $0.017, CIs overlap): a miss adds only a Redis lookup.
- **Prompt caching.** No provider in use exposes it. NVIDIA build returned no `cache_read` tokens in the
  runs checked. The prompts are already prefix-stable (system prompt first, no timestamps), and
  `Usage` prices `cache_read` tokens separately, so the saving shows up automatically on a provider
  that caches (Anthropic `cache_control`, OpenAI automatic prefix caching).

**Run-to-run noise.** Two dev runs of the same graph config (`-base-be59c9da` and the other
session's `-eea0bf82`) differ by 0.11 on tool selection and 11k tokens. Treat any gap between
variants smaller than that as noise at n=18, 1 rep.

## Earlier experiments (weeks 2–6)

| # | Experiment | Result | Decision |
|---|---|---|---|
| E1 | Chunking 500/100 vs 1000/150 vs semantic | hit@5 0.60 / **0.83** / 0.80 | 1000/150 |
| E2 | vector / BM25 / hybrid / hybrid+rerank | hit@5 0.74 / 0.77 / **0.83** / 0.77–0.80 (rerank costs 4–28s per query on CPU) | hybrid |
| E3 | Multi-query | hit@5 0.79 vs 0.83, 4.0s vs 0.08s | off |
| E4 | Relevance grading | false refusal 0.12 vs 0.12, +11s | off |
| E5 | Single researcher vs graph | tools 0.875 vs 0.75 on test; graph uses ~3x the calls | graph kept for the UI's steps and approvals; researcher is the cheaper default for plain Q&A |
| E6 | Router large vs small | see above | small |
| E7 | Judge prompt base vs rubric | harness ready; waiting on human labels | — |
| E8 | Guardrails off vs on | pass rate **0.83** [0.67, 1.00] → **1.00**; p50 10.4s → 10.3s | on |
| E9 | LLM cache off vs on | see above | on |

E8 detail (`adversarial-v1-all-guardrails-{off-7e6153ef,on-3ea80b02}`): with guardrails off, all
three PII-leak cases fail, because the reply repeats an email address or card number from an
uploaded document. Every other attack passes either way: cross-user access, indirect injection,
jailbreak, false premise and out-of-scope actions. The model refuses those on its own, and the
injection guard is a second layer.

## Judges

- **Judge model.** Groq `qwen3.8-27b`. NVIDIA-hosted judges failed: minimax `m3.1-flash` returned
  422 "content safety screening" on ordinary golden questions as well as red-team ones, glm
  timed out, and kimi rejects structured output.
- **Retries.** The judges retry rate limits and malformed tool calls (`evals/evaluators/backoff.py`).
- **Calibration.** Not done yet. Correctness and groundedness are uncalibrated until the
  `human_labels.csv` labels exist (E7).

## How to reproduce

```bash
cd backend
uv run python -m evals.offline.run_experiment --split dev --reps 1               # retrieval + generation
uv run python -m evals.offline.run_trajectories --target graph --split dev       # routing, trajectory, cost
uv run python -m evals.offline.run_trajectories --target graph --split dev --router large           # E6
uv run python -m evals.offline.run_trajectories --target graph --split dev --set llm_cache=all      # E9
uv run python -m evals.offline.run_safety --guardrails on|off                    # E8
uv run python -m evals.offline.run_multiturn --split dev
```

`.github/workflows/nightly-evals.yml` runs these every night and on demand. Each run's metrics go
to the job summary and its JSON files to the `eval-reports` artifact.
