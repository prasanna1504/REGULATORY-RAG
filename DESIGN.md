# DESIGN.md — RegulatoryRAG

Production engineering principles driving this system, with the primary
sources for each decision. Each principle maps to concrete code and a
measurement plan so the claim is defensible.

---

## 1. Cache-friendly prompts (static/dynamic split)

**Principle.** Every system prompt is stable across sessions; every request's
dynamic content — retrieved passages, sub-answers, candidate questions —
lives in the user message. The boundary is explicit in `src/generation/prompts.py`
and enforced by the LLM-client layer.

**Why it matters.** Provider prompt caches reuse the stable prefix across
requests, so a ~1–2k-token system prompt shared across a 50-question eval
run should be billed (and decoded) once, not fifty times.

**Primary sources.**
- Anthropic prompt caching: <https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching>
- OpenAI prompt caching: <https://platform.openai.com/docs/guides/prompt-caching>
- Google explicit context caching: <https://ai.google.dev/gemini-api/docs/caching>

**Where it lives.**
- `src/generation/prompts.py` — `SYSTEM_RAG`, `SYSTEM_CLASSIFIER`,
  `SYSTEM_PLANNER`, `SYSTEM_SYNTHESIZER`, `SYSTEM_JUDGE` are static;
  `build_*_user_prompt` functions produce the dynamic half.
- `src/generation/llm_clients.py` — `AnthropicClient` wraps the system
  prompt in a `cache_control={"type": "ephemeral"}` block so the provider
  actually caches it. `LLMResult.usage["cached_tokens"]` surfaces the hit
  rate.

**Measurement plan.**
- Run `scripts/run_eval.py` twice back-to-back on the same gold set.
- Compare aggregate `usage.cached_tokens / usage.prompt_tokens` between runs.
- Compare wall-clock latency first-call vs warm-cache calls.

---

## 2. Meta-retriever with regulator routing

**Principle.** Expose one retrieval entry point that takes an optional
`regulator_hint`, rather than three per-regulator retrievers. Without a
hint, results are diversified round-robin across regulators so cross-
regulator questions don't get starved.

**Why it matters.** A single entry point keeps the agent's tool surface
small (easier to prompt, cheaper in tokens). The hint path gives the planner
a cheap way to scope a sub-question to one corpus once it has reasoned
about which regulator is in scope.

**Primary sources.**
- Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, SIGIR 2009):
  <https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf>
- Maximal Marginal Relevance / diversified retrieval (Carbonell & Goldstein,
  SIGIR 1998): motivates the regulator-quota coverage.
- Model Context Protocol tool-routing pattern: <https://modelcontextprotocol.io>

**Where it lives.**
- `src/retrieval/meta_retriever.py` — `MetaRetriever.retrieve(query, regulator_hint=...)`
  and `retrieve_per_regulator(query)` for planner fan-out.
- `src/generation/generator.py` — wraps any `HybridRetriever` in a
  `MetaRetriever` so callers can pass `regulator_hint` uniformly.

**Measurement plan.**
- Split the gold set into RBI-only, SEBI-only, IRDAI-only, and cross-
  regulator subsets.
- Compare Recall@5 with `regulator_hint=<gold_regulator>` vs unhinted on
  each subset.
- Compare Coverage@K (fraction of questions whose gold regulators all
  appear in top-K) between diversified and non-diversified retrieval.

---

## 3. Per-subagent context isolation

**Principle.** The classifier, planner, per-hop retriever+generator, and
final synthesiser each run with their own stable system prompt and their
own LLM client instance. No shared conversation history. The only data
that crosses role boundaries is explicit structured payloads: the
planner's list of sub-questions, each sub-answer's text and passages, and
the unified passage pool the synthesiser cites into.

**Why it matters.** Context contamination is a well-known failure mode in
long agentic sessions — planning quality degrades when the planner sees
retrieved passages, synthesis quality degrades when the synthesiser
inherits per-hop chatter. Each role also gets its own cache prefix.

**Primary sources.**
- LangGraph: <https://langchain-ai.github.io/langgraph/> (subgraph isolation)
- AutoGen: <https://microsoft.github.io/autogen/> (per-agent system messages)
- CrewAI: <https://docs.crewai.com/> (role/goal scoping)
- ReAct (Yao et al. 2022): <https://arxiv.org/abs/2210.03629> (separation
  of reasoning from tool use that downstream frameworks generalise)

**Where it lives.**
- `src/agent/classifier.py`, `src/agent/planner.py`, `src/agent/synthesizer.py`
  — each instantiates its own client with its own system prompt.
- `src/agent/synthesizer.py::AgenticRAG._answer_multi_hop` — strict data
  flow: planner → per-hop RAG → unified passage pool → synthesiser.

**Measurement plan.**
- Compare multi-hop faithfulness/relevance judge scores between the
  isolated variant (current) and a shared-context control (prepend all
  passages from all hops into one monolithic prompt).
- Track per-role token usage (`MultiHopResponse.usage`) to see where
  budget actually goes.

---

## 4. Citation grounding as enforcement, not decoration

**Principle.** Every factual claim in an answer must carry an inline
`[Source N]` pointer into the retrieved passages, and every cited `N`
must correspond to a passage that was actually retrieved. A refusal
template fires when the evidence is insufficient.

**Why it matters.** In regulated finance, a hallucinated clause is worse
than no answer. Programmatic citation validation catches the most common
hallucination mode (inventing a source) without needing the LLM judge.

**Primary sources.**
- Retrieval-Augmented Generation (Lewis et al. 2020):
  <https://arxiv.org/abs/2005.11401>
- "Measuring Attribution in Natural Language Generation Models"
  (Rashkin et al. 2021): <https://arxiv.org/abs/2112.12870>

**Where it lives.**
- `src/generation/prompts.py::SYSTEM_RAG` rules 1–3.
- `src/generation/citation_validator.py` — enforces `[Source N]` validity,
  flags uncited long answers.
- `src/config.py::REFUSAL_MARKER` — exact string the refusal path emits.

**Measurement plan.**
- Citation validity rate (valid / total) across the eval set.
- False-refusal rate: refusals on questions where gold passages are in
  the top-K (retrieval recall > 0).
- LLM-judge hallucination severity, broken down by cited vs uncited claims.

---

## 5. Rule-based + LLM-as-judge evaluation

**Principle.** Every retrieval metric (Recall@k, MRR, nDCG@k) is rule-based
against a hand-labelled gold set. The LLM-as-judge is used only for the
axes that require NL understanding (faithfulness, relevance, hallucination
severity) and is explicitly a *stronger* model than the systems under test.

**Why it matters.** Rule-based metrics give stable, comparable ablation
numbers cheaply; the judge catches what rules can't. Using the judge for
everything would be both expensive and less reproducible.

**Primary sources.**
- BEIR benchmark methodology (Thakur et al. 2021):
  <https://arxiv.org/abs/2104.08663>
- "Judging LLM-as-a-Judge with MT-Bench" (Zheng et al. 2023):
  <https://arxiv.org/abs/2306.05685>
- RAGAS framework: <https://github.com/explodinggradients/ragas>

**Where it lives.**
- `src/evaluation/metrics.py` — Recall@k, MRR, nDCG@k.
- `src/evaluation/llm_judge.py` — three-axis judge.
- `src/evaluation/runner.py` — orchestrates both per record.

---

## 6. Hybrid retrieval over pure dense

**Principle.** BM25 and BGE-large-en-v1.5 run in parallel; results are fused
with Reciprocal Rank Fusion (k=60). A cross-encoder reranker (BGE-reranker-large)
re-scores the fused top-20 down to the top-5 passed to generation.

**Why it matters.** Dense retrieval misses exact-term matches (clause
numbers, acronyms like `NBFC-ND-SI`) that regulatory text lives on. BM25
misses paraphrases. RRF combines both without needing to normalise scores
across incompatible scales. The cross-encoder is the second-stage filter
that turns a broad recall pool into high-precision final passages.

**Primary sources.**
- RRF: Cormack et al. 2009 (cited above).
- BGE embeddings (Xiao et al. 2023): <https://arxiv.org/abs/2309.07597>
- Cross-encoder reranking / two-stage retrieval (Nogueira & Cho 2019):
  <https://arxiv.org/abs/1901.04085>

**Where it lives.**
- `src/retrieval/sparse.py`, `src/retrieval/dense.py`, `src/retrieval/hybrid.py`,
  `src/retrieval/reranker.py`.

**Measurement plan.**
- Ablation rows: dense-only → hybrid → hybrid + rerank. Report
  Recall@5 / MRR / nDCG@10 per row.

---

## 7. Data provenance — bring-your-own PDFs or HuggingFace

**Principle.** The ingestion layer accepts two equivalent data sources:

1. **Raw PDFs** parsed with pymupdf4llm and token-chunked in-house.
2. **Vishva007/RBI-Circular-QA-Dataset** (HuggingFace, MIT-licensed) —
   already chunked, with an aligned 1000-row eval split. We compute
   deterministic chunk ids `{filename_stem}_{sha1(chunks_text)[:10]}` so
   the gold questions' `gold_chunk_ids` intersect directly with the
   indexed chunks — no fuzzy matching needed.

**Why it matters.** Path 1 gives control and SEBI/IRDAI coverage. Path 2
removes the hand-labelling bottleneck and provides a much larger gold
set (1000 vs ~50). Both produce the same downstream `Chunk` schema so
retrieval / generation / eval code is unchanged.

**Primary source.**
- Dataset: <https://huggingface.co/datasets/Vishva007/RBI-Circular-QA-Dataset>
  (48,934 rows, 3× augmentation per chunk, MIT).

**Where it lives.**
- `src/ingestion/hf_dataset_loader.py` — `load_corpus_chunks`,
  `load_gold_questions`, `chunk_id_for` (shared deterministic hash).
- `scripts/build_index_from_hf.py`, `scripts/build_gold_from_hf.py`.

**Caveat.** This dataset is RBI-only. Cross-regulator multi-hop
questions still need SEBI/IRDAI content from Path 1.

---

## Patterns considered and deferred

- **Agent loop as async state machine.** LangGraph-style explicit state
  transitions would improve testability but the current simple `answer()`
  flow is easy to follow and already per-phase isolated. Revisit if phase
  count grows beyond classify → plan → retrieve → generate → synthesise.
- **Microcompact of inter-hop passages.** Summarising retrieved chunks
  before passing them between hops is on the backlog; worth adding once
  multi-hop answers start hitting context-length ceilings on real queries.
- **Reactive compaction on 413.** Deferred — shouldn't trigger at current
  corpus sizes with top-K=5.
