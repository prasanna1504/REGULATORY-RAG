# RegulatoryRAG

Hybrid-retrieval Q&A over Indian financial regulations (RBI, SEBI, IRDAI)
with LLM-as-Judge evaluation and an agentic multi-hop layer.

- **[DESIGN.md](./DESIGN.md)** — engineering principles with primary-source
  attribution and per-principle measurement plans.
- **[RegulatoryRAG_README.md](./RegulatoryRAG_README.md)** — original long-form
  design doc.
- This README is the quickstart.

## Demo

Four live scenarios running on **Groq — LLaMA 3.3 70B** against the indexed RBI / SEBI / IRDAI corpus.

### Scenario 1 — Hybrid Retrieval with Citations (RBI)
Query: *"What are the requirements for banks to reconcile SGL account balances with the PDO?"*

Full cited answer drawn from multiple RBI circulars, reranked by cross-encoder.

![Scenario 1 — RBI SGL reconciliation](assets/screenshots/Q1.png)

---

### Scenario 2 — Hallucination Guard (Refusal)
Query: *"What is the maximum period for an AMC to disclose the full portfolio of its schemes under SEBI regulations?"*

The system retrieved the right SEBI Mutual Funds documents but correctly **refused to fabricate** the specific deadline rather than hallucinate.

![Scenario 2 — Guardrail refusal](assets/screenshots/Q2.png)

---

### Scenario 3 — Multi-Hop Agent (Cross-Corpus Synthesis)
Query: *"Compare corporate governance requirements for insurers under IRDAI and disclosure requirements under SEBI LODR."*

The agent automatically decomposes into **Sub-Q1 → Sub-Q2 → Sub-Q3**, queries each corpus independently, then synthesizes a final answer.

![Scenario 3 — Multi-hop sub-questions](assets/screenshots/Q3_1.jpg)
![Scenario 3 — Sub-question answers](assets/screenshots/Q3_2.jpg)
![Scenario 3 — Final synthesis](assets/screenshots/Q3_3.jpg)

---

### Scenario 4 — Partial Answer + Guardrail
Query: *"What are the solvency margin requirements for general insurance companies under IRDAI Assets, Liabilities and Solvency Margin Regulations?"*

Retrieves the exact regulation, extracts the one quantified fact present in the chunks (150% control-level solvency margin), and refuses to fabricate the remaining specifics.

![Scenario 4 — Solvency margin partial answer](assets/screenshots/q4.jpg)

---

## Quickstart

```bash
# 1. Python 3.11 virtualenv
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Credentials
cp .env.example .env
# edit .env — minimum: GROQ_API_KEY (free tier, default model)

# 3. Data: pick ONE of the following paths.

#    Path A: bring your own PDFs (RBI/SEBI/IRDAI mix)
#      Drop PDFs into data/raw/{RBI,SEBI,IRDAI}/
#      python scripts/build_index.py

#    Path B: use the Vishva007 RBI-Circular-QA dataset (RBI only, 1000 gold Qs)
#      python scripts/build_index_from_hf.py --limit 5000   # smoke test
#      python scripts/build_gold_from_hf.py --limit 200     # matching gold set

# 4. Ask a question
python scripts/query.py "Can an NBFC charge a prepayment penalty on floating-rate loans?"

# Scope to a single regulator to sharpen retrieval (Path A only):
python scripts/query.py --regulator RBI "KYC requirements for onboarding a minor"
```

## Running the services

```bash
# API (http://localhost:8000/docs)
uvicorn src.api.main:app --reload --port 8000

# Streamlit demo UI (http://localhost:8501)
streamlit run streamlit_app/app.py

# Or both via Docker
docker-compose up --build
```

## Running the eval harness

```bash
# Fill in data/eval/gold_questions.json (see gold_questions.example.json for schema)
python scripts/run_eval.py --model openai:gpt-4o-mini
python scripts/run_eval.py --no-rerank --out results/baseline.json   # ablation
```

## Layout

```
src/
  ingestion/       PDF -> markdown -> token-aware chunks -> BM25 + Chroma indices
  retrieval/       preprocessor, dense, sparse, RRF fusion, cross-encoder reranker
  generation/      multi-LLM clients, prompts, citation validator, RAG generator
  agent/           classifier, planner, synthesizer (multi-hop orchestrator)
  evaluation/      rule metrics, LLM-as-Judge, eval runner, tokenizer/embedding analysis
  api/             FastAPI service
scripts/           build_index.py, query.py, run_eval.py
streamlit_app/     demo UI
tests/             pytest unit tests (no network/GPU required)
```

## Tests

```bash
pytest tests/
```

The tests exercise chunking, citation validation, and RRF fusion without
requiring any model downloads or API keys.
