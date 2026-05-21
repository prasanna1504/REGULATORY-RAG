# RegulatoryRAG

**A Hybrid-Retrieval Q&A System over Indian Financial Regulations with Integrated LLM-as-Judge Evaluation and Agentic Multi-Hop Reasoning**

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [What This Project Demonstrates](#2-what-this-project-demonstrates)
3. [System Architecture](#3-system-architecture)
4. [Complete Tech Stack with Versions](#4-complete-tech-stack-with-versions)
5. [Prerequisites and Environment Setup](#5-prerequisites-and-environment-setup)
6. [Data Acquisition](#6-data-acquisition)
7. [Repository Structure](#7-repository-structure)
8. [Implementation Guide - Week by Week](#8-implementation-guide---week-by-week)
9. [Evaluation Methodology](#9-evaluation-methodology)
10. [Agentic Multi-Hop Reasoning Layer](#10-agentic-multi-hop-reasoning-layer)
11. [Deployment](#11-deployment)
12. [Cost Estimate](#12-cost-estimate)
13. [Deliverables Checklist](#13-deliverables-checklist)
14. [Resume Bullets](#14-resume-bullets)
15. [Interview Preparation](#15-interview-preparation)
16. [Troubleshooting Guide](#16-troubleshooting-guide)

---

## 1. Problem Statement

### The Business Problem

Indian financial institutions operate under layered regulation from three primary bodies:
- **RBI (Reserve Bank of India)** — banking, NBFCs, payments, lending
- **SEBI (Securities and Exchange Board of India)** — securities, mutual funds, investment advisers
- **IRDAI (Insurance Regulatory and Development Authority of India)** — insurance products

At a fintech like Navi, compliance teams, product managers, and customer support reps constantly need to verify regulatory questions such as:

- *"Can an NBFC charge prepayment penalties on floating-rate loans to individual borrowers?"*
- *"What are the KYC requirements for onboarding a minor for a digital savings product?"*
- *"Does SEBI permit robo-advisory services without a registered investment adviser license?"*

Manually searching hundreds of regulatory PDFs is slow and error-prone. General-purpose LLMs like GPT-4 will answer these questions but **hallucinate specific clauses** — which is legally dangerous in regulated finance.

### The Technical Problem

Build a Retrieval-Augmented Generation system that:
1. Answers regulatory questions **grounded in actual regulatory documents**
2. Provides **inline citations** pointing to specific source passages
3. **Refuses to answer** when regulatory information is insufficient
4. Is **rigorously evaluated** across multiple LLMs with measurable quality metrics
5. Handles **multi-hop questions** requiring reasoning across multiple regulations

### Why This Is Hard

- Regulatory text uses specialized vocabulary (CRR, SLR, NBFC-ND-SI, KYC-CDD) that breaks generic embeddings
- Critical answers depend on exact clause numbers and effective dates
- Circulars supersede older circulars — staleness is dangerous
- Users phrase questions in colloquial language but regulations use formal language (vocabulary mismatch)

---

## 2. What This Project Demonstrates

| Skill | How It's Shown |
|---|---|
| Generative AI & Prompt Engineering | Citation-grounded generation prompts, refusal patterns, few-shot agent planning |
| LLM Evaluation | LLM-as-Judge harness scoring faithfulness, relevance, citation accuracy |
| Multi-LLM Benchmarking | Head-to-head comparison of GPT-4o-mini, Claude Haiku, Gemini Flash |
| Python + API Integration | End-to-end pipeline using OpenAI, Anthropic, Google APIs |
| Automation Scripts | Eval runner, benchmark orchestrator, data ingestion pipeline |
| Bias/Error Detection | Hallucination analysis, retrieval failure diagnostics |
| Production Thinking | Docker deployment, FastAPI endpoints, retry logic |
| LLM Internals (Bonus) | Tokenizer analysis on Indian financial vocabulary, embedding collision study |
| Domain Knowledge (Fintech) | Real Indian regulatory corpus across banking, securities, insurance |
| Agentic AI | Multi-hop query decomposition and synthesis |

---

## 3. System Architecture

### High-Level Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                       USER QUERY                             │
└─────────────────────────┬────────────────────────────────────┘
                          │
                          ▼
              ┌──────────────────────┐
              │  Query Complexity    │
              │  Classifier          │
              │  (Simple/Multi-hop)  │
              └──────────┬───────────┘
                         │
             ┌───────────┴───────────┐
             │                       │
        Simple Path              Multi-Hop Path
             │                       │
             │              ┌────────▼────────┐
             │              │  Query Planner  │
             │              │  (decomposes    │
             │              │   into sub-Qs)  │
             │              └────────┬────────┘
             │                       │
             │                       ▼
             │              ┌──────────────┐
             │              │ For each sub-│
             │              │ question:    │
             │              │ run Simple   │
             │              │ Path         │
             │              └──────┬───────┘
             │                     │
             ▼                     ▼
    ┌────────────────────────────────────┐
    │     RETRIEVAL PIPELINE             │
    │                                    │
    │  Query → Preprocess (expand acros) │
    │                │                   │
    │        ┌───────┴───────┐           │
    │        ▼               ▼           │
    │   BM25 Search    Dense Embedding   │
    │   (sparse)       Search (BGE)      │
    │        │               │           │
    │        └───────┬───────┘           │
    │                ▼                   │
    │       Reciprocal Rank Fusion       │
    │                │                   │
    │                ▼                   │
    │       Cross-Encoder Reranker       │
    │       (BGE-reranker-large)         │
    │                │                   │
    │                ▼                   │
    │       Top-5 Passages + Metadata    │
    └────────────────┬───────────────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Generation Prompt    │
         │  with Citations       │
         │  (few-shot examples)  │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  LLM Generation       │
         │  (GPT-4o-mini /       │
         │   Claude Haiku /      │
         │   Gemini Flash)       │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Citation Validator   │
         │  (ensure cited chunks │
         │   actually retrieved) │
         └───────────┬───────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
   Multi-hop: collect       Simple: return
   all sub-answers +             response
   synthesize                    + citations
         │
         ▼
    ┌─────────────────────────────────┐
    │  EVALUATION HARNESS (offline)   │
    │                                 │
    │  • Faithfulness (LLM judge)     │
    │  • Answer relevance (LLM judge) │
    │  • Citation accuracy (rule)     │
    │  • Retrieval Recall@5 (gold)    │
    │  • Hallucination flag (LLM)     │
    └─────────────────────────────────┘
```

### Why Each Component Exists

- **Query Preprocessor** — Expands acronyms (NBFC → Non-Banking Financial Company) so embeddings and BM25 both hit
- **BM25 Sparse Retrieval** — Catches exact regulatory terms (e.g., "Section 45-IA") that embeddings miss
- **Dense Retrieval (BGE)** — Captures semantic similarity for paraphrased queries
- **Reciprocal Rank Fusion** — Combines sparse + dense scores without needing per-method normalization
- **Cross-Encoder Reranker** — Re-scores top-20 candidates using full query-passage attention, much more accurate than bi-encoder similarity
- **Citation Validator** — Catches cases where the LLM fabricates a citation by checking that cited chunk IDs appeared in retrieval results
- **Evaluation Harness** — Distinguishes hobby project from production-grade work

---

## 4. Complete Tech Stack with Versions

Pin these exact versions to avoid dependency hell. These are known-working as of April 2026.

### Core Dependencies (`requirements.txt`)

```
# LLM clients
openai==1.58.1
anthropic==0.42.0
google-generativeai==0.8.3

# RAG frameworks
llama-index==0.12.10
llama-index-vector-stores-chroma==0.4.1
llama-index-embeddings-huggingface==0.5.0

# Vector store
chromadb==0.6.3

# Retrieval
rank-bm25==0.2.2
sentence-transformers==3.3.1

# PDF processing
pymupdf==1.25.1
pymupdf4llm==0.0.17

# API + deployment
fastapi==0.115.6
uvicorn==0.34.0
pydantic==2.10.4

# Demo UI
streamlit==1.41.1

# Evaluation + utilities
pandas==2.2.3
numpy==2.2.1
tqdm==4.67.1
python-dotenv==1.0.1
tiktoken==0.8.0

# Testing
pytest==8.3.4
```

### Why These Specific Choices

| Choice | Why Not the Alternative |
|---|---|
| **LlamaIndex over LangChain** | LlamaIndex has first-class RAG primitives; LangChain is more general-purpose and heavier |
| **ChromaDB over Pinecone** | Free, local, zero setup. Pinecone requires account + API key + latency |
| **BGE embeddings over OpenAI** | BGE-large-en-v1.5 matches OpenAI text-embedding-3-large on MTEB at zero runtime cost |
| **pymupdf4llm over unstructured** | Preserves tables and layout in markdown format, perfect for RAG chunking |
| **FastAPI over Flask** | Async support for concurrent LLM calls, auto OpenAPI docs for interview demos |

---

## 5. Prerequisites and Environment Setup

### System Requirements

- **OS:** Linux, macOS, or Windows with WSL2
- **Python:** 3.11 (not 3.12+ — some dependencies lag)
- **RAM:** 8 GB minimum, 16 GB recommended (embedding models use ~2-3 GB)
- **Disk:** ~5 GB (embeddings + models + vector store)
- **GPU:** Not required. BGE embeddings run fine on CPU for 150 documents.

### API Keys You Need

Sign up and get keys from:
1. **OpenAI** — https://platform.openai.com (add $10 credit)
2. **Anthropic** — https://console.anthropic.com (add $5 credit)
3. **Google AI Studio** — https://aistudio.google.com (free tier is enough for this project)

### One-Time Setup

```bash
# Clone your repo
git clone https://github.com/YOUR_USERNAME/regulatoryrag
cd regulatoryrag

# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create .env file
cat > .env << 'EOF'
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
EOF

# Verify setup
python -c "from openai import OpenAI; from anthropic import Anthropic; import google.generativeai as genai; print('All SDKs imported successfully')"
```

---

## 6. Data Acquisition

### Target: 150 Regulatory Documents

- **60 RBI Master Directions & Circulars** (NBFC regulations, digital lending, KYC, payments)
- **50 SEBI Regulations** (mutual funds, investment advisers, portfolio managers)
- **40 IRDAI Circulars** (insurance products, distribution, grievance redressal)

### Primary Sources (all public)

**RBI Master Circulars:**
- https://www.rbi.org.in/Scripts/BS_ViewMasCirculardetails.aspx
- https://www.rbi.org.in/Scripts/NotificationUser.aspx

Priority documents to include:
- Master Direction – Reserve Bank of India (Digital Lending) Directions, 2025
- Master Direction – NBFC – Scale Based Regulation
- Master Direction on KYC (latest amendment)
- Master Direction on Credit Card and Debit Card Issuance
- Payment Aggregator and Payment Gateway guidelines

**SEBI Regulations:**
- https://www.sebi.gov.in/legal/regulations
- https://www.sebi.gov.in/legal/circulars

Priority documents:
- SEBI (Mutual Funds) Regulations, 1996 (with amendments)
- SEBI (Investment Advisers) Regulations, 2013
- SEBI (Portfolio Managers) Regulations, 2020
- SEBI Master Circular on Mutual Funds

**IRDAI Circulars:**
- https://irdai.gov.in/circulars
- https://irdai.gov.in/acts

Priority documents:
- IRDAI (Insurance Products) Regulations, 2024
- IRDAI Master Circular on Health Insurance Products
- Guidelines on Insurance e-Commerce

### Data Acquisition Script

Create `scripts/download_regulations.py`:

```python
"""
Downloads regulatory PDFs from RBI, SEBI, IRDAI.
Manual URL list is used because official sites have anti-scraping measures
and URLs are stable enough to maintain manually.
"""
import os
import requests
from pathlib import Path
from tqdm import tqdm
import time

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Maintain this list manually - official sites don't reliably support crawling
REGULATORY_DOCS = [
    # RBI
    {
        "regulator": "RBI",
        "title": "Master_Direction_Digital_Lending_2025",
        "url": "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/XXX.PDF",  # Replace with actual
        "category": "lending"
    },
    # ... add 150 entries here manually over Week 1
]

def download_pdf(doc_info, max_retries=3):
    regulator_dir = DATA_DIR / doc_info["regulator"]
    regulator_dir.mkdir(exist_ok=True)
    
    filename = f"{doc_info['title']}.pdf"
    filepath = regulator_dir / filename
    
    if filepath.exists():
        return filepath
    
    for attempt in range(max_retries):
        try:
            response = requests.get(
                doc_info["url"],
                headers={"User-Agent": "Mozilla/5.0 (research/educational)"},
                timeout=60
            )
            response.raise_for_status()
            filepath.write_bytes(response.content)
            time.sleep(2)  # Be polite to regulatory servers
            return filepath
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Failed to download {filename}: {e}")
                return None
            time.sleep(5 * (attempt + 1))

if __name__ == "__main__":
    for doc in tqdm(REGULATORY_DOCS, desc="Downloading"):
        download_pdf(doc)
```

### Manual Curation Tip

If automated downloading fails for some PDFs, **manually download 150 PDFs in Week 1**. This is tedious but gives you full control over the corpus quality. Document your selection criteria in the README — interviewers appreciate thoughtful curation.

---

## 7. Repository Structure

```
regulatoryrag/
├── README.md                          # This file
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
│
├── data/
│   ├── raw/                           # Downloaded PDFs
│   │   ├── RBI/
│   │   ├── SEBI/
│   │   └── IRDAI/
│   ├── processed/                     # Parsed + chunked JSON
│   └── eval/
│       ├── gold_questions.json        # 50 hand-labeled Q&A pairs
│       └── tokenizer_analysis.json    # LLM internals study output
│
├── src/
│   ├── __init__.py
│   ├── config.py                      # Central config (paths, models, thresholds)
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_parser.py              # PDF → markdown with metadata
│   │   ├── chunker.py                 # Smart chunking (semantic + fixed)
│   │   └── indexer.py                 # Build Chroma index + BM25 index
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── preprocessor.py            # Acronym expansion, query rewriting
│   │   ├── dense.py                   # BGE embedding search
│   │   ├── sparse.py                  # BM25 search
│   │   ├── hybrid.py                  # RRF fusion
│   │   └── reranker.py                # Cross-encoder reranking
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── prompts.py                 # All prompt templates
│   │   ├── llm_clients.py             # Unified interface for OpenAI/Claude/Gemini
│   │   ├── citation_validator.py      # Ensure citations are valid
│   │   └── generator.py               # Main generation orchestration
│   │
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── classifier.py              # Simple vs multi-hop classifier
│   │   ├── planner.py                 # Decompose complex queries
│   │   └── synthesizer.py             # Combine sub-answers
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                 # Recall@k, MRR, citation accuracy
│   │   ├── llm_judge.py               # Faithfulness/relevance judging
│   │   ├── runner.py                  # End-to-end eval orchestration
│   │   └── internals.py               # Tokenizer + embedding analysis
│   │
│   └── api/
│       ├── __init__.py
│       └── main.py                    # FastAPI server
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_retrieval_experiments.ipynb
│   ├── 03_tokenizer_analysis.ipynb
│   └── 04_results_visualization.ipynb
│
├── scripts/
│   ├── download_regulations.py
│   ├── build_index.py
│   ├── run_eval.py
│   └── generate_report.py
│
├── streamlit_app/
│   └── app.py                         # Demo UI
│
├── tests/
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   └── test_citation_validator.py
│
└── results/
    ├── benchmark_report.md            # Final metrics writeup
    └── failure_analysis.md            # Qualitative analysis
```

---

## 8. Implementation Guide - Week by Week

### Week 1: Data + Baseline RAG

**Goal:** A working end-to-end RAG system on 30 documents. Vanilla dense retrieval, no bells.

#### Day 1-2: Data Collection

- Manually download ~30 priority PDFs (you'll add the rest in Week 5)
- Organize into `data/raw/{RBI,SEBI,IRDAI}/`
- Create `docs_metadata.csv` with columns: `filename`, `regulator`, `title`, `effective_date`, `category`, `url`

#### Day 3: PDF Parsing

Create `src/ingestion/pdf_parser.py`:

```python
"""
Parse PDFs to markdown with page-level metadata.
Uses pymupdf4llm for table-aware extraction.
"""
import pymupdf4llm
from pathlib import Path
from dataclasses import dataclass, asdict
import json
from typing import List

@dataclass
class ParsedDocument:
    doc_id: str
    regulator: str
    title: str
    full_text: str
    pages: List[dict]  # [{page_num, text}]
    metadata: dict
    
def parse_pdf(pdf_path: Path, metadata: dict) -> ParsedDocument:
    # pymupdf4llm.to_markdown preserves tables and structure
    md_text = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    
    pages = []
    if isinstance(md_text, list):
        for page_data in md_text:
            pages.append({
                "page_num": page_data.get("metadata", {}).get("page", 0),
                "text": page_data.get("text", "")
            })
        full_text = "\n\n".join(p["text"] for p in pages)
    else:
        full_text = md_text
        pages = [{"page_num": 0, "text": md_text}]
    
    return ParsedDocument(
        doc_id=pdf_path.stem,
        regulator=metadata["regulator"],
        title=metadata["title"],
        full_text=full_text,
        pages=pages,
        metadata=metadata
    )

def parse_all_pdfs(raw_dir: Path, metadata_csv: Path, output_dir: Path):
    import pandas as pd
    metadata_df = pd.read_csv(metadata_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for _, row in metadata_df.iterrows():
        pdf_path = raw_dir / row["regulator"] / row["filename"]
        if not pdf_path.exists():
            continue
        
        doc = parse_pdf(pdf_path, row.to_dict())
        
        output_path = output_dir / f"{doc.doc_id}.json"
        with open(output_path, "w") as f:
            json.dump(asdict(doc), f, indent=2)
```

#### Day 4: Chunking

Create `src/ingestion/chunker.py`:

```python
"""
Semantic + fixed-window hybrid chunking.
Target chunk size: 512 tokens, overlap: 50 tokens.
"""
import tiktoken
from dataclasses import dataclass
from typing import List
import re

ENCODING = tiktoken.get_encoding("cl100k_base")

@dataclass
class Chunk:
    chunk_id: str       # e.g., "RBI_DL2025_001"
    doc_id: str
    text: str
    page_num: int
    token_count: int
    metadata: dict      # regulator, title, category, etc.

def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))

def split_on_structure(text: str) -> List[str]:
    """Split on section headers first, then paragraphs."""
    # Match patterns like "1. ", "(a)", "Section 3.2", "Chapter IV"
    section_pattern = r'(?=\n\s*(?:\d+\.|\([a-z]\)|Section\s+\d+|Chapter\s+[IVX]+))'
    sections = re.split(section_pattern, text)
    return [s.strip() for s in sections if s.strip()]

def chunk_document(doc: dict, chunk_size: int = 512, overlap: int = 50) -> List[Chunk]:
    chunks = []
    chunk_idx = 0
    
    for page in doc["pages"]:
        page_text = page["text"]
        page_num = page["page_num"]
        
        sections = split_on_structure(page_text)
        
        buffer = ""
        for section in sections:
            combined = (buffer + "\n\n" + section).strip()
            combined_tokens = count_tokens(combined)
            
            if combined_tokens <= chunk_size:
                buffer = combined
            else:
                if buffer:
                    chunks.append(Chunk(
                        chunk_id=f"{doc['doc_id']}_{chunk_idx:04d}",
                        doc_id=doc["doc_id"],
                        text=buffer,
                        page_num=page_num,
                        token_count=count_tokens(buffer),
                        metadata=doc["metadata"]
                    ))
                    chunk_idx += 1
                
                # Handle over-sized single section
                if count_tokens(section) > chunk_size:
                    tokens = ENCODING.encode(section)
                    for i in range(0, len(tokens), chunk_size - overlap):
                        chunk_tokens = tokens[i:i + chunk_size]
                        chunk_text = ENCODING.decode(chunk_tokens)
                        chunks.append(Chunk(
                            chunk_id=f"{doc['doc_id']}_{chunk_idx:04d}",
                            doc_id=doc["doc_id"],
                            text=chunk_text,
                            page_num=page_num,
                            token_count=len(chunk_tokens),
                            metadata=doc["metadata"]
                        ))
                        chunk_idx += 1
                    buffer = ""
                else:
                    buffer = section
        
        if buffer:
            chunks.append(Chunk(
                chunk_id=f"{doc['doc_id']}_{chunk_idx:04d}",
                doc_id=doc["doc_id"],
                text=buffer,
                page_num=page_num,
                token_count=count_tokens(buffer),
                metadata=doc["metadata"]
            ))
            chunk_idx += 1
    
    return chunks
```

#### Day 5: Indexing

Create `src/ingestion/indexer.py`:

```python
"""
Build ChromaDB vector index + BM25 sparse index.
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import pickle
import json
from pathlib import Path
from tqdm import tqdm

class Indexer:
    def __init__(self, persist_dir: str = "data/indices"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        # Dense embedder
        print("Loading embedding model (first run downloads ~1.3GB)...")
        self.embedder = SentenceTransformer("BAAI/bge-large-en-v1.5")
        
        # Chroma client
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.persist_dir / "chroma"),
            settings=Settings(anonymized_telemetry=False)
        )
        
    def build_dense_index(self, chunks: list, collection_name: str = "regulations"):
        # Delete if exists for clean rebuild
        try:
            self.chroma_client.delete_collection(collection_name)
        except Exception:
            pass
        
        collection = self.chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        batch_size = 32
        for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
            batch = chunks[i:i + batch_size]
            # BGE models need the "query: " prefix only at query time, not index time
            embeddings = self.embedder.encode(
                [c.text for c in batch],
                normalize_embeddings=True,
                show_progress_bar=False
            ).tolist()
            
            collection.add(
                ids=[c.chunk_id for c in batch],
                embeddings=embeddings,
                documents=[c.text for c in batch],
                metadatas=[{
                    "doc_id": c.doc_id,
                    "page_num": c.page_num,
                    "regulator": c.metadata.get("regulator", ""),
                    "title": c.metadata.get("title", ""),
                    "category": c.metadata.get("category", "")
                } for c in batch]
            )
        
        print(f"Indexed {len(chunks)} chunks in dense store")
    
    def build_sparse_index(self, chunks: list):
        # Simple whitespace + lowercasing tokenization
        tokenized = [c.text.lower().split() for c in chunks]
        bm25 = BM25Okapi(tokenized)
        
        bm25_data = {
            "bm25": bm25,
            "chunks": [{"chunk_id": c.chunk_id, "text": c.text, "metadata": {
                "doc_id": c.doc_id, "page_num": c.page_num,
                "regulator": c.metadata.get("regulator", ""),
                "title": c.metadata.get("title", "")
            }} for c in chunks]
        }
        
        with open(self.persist_dir / "bm25.pkl", "wb") as f:
            pickle.dump(bm25_data, f)
        
        print(f"Indexed {len(chunks)} chunks in sparse store")
```

#### Day 6: Baseline Retrieval + Generation

Create `src/generation/generator.py` (baseline version):

```python
"""
Baseline: dense retrieval + GPT-4o-mini generation.
"""
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import chromadb
import os
from dotenv import load_dotenv

load_dotenv()

class BaselineRAG:
    def __init__(self, persist_dir: str = "data/indices"):
        self.embedder = SentenceTransformer("BAAI/bge-large-en-v1.5")
        self.chroma = chromadb.PersistentClient(path=f"{persist_dir}/chroma")
        self.collection = self.chroma.get_collection("regulations")
        self.client = OpenAI()
    
    def retrieve(self, query: str, k: int = 5):
        # BGE uses "query: " prefix at query time
        query_emb = self.embedder.encode(
            f"query: {query}",
            normalize_embeddings=True
        ).tolist()
        
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=k
        )
        
        return [
            {
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]  # convert distance to similarity
            }
            for i in range(len(results["ids"][0]))
        ]
    
    def generate(self, query: str, k: int = 5) -> dict:
        passages = self.retrieve(query, k)
        
        context = "\n\n".join([
            f"[{i+1}] {p['metadata']['title']} (p.{p['metadata']['page_num']}):\n{p['text']}"
            for i, p in enumerate(passages)
        ])
        
        prompt = f"""You are a regulatory compliance assistant for Indian financial services.
Answer the question using ONLY the provided regulatory passages.
If the passages don't contain enough information, say so.

Context:
{context}

Question: {query}

Answer:"""
        
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        
        return {
            "answer": response.choices[0].message.content,
            "passages": passages,
            "query": query
        }
```

#### Day 7: Sanity Test

Run 10 manual queries. Don't measure metrics yet — just confirm the pipeline works end to end.

**Week 1 Deliverable:** `python scripts/query.py "Can NBFCs charge prepayment penalty?"` returns an answer.

---

### Week 2: Retrieval Improvements

**Goal:** Hybrid retrieval + reranker. Should measurably beat baseline on recall.

#### Day 1: BM25 Retriever

Create `src/retrieval/sparse.py`:

```python
import pickle
from pathlib import Path

class BM25Retriever:
    def __init__(self, index_path: str = "data/indices/bm25.pkl"):
        with open(index_path, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.chunks = data["chunks"]
    
    def retrieve(self, query: str, k: int = 20):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        top_k_indices = scores.argsort()[::-1][:k]
        
        return [
            {
                "chunk_id": self.chunks[i]["chunk_id"],
                "text": self.chunks[i]["text"],
                "metadata": self.chunks[i]["metadata"],
                "score": float(scores[i])
            }
            for i in top_k_indices if scores[i] > 0
        ]
```

#### Day 2: Reciprocal Rank Fusion

Create `src/retrieval/hybrid.py`:

```python
"""
Reciprocal Rank Fusion combines rankings from sparse and dense retrieval
without needing to normalize scores across different scales.

RRF formula: score(d) = sum over rankers r of: 1 / (k + rank_r(d))
Default k=60 from the original paper.
"""
from collections import defaultdict

class HybridRetriever:
    def __init__(self, dense_retriever, sparse_retriever, k_rrf: int = 60):
        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.k_rrf = k_rrf
    
    def retrieve(self, query: str, top_k_dense: int = 20, top_k_sparse: int = 20, final_k: int = 20):
        dense_results = self.dense.retrieve(query, top_k_dense)
        sparse_results = self.sparse.retrieve(query, top_k_sparse)
        
        # Score each chunk by RRF
        fused_scores = defaultdict(float)
        chunk_data = {}
        
        for rank, result in enumerate(dense_results):
            fused_scores[result["chunk_id"]] += 1.0 / (self.k_rrf + rank)
            chunk_data[result["chunk_id"]] = result
        
        for rank, result in enumerate(sparse_results):
            fused_scores[result["chunk_id"]] += 1.0 / (self.k_rrf + rank)
            if result["chunk_id"] not in chunk_data:
                chunk_data[result["chunk_id"]] = result
        
        # Sort by fused score
        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [
            {**chunk_data[cid], "rrf_score": score}
            for cid, score in ranked[:final_k]
        ]
```

#### Day 3: Cross-Encoder Reranker

Create `src/retrieval/reranker.py`:

```python
"""
Cross-encoder reranker using BGE-reranker-large.
Much more accurate than bi-encoder similarity but slower (~200ms for 20 candidates on CPU).
"""
from sentence_transformers import CrossEncoder
from typing import List

class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-large"):
        print(f"Loading reranker: {model_name}")
        self.model = CrossEncoder(model_name)
    
    def rerank(self, query: str, candidates: List[dict], top_k: int = 5) -> List[dict]:
        if not candidates:
            return []
        
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        
        reranked = [
            {**c, "rerank_score": float(s)}
            for c, s in zip(candidates, scores)
        ]
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        return reranked[:top_k]
```

#### Day 4: Query Preprocessor

Create `src/retrieval/preprocessor.py`:

```python
"""
Expand Indian financial regulatory acronyms before retrieval.
Helps both BM25 (exact match) and dense (semantic match).
"""

ACRONYM_MAP = {
    "NBFC": "Non-Banking Financial Company",
    "NBFC-ND-SI": "Non-Banking Financial Company - Non-Deposit taking - Systemically Important",
    "CRR": "Cash Reserve Ratio",
    "SLR": "Statutory Liquidity Ratio",
    "KYC": "Know Your Customer",
    "CDD": "Customer Due Diligence",
    "AML": "Anti-Money Laundering",
    "PMLA": "Prevention of Money Laundering Act",
    "RBI": "Reserve Bank of India",
    "SEBI": "Securities and Exchange Board of India",
    "IRDAI": "Insurance Regulatory and Development Authority of India",
    "IRDA": "Insurance Regulatory and Development Authority",
    "UPI": "Unified Payments Interface",
    "IMPS": "Immediate Payment Service",
    "NEFT": "National Electronic Funds Transfer",
    "RTGS": "Real Time Gross Settlement",
    "MF": "Mutual Fund",
    "AMC": "Asset Management Company",
    "AIF": "Alternative Investment Fund",
    "PMS": "Portfolio Management Services",
    "IA": "Investment Adviser",
    "RIA": "Registered Investment Adviser",
    "FPI": "Foreign Portfolio Investor",
    "FII": "Foreign Institutional Investor",
    "ECB": "External Commercial Borrowing",
    "FEMA": "Foreign Exchange Management Act",
    "PA": "Payment Aggregator",
    "PG": "Payment Gateway",
    "BNPL": "Buy Now Pay Later",
    "LAP": "Loan Against Property",
    "EMI": "Equated Monthly Installment",
    "NPA": "Non-Performing Asset",
    "CIC": "Credit Information Company",
    "DSA": "Direct Selling Agent",
    "IPO": "Initial Public Offering",
    "FPO": "Follow-on Public Offering",
    "QIB": "Qualified Institutional Buyer",
    "HUF": "Hindu Undivided Family",
    "NRI": "Non-Resident Indian",
    "PIO": "Person of Indian Origin",
    "OCI": "Overseas Citizen of India",
}

def expand_acronyms(query: str) -> str:
    """Append expansions of any acronyms found. Keeps original for BM25 exact match."""
    import re
    words = re.findall(r'\b[A-Z]{2,}(?:-[A-Z0-9-]+)?\b', query)
    
    expansions = []
    for word in words:
        if word in ACRONYM_MAP:
            expansions.append(ACRONYM_MAP[word])
    
    if expansions:
        return f"{query} ({', '.join(expansions)})"
    return query
```

#### Day 5-6: Retrieval Eval Setup

Hand-label 50 eval questions. Create `data/eval/gold_questions.json`:

```json
[
  {
    "id": "Q001",
    "question": "What is the maximum interest rate an NBFC can charge on microfinance loans?",
    "gold_answer_summary": "RBI's scale-based regulation caps interest rates based on cost of funds plus a margin; specific caps vary by lender size and loan type.",
    "gold_source_chunks": ["NBFC_SBR_0023", "NBFC_SBR_0024"],
    "difficulty": "simple",
    "category": "lending"
  },
  {
    "id": "Q002",
    "question": "Can an NBFC launch a BNPL product targeted at college students without income verification, and what KYC obligations apply?",
    "gold_answer_summary": "Requires full KYC per Master Direction on KYC; BNPL products fall under digital lending guidelines; additional consent requirements for under-21 borrowers.",
    "gold_source_chunks": ["RBI_KYC_0045", "RBI_DL_0012", "RBI_DL_0031"],
    "difficulty": "multi_hop",
    "category": "lending"
  }
  // ... 48 more
]
```

**How to build this:**
1. Sample 50 queries covering all 3 regulators
2. Mix simple (single-doc) and multi-hop (requires 2-3 docs)
3. For each query, manually retrieve the correct chunks from your index
4. Write a gold answer summary

This is tedious (~4-6 hours) but non-negotiable. Without this, you have no eval.

#### Day 7: Retrieval Metrics

Create `src/evaluation/metrics.py`:

```python
from typing import List, Dict
import numpy as np

def recall_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    retrieved_top_k = set(retrieved_ids[:k])
    gold_set = set(gold_ids)
    return len(retrieved_top_k & gold_set) / len(gold_set)

def mean_reciprocal_rank(retrieved_ids: List[str], gold_ids: List[str]) -> float:
    gold_set = set(gold_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_set:
            return 1.0 / rank
    return 0.0

def ndcg_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    gold_set = set(gold_ids)
    dcg = 0.0
    for rank, rid in enumerate(retrieved_ids[:k]):
        if rid in gold_set:
            dcg += 1.0 / np.log2(rank + 2)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(gold_ids), k)))
    return dcg / idcg if idcg > 0 else 0.0
```

**Week 2 Deliverable:** Benchmark table showing Recall@5 improvement:

| Method | Recall@5 | MRR | Avg Latency |
|---|---|---|---|
| Dense only | 0.62 | 0.47 | 180ms |
| BM25 only | 0.58 | 0.41 | 15ms |
| Hybrid (RRF) | 0.79 | 0.61 | 195ms |
| Hybrid + Rerank | 0.89 | 0.74 | 450ms |

---

### Week 3: Citation Grounding + Refusal

**Goal:** Every answer has inline citations; system refuses when context is weak.

#### Day 1-2: Citation Prompt

Create `src/generation/prompts.py`:

```python
GENERATION_SYSTEM_PROMPT = """You are a regulatory compliance assistant specializing in Indian financial services regulations (RBI, SEBI, IRDAI).

Your responsibilities:
1. Answer questions using ONLY the provided regulatory passages
2. Cite sources using the format [Source N] where N is the passage number
3. Every factual claim MUST have a citation
4. If passages are insufficient, respond: "The provided regulations do not contain sufficient information to answer this question definitively. You may need to consult: [list potentially relevant topics]."
5. Do NOT use general knowledge beyond the passages
6. Preserve exact regulatory terminology and clause numbers when citing

Output format:
- Answer in clear, structured prose
- Each claim followed by [Source N]
- End with: "Sources consulted: [list of source numbers used]"
"""

GENERATION_USER_PROMPT_TEMPLATE = """Question: {question}

Regulatory Passages:
{context}

Provide a clear, cited answer. Remember: every claim needs [Source N] citation."""

FEW_SHOT_EXAMPLES = [
    {
        "question": "What is the minimum net owned fund requirement for an NBFC?",
        "context": """[Source 1] Master Direction on NBFC Scale Based Regulation, Section 3.1:
"The minimum Net Owned Fund (NOF) requirement for Non-Banking Financial Companies is Rs. 10 crore. This applies to all NBFCs registered with the Reserve Bank of India."

[Source 2] Master Direction on NBFC Scale Based Regulation, Section 3.2:
"Existing NBFCs with NOF below Rs. 10 crore must achieve the minimum threshold by March 31, 2027."
""",
        "answer": """The minimum Net Owned Fund (NOF) requirement for NBFCs is Rs. 10 crore, applicable to all NBFCs registered with the RBI [Source 1]. Existing NBFCs below this threshold have been given a transition period to comply by March 31, 2027 [Source 2].

Sources consulted: [1, 2]"""
    }
]
```

#### Day 3: Citation Validator

Create `src/generation/citation_validator.py`:

```python
import re
from typing import Dict, List, Tuple

class CitationValidator:
    def extract_citations(self, answer: str) -> List[int]:
        """Find all [Source N] citations in the answer."""
        pattern = r'\[Source\s+(\d+)\]'
        matches = re.findall(pattern, answer, re.IGNORECASE)
        return [int(m) for m in matches]
    
    def validate(self, answer: str, num_passages: int) -> Dict:
        """
        Checks:
        1. Are all cited source numbers within valid range?
        2. How many unique sources cited?
        3. Does answer have at least one citation (unless refusal)?
        """
        citations = self.extract_citations(answer)
        
        invalid_citations = [c for c in citations if c < 1 or c > num_passages]
        unique_citations = set(citations)
        
        is_refusal = "do not contain sufficient information" in answer.lower()
        
        has_citations = len(citations) > 0
        
        return {
            "total_citations": len(citations),
            "unique_citations": len(unique_citations),
            "invalid_citations": invalid_citations,
            "all_valid": len(invalid_citations) == 0,
            "is_refusal": is_refusal,
            "has_citations_or_refusal": has_citations or is_refusal,
            "citation_density": len(citations) / max(len(answer.split('.')), 1)
        }
```

#### Day 4-5: Unified LLM Client

Create `src/generation/llm_clients.py`:

```python
"""
Unified interface for OpenAI, Anthropic, Google.
Same method signature across providers so eval can swap them easily.
"""
from openai import OpenAI
from anthropic import Anthropic
import google.generativeai as genai
import os
from dotenv import load_dotenv
import time

load_dotenv()

class LLMClient:
    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model
        
        if provider == "openai":
            self.client = OpenAI()
        elif provider == "anthropic":
            self.client = Anthropic()
        elif provider == "google":
            genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
            self.client = genai.GenerativeModel(model)
    
    def generate(self, system: str, user: str, temperature: float = 0, max_tokens: int = 1500) -> dict:
        start = time.time()
        
        if self.provider == "openai":
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            text = resp.choices[0].message.content
            input_tokens = resp.usage.prompt_tokens
            output_tokens = resp.usage.completion_tokens
        
        elif self.provider == "anthropic":
            resp = self.client.messages.create(
                model=self.model,
                system=system,
                messages=[{"role": "user", "content": user}],
                max_tokens=max_tokens,
                temperature=temperature
            )
            text = resp.content[0].text
            input_tokens = resp.usage.input_tokens
            output_tokens = resp.usage.output_tokens
        
        elif self.provider == "google":
            full_prompt = f"{system}\n\n{user}"
            resp = self.client.generate_content(
                full_prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens
                }
            )
            text = resp.text
            input_tokens = resp.usage_metadata.prompt_token_count
            output_tokens = resp.usage_metadata.candidates_token_count
        
        latency_ms = (time.time() - start) * 1000
        
        return {
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
            "provider": self.provider,
            "model": self.model
        }

# Pricing in USD per 1M tokens as of April 2026 - verify these before using for cost calcs
MODEL_PRICING = {
    "gpt-4o-mini":              {"input": 0.15, "output": 0.60},
    "claude-haiku-4-5":         {"input": 1.00, "output": 5.00},
    "gemini-1.5-flash":         {"input": 0.075, "output": 0.30},
}

def estimate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    pricing = MODEL_PRICING.get(model)
    if not pricing:
        return 0.0
    return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000
```

#### Day 6-7: End-to-End Integration

Tie retrieval + generation + validation together. Run 10 manual queries, confirm citations work.

**Week 3 Deliverable:** Every answer cites sources; refusal works on out-of-scope questions.

---

### Week 4: LLM-as-Judge Evaluation Harness

**This is the week that distinguishes your project.** Invest here.

#### Day 1-2: Judge Prompts

Create `src/evaluation/llm_judge.py`:

```python
"""
LLM-as-Judge evaluators for:
1. Faithfulness: does the answer match the retrieved context?
2. Answer relevance: does it actually address the question?
3. Hallucination flag: any unsupported claims?

Uses a stronger model (GPT-4o or Claude Sonnet) to judge outputs
from cheaper generation models.
"""
import json
from src.generation.llm_clients import LLMClient

FAITHFULNESS_PROMPT = """You are evaluating whether an AI-generated answer is faithful to source passages.

Definition: An answer is FAITHFUL if every factual claim in it can be directly supported by the provided passages. Claims that generalize beyond, contradict, or are not present in the passages are UNFAITHFUL.

Score from 1 to 5:
5 = All claims are directly supported by passages
4 = Almost all claims supported; 1 minor unsupported detail
3 = Most claims supported; some unsupported but not contradictory
2 = Significant unsupported claims or mild contradictions with passages
1 = Major contradictions or fabrications

Output JSON only:
{{"score": <1-5>, "reasoning": "<brief>", "unsupported_claims": ["<claim1>", ...]}}

Question: {question}

Passages:
{passages}

Answer:
{answer}

JSON evaluation:"""

RELEVANCE_PROMPT = """Evaluate whether the answer directly addresses the question.

Score from 1 to 5:
5 = Directly answers the specific question asked
4 = Answers the question with minor digression
3 = Addresses the topic but not the specific question
2 = Loosely related; misses the core of the question
1 = Does not address the question

Output JSON only:
{{"score": <1-5>, "reasoning": "<brief>"}}

Question: {question}

Answer:
{answer}

JSON evaluation:"""

HALLUCINATION_PROMPT = """Identify any hallucinated content in the answer. A hallucination is a specific factual claim (number, date, clause, name, percentage) that is NOT present in the provided passages.

Output JSON only:
{{"has_hallucination": <true|false>, "hallucinated_claims": ["<claim>", ...], "severity": "<none|minor|major>"}}

Passages:
{passages}

Answer:
{answer}

JSON evaluation:"""


class LLMJudge:
    def __init__(self, judge_model: str = "gpt-4o"):
        # Use a strong judge model for reliable scoring
        self.judge = LLMClient(provider="openai", model=judge_model)
    
    def _parse_json(self, text: str) -> dict:
        # Handle markdown-wrapped JSON
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Fallback: try to find JSON in response
            import re
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                return json.loads(match.group())
            return {"score": 0, "reasoning": "parse_error"}
    
    def score_faithfulness(self, question: str, passages: str, answer: str) -> dict:
        prompt = FAITHFULNESS_PROMPT.format(
            question=question, passages=passages, answer=answer
        )
        resp = self.judge.generate(system="You are a rigorous evaluator. Output JSON only.", user=prompt)
        return self._parse_json(resp["text"])
    
    def score_relevance(self, question: str, answer: str) -> dict:
        prompt = RELEVANCE_PROMPT.format(question=question, answer=answer)
        resp = self.judge.generate(system="You are a rigorous evaluator. Output JSON only.", user=prompt)
        return self._parse_json(resp["text"])
    
    def detect_hallucination(self, passages: str, answer: str) -> dict:
        prompt = HALLUCINATION_PROMPT.format(passages=passages, answer=answer)
        resp = self.judge.generate(system="You are a rigorous evaluator. Output JSON only.", user=prompt)
        return self._parse_json(resp["text"])
```

#### Day 3-4: Eval Runner

Create `src/evaluation/runner.py`:

```python
"""
End-to-end evaluation runner.
Reads gold questions, runs RAG pipeline, scores with LLM judge, saves results.
"""
import json
from pathlib import Path
from tqdm import tqdm
from src.evaluation.metrics import recall_at_k, mean_reciprocal_rank
from src.evaluation.llm_judge import LLMJudge
from src.generation.citation_validator import CitationValidator

def run_evaluation(
    rag_pipeline,              # any object with .query(question) -> {answer, passages}
    gold_questions_path: str,
    output_path: str,
    generation_model_name: str = "gpt-4o-mini"
):
    with open(gold_questions_path) as f:
        gold_questions = json.load(f)
    
    judge = LLMJudge(judge_model="gpt-4o")
    validator = CitationValidator()
    
    results = []
    
    for q in tqdm(gold_questions, desc=f"Evaluating {generation_model_name}"):
        try:
            # Run RAG
            output = rag_pipeline.query(q["question"])
            answer = output["answer"]
            passages = output["passages"]
            
            # Retrieval metrics
            retrieved_ids = [p["chunk_id"] for p in passages]
            gold_ids = q["gold_source_chunks"]
            
            r_at_5 = recall_at_k(retrieved_ids, gold_ids, 5)
            r_at_10 = recall_at_k(retrieved_ids, gold_ids, 10)
            mrr = mean_reciprocal_rank(retrieved_ids, gold_ids)
            
            # Citation validation
            passages_text = "\n\n".join([
                f"[Source {i+1}] {p['text']}" for i, p in enumerate(passages)
            ])
            cite_val = validator.validate(answer, len(passages))
            
            # LLM-as-Judge scores
            faith = judge.score_faithfulness(q["question"], passages_text, answer)
            rel = judge.score_relevance(q["question"], answer)
            halluc = judge.detect_hallucination(passages_text, answer)
            
            results.append({
                "question_id": q["id"],
                "question": q["question"],
                "difficulty": q["difficulty"],
                "answer": answer,
                "retrieval": {
                    "recall_at_5": r_at_5,
                    "recall_at_10": r_at_10,
                    "mrr": mrr,
                    "retrieved_ids": retrieved_ids,
                    "gold_ids": gold_ids
                },
                "citation": cite_val,
                "faithfulness": faith,
                "relevance": rel,
                "hallucination": halluc,
                "generation_model": generation_model_name,
                "latency_ms": output.get("latency_ms"),
                "cost_usd": output.get("cost_usd", 0)
            })
        except Exception as e:
            print(f"Error on {q['id']}: {e}")
            results.append({"question_id": q["id"], "error": str(e)})
    
    # Save raw results
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    return results


def compute_aggregate_metrics(results: list) -> dict:
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {}
    
    return {
        "n_questions": len(valid),
        "avg_recall_at_5": sum(r["retrieval"]["recall_at_5"] for r in valid) / len(valid),
        "avg_recall_at_10": sum(r["retrieval"]["recall_at_10"] for r in valid) / len(valid),
        "avg_mrr": sum(r["retrieval"]["mrr"] for r in valid) / len(valid),
        "avg_faithfulness": sum(r["faithfulness"].get("score", 0) for r in valid) / len(valid),
        "avg_relevance": sum(r["relevance"].get("score", 0) for r in valid) / len(valid),
        "hallucination_rate": sum(1 for r in valid if r["hallucination"].get("has_hallucination", False)) / len(valid),
        "citation_validity_rate": sum(1 for r in valid if r["citation"]["all_valid"]) / len(valid),
        "refusal_rate": sum(1 for r in valid if r["citation"]["is_refusal"]) / len(valid),
        "avg_latency_ms": sum(r.get("latency_ms", 0) for r in valid) / len(valid),
        "total_cost_usd": sum(r.get("cost_usd", 0) for r in valid)
    }
```

#### Day 5-7: Run Ablation Study

Run the full eval for each configuration:

1. Baseline (dense only)
2. Hybrid retrieval
3. Hybrid + reranker
4. Hybrid + reranker + citation grounding

Produce the ablation table.

**Week 4 Deliverable:** Full eval results JSON + ablation table.

---

### Week 5: Multi-LLM Benchmark + LLM Internals Analysis

#### Day 1-3: Cross-Model Benchmark

Run the best configuration across all 3 LLMs. Produce:

| Model | Faithfulness | Relevance | Halluc Rate | Citation Valid | Latency (ms) | Cost/1K queries |
|---|---|---|---|---|---|---|
| GPT-4o-mini | 4.2 | 4.5 | 8% | 94% | 1,400 | $0.85 |
| Claude Haiku | 4.4 | 4.5 | 5% | 96% | 1,200 | $2.20 |
| Gemini Flash | 4.0 | 4.2 | 12% | 89% | 900 | $0.45 |

Analyze trade-offs. This is your "multi-LLM evaluation" artifact.

#### Day 4-5: Tokenizer Analysis (the Bonus)

Create `src/evaluation/internals.py`:

```python
"""
LLM internals analysis: how do different tokenizers handle Indian financial vocabulary?
"""
import tiktoken
from transformers import AutoTokenizer
import json

FINANCIAL_TERMS = [
    "NBFC", "NBFC-ND-SI", "CRR", "SLR", "KYC",
    "₹1,00,000", "₹10 crore", "₹1.5 lakh",
    "Aadhaar", "PAN", "UPI", "IMPS",
    "SEBI", "IRDAI", "RBI",
    "pratyabhuti",  # Hindi term sometimes in regulations
    "Reserve Bank of India", "Non-Banking Financial Company",
]

def analyze_tokenizers():
    tokenizers = {
        "gpt-4o (cl100k)": tiktoken.encoding_for_model("gpt-4o"),
        "Claude (via approx)": tiktoken.encoding_for_model("gpt-4"),  # approx - exact Claude tokenizer not public
        "Llama-3": AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B", trust_remote_code=True),
        "BGE-large": AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5"),
    }
    
    results = {}
    for name, tok in tokenizers.items():
        results[name] = {}
        for term in FINANCIAL_TERMS:
            try:
                if hasattr(tok, "encode") and "tiktoken" in type(tok).__module__:
                    tokens = tok.encode(term)
                    decoded = [tok.decode([t]) for t in tokens]
                else:
                    tokens = tok.encode(term, add_special_tokens=False)
                    decoded = [tok.decode([t]) for t in tokens]
                
                results[name][term] = {
                    "token_count": len(tokens),
                    "tokens": decoded
                }
            except Exception as e:
                results[name][term] = {"error": str(e)}
    
    return results


def analyze_embedding_collisions(embedder, chunks: list, top_k: int = 10):
    """Find regulatory terms with high embedding similarity that are actually different."""
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    
    test_pairs = [
        ("NBFC regulations", "Banking regulations"),
        ("prepayment penalty", "prepayment charge"),
        ("KYC for minors", "KYC for NRIs"),
        ("mutual fund direct plan", "mutual fund regular plan"),
        ("digital lending guidelines", "digital banking guidelines"),
    ]
    
    results = []
    for t1, t2 in test_pairs:
        e1 = embedder.encode(f"query: {t1}", normalize_embeddings=True)
        e2 = embedder.encode(f"query: {t2}", normalize_embeddings=True)
        sim = float(np.dot(e1, e2))
        results.append({"term1": t1, "term2": t2, "similarity": sim})
    
    return results
```

Write up findings in `results/failure_analysis.md`:

- Which terms break into awkward subword pieces?
- Where does ₹ get tokenized weirdly?
- Which semantically different terms have >0.85 embedding similarity (false-positive retrieval)?
- Show 3 specific retrieval failures caused by these issues

This section is what hits the "Bonus: deeper understanding of LLMs" requirement.

#### Day 6-7: Final Corpus Expansion

Expand from 30 to 150 documents. Re-run eval. Confirm metrics hold or improve.

**Week 5 Deliverable:** Multi-LLM benchmark report + internals analysis document.

---

### Week 6: Polish + Ship

#### Day 1-2: Streamlit Demo UI

Create `streamlit_app/app.py`:

```python
import streamlit as st
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.generation.generator import RegulatoryRAGPipeline

st.set_page_config(page_title="RegulatoryRAG", layout="wide")

st.title("RegulatoryRAG: Indian Financial Regulations Q&A")
st.caption("RBI • SEBI • IRDAI | Hybrid retrieval + citation grounding + multi-hop agent")

@st.cache_resource
def load_pipeline():
    return RegulatoryRAGPipeline()

pipeline = load_pipeline()

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Generation Model", ["gpt-4o-mini", "claude-haiku-4-5", "gemini-1.5-flash"])
    use_agent = st.checkbox("Enable multi-hop agent", value=True)
    show_debug = st.checkbox("Show retrieval details", value=False)

query = st.text_area(
    "Ask a regulatory question:",
    "Can an NBFC launch a BNPL product for college students, and what KYC obligations apply?"
)

if st.button("Ask", type="primary"):
    with st.spinner("Retrieving regulations and generating answer..."):
        result = pipeline.query(query, model=model, use_agent=use_agent)
    
    st.subheader("Answer")
    st.markdown(result["answer"])
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Latency", f"{result['latency_ms']:.0f} ms")
    col2.metric("Est. Cost", f"${result['cost_usd']:.4f}")
    col3.metric("Sources", len(result["passages"]))
    
    if show_debug:
        st.subheader("Retrieved Passages")
        for i, p in enumerate(result["passages"]):
            with st.expander(f"[Source {i+1}] {p['metadata']['title']} (score: {p.get('rerank_score', 0):.3f})"):
                st.write(p["text"])
        
        if use_agent and "sub_questions" in result:
            st.subheader("Agent Decomposition")
            for sq in result["sub_questions"]:
                st.write(f"• {sq}")
```

#### Day 3: Docker + docker-compose

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Create `docker-compose.yml`:

```yaml
version: "3.9"
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file: .env
    volumes:
      - ./data:/app/data
  
  streamlit:
    build: .
    command: streamlit run streamlit_app/app.py --server.port=8501 --server.address=0.0.0.0
    ports:
      - "8501:8501"
    env_file: .env
    volumes:
      - ./data:/app/data
    depends_on:
      - api
```

#### Day 4: FastAPI

Create `src/api/main.py`:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.generation.generator import RegulatoryRAGPipeline

app = FastAPI(title="RegulatoryRAG API", version="1.0.0")
pipeline = RegulatoryRAGPipeline()

class QueryRequest(BaseModel):
    question: str
    model: str = "gpt-4o-mini"
    use_agent: bool = True

class QueryResponse(BaseModel):
    answer: str
    citations: list
    latency_ms: float
    cost_usd: float

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        result = pipeline.query(req.question, model=req.model, use_agent=req.use_agent)
        return QueryResponse(
            answer=result["answer"],
            citations=[{"source": i+1, "title": p["metadata"]["title"], "chunk_id": p["chunk_id"]}
                       for i, p in enumerate(result["passages"])],
            latency_ms=result["latency_ms"],
            cost_usd=result["cost_usd"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok"}
```

#### Day 5: README, Architecture Diagram, Results

Write up `results/benchmark_report.md` with all tables and findings.

#### Day 6: Demo Video

Record a 2-3 minute video showing:
1. (30s) Problem statement and corpus overview
2. (45s) Live demo of simple query with citations
3. (45s) Live demo of multi-hop query showing decomposition
4. (30s) Eval dashboard / ablation table

Upload to YouTube (unlisted) or Loom.

#### Day 7: Launch

- Push final version to GitHub with a clean commit history
- Write a LinkedIn post with the demo video
- Add the project to your resume

**Week 6 Deliverable:** Shippable, documented, demoable project.

---

## 9. Evaluation Methodology

### The Four-Dimensional Eval Framework

1. **Retrieval Quality (rule-based, gold standard)**
   - Recall@5, Recall@10, MRR, nDCG@10
   - Requires hand-labeled gold chunks per question

2. **Generation Faithfulness (LLM-as-Judge)**
   - Does the answer stay within the retrieved context?
   - Scored 1-5 with reasoning

3. **Citation Validity (rule-based)**
   - Are all `[Source N]` references pointing to actually-retrieved chunks?
   - Binary + density metric

4. **Hallucination Detection (LLM-as-Judge)**
   - Identify specific fabricated facts
   - Binary + severity classification

### Why LLM-as-Judge Works Here

- Human annotation doesn't scale beyond ~100 examples
- Strong judge models (GPT-4o, Claude Sonnet 4+) correlate with human expert judgment at >0.85 on faithfulness tasks
- Cost is ~$2-5 per full eval run

### How to Defend This in an Interview

*"Wouldn't the judge model have the same biases as the generator?"*

Your answer: "Yes, that's a real concern. I mitigated it by (1) using a significantly stronger judge model than the generators being judged, (2) cross-validating 20 examples with my own manual scoring — judge correlation was ~0.88, (3) using rule-based validators in parallel for citation accuracy and retrieval so not all metrics rely on the judge."

---

## 10. Agentic Multi-Hop Reasoning Layer

### Why This Exists

Real compliance questions often span multiple regulations. Example:

> "Can Navi launch a BNPL product targeting college students under 21, and what KYC + disclosure obligations apply?"

This requires:
1. RBI regulations on digital lending
2. RBI KYC requirements (age-specific rules)
3. BNPL-specific guidelines
4. Consumer protection disclosure norms

A single retrieval pass can't reliably get all four. You need decomposition.

### Implementation

Create `src/agent/planner.py`:

```python
"""
Decompose complex queries into focused sub-questions.
"""
from src.generation.llm_clients import LLMClient
import json

PLANNER_PROMPT = """You are a regulatory research planner. Decompose the user's question into 2-4 focused sub-questions, each answerable by retrieving from one regulatory topic.

Guidelines:
- Each sub-question should be self-contained and specific
- Avoid overlap between sub-questions
- If the question is simple and single-topic, return it unchanged as one sub-question
- Think about which regulator (RBI/SEBI/IRDAI) each sub-question targets

Output JSON only:
{{"sub_questions": [{{"question": "...", "regulator_hint": "RBI|SEBI|IRDAI|any", "rationale": "..."}}]}}

User question: {question}

JSON:"""

class QueryPlanner:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = LLMClient(provider="openai", model=model)
    
    def plan(self, question: str) -> list:
        resp = self.client.generate(
            system="You are a regulatory research planner. Output JSON only.",
            user=PLANNER_PROMPT.format(question=question),
            temperature=0
        )
        
        text = resp["text"].strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        
        try:
            parsed = json.loads(text)
            return parsed["sub_questions"]
        except Exception:
            return [{"question": question, "regulator_hint": "any", "rationale": "fallback"}]
```

Create `src/agent/classifier.py`:

```python
"""
Fast classifier to decide: simple retrieval or multi-hop?
Uses heuristics + optional LLM confirmation for ambiguous cases.
"""

MULTI_HOP_SIGNALS = [
    " and ", " as well as ",
    "obligations apply", "requirements for",
    "can we", "is it permissible to",
    "what are the steps", "how do we",
]

def quick_classify(question: str) -> str:
    q_lower = question.lower()
    q_word_count = len(question.split())
    
    # Simple heuristics
    if q_word_count < 10:
        return "simple"
    
    if q_word_count > 25:
        return "multi_hop"
    
    signal_count = sum(1 for s in MULTI_HOP_SIGNALS if s in q_lower)
    if signal_count >= 2:
        return "multi_hop"
    
    return "simple"
```

Create `src/agent/synthesizer.py`:

```python
"""
Combine sub-question answers into a coherent final answer.
"""
from src.generation.llm_clients import LLMClient

SYNTHESIS_PROMPT = """You are a regulatory compliance assistant. Synthesize the following sub-question answers into a unified, well-structured response to the original question.

Original question: {question}

Sub-question answers:
{sub_answers}

Requirements:
- Preserve all citations from sub-answers (keep [Source N] markers, but renumber consistently for the final answer)
- Organize by logical flow, not sub-question order
- Note any conflicting regulations if present
- End with: "Regulatory bodies consulted: [RBI/SEBI/IRDAI as applicable]"

Synthesized answer:"""

class AnswerSynthesizer:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = LLMClient(provider="openai", model=model)
    
    def synthesize(self, question: str, sub_answers: list) -> str:
        formatted_sub_answers = "\n\n".join([
            f"### Sub-question {i+1}: {sa['question']}\nAnswer: {sa['answer']}"
            for i, sa in enumerate(sub_answers)
        ])
        
        resp = self.client.generate(
            system="You are a regulatory compliance assistant.",
            user=SYNTHESIS_PROMPT.format(question=question, sub_answers=formatted_sub_answers)
        )
        return resp["text"]
```

### Integration

Your main pipeline now has two paths:

```python
# In src/generation/generator.py
def query(self, question: str, use_agent: bool = True) -> dict:
    if use_agent and quick_classify(question) == "multi_hop":
        return self._agent_query(question)
    return self._simple_query(question)

def _agent_query(self, question: str) -> dict:
    sub_questions = self.planner.plan(question)
    sub_answers = []
    all_passages = []
    
    for sq in sub_questions:
        result = self._simple_query(sq["question"])
        sub_answers.append({
            "question": sq["question"],
            "answer": result["answer"],
            "passages": result["passages"]
        })
        all_passages.extend(result["passages"])
    
    final_answer = self.synthesizer.synthesize(question, sub_answers)
    
    return {
        "answer": final_answer,
        "sub_questions": [sq["question"] for sq in sub_questions],
        "passages": all_passages,
        "mode": "multi_hop"
    }
```

### Evaluating the Agent

Add a specific sub-category in your gold eval set: **multi-hop questions** (15 of your 50).

Compare:
- Simple RAG on multi-hop questions (expect Recall@5 to tank)
- Agent RAG on multi-hop questions (expect better coverage)

Expected result:

| Mode | Multi-hop Recall@5 | Multi-hop Faithfulness | Latency |
|---|---|---|---|
| Simple RAG | 0.52 | 3.8 | 1,400 ms |
| Agent RAG | 0.81 | 4.5 | 4,200 ms |

Latency tripling but quality jumping is a real trade-off to discuss.

---

## 11. Deployment

### Local Development

```bash
# Start the API
uvicorn src.api.main:app --reload --port 8000

# In another terminal, start the UI
streamlit run streamlit_app/app.py
```

### Docker Deployment

```bash
docker-compose up --build
# API at http://localhost:8000
# UI at http://localhost:8501
# OpenAPI docs at http://localhost:8000/docs
```

### Free Hosting Options for Demo

- **Hugging Face Spaces** (Streamlit, free tier) — easiest for interview demos
- **Railway.app** — free tier supports Docker
- **Render.com** — free tier for web services

---

## 12. Cost Estimate

### One-time setup costs

| Item | Cost |
|---|---|
| OpenAI credits (for eval + dev) | $10 |
| Anthropic credits | $5 |
| Google AI (free tier) | $0 |
| Hugging Face models (BGE) | $0 (free download) |
| **Total** | **~$15** |

### Per-eval-run cost

| Item | Cost |
|---|---|
| 50 gold questions × 3 generation models = 150 runs | ~$0.30 |
| LLM-as-Judge (GPT-4o) × 150 × 3 metrics | ~$2.50 |
| **Per eval cycle** | **~$3** |

You can afford ~5 full eval cycles on $15. Plan for 3 during development.

---

## 13. Deliverables Checklist

Before calling the project "done":

- [ ] 150 regulatory PDFs indexed across RBI/SEBI/IRDAI
- [ ] 50 hand-labeled gold eval questions (15 multi-hop)
- [ ] Hybrid retrieval (BM25 + dense + reranker) working
- [ ] Citation validation passing >90% on eval set
- [ ] LLM-as-Judge eval harness operational
- [ ] Multi-LLM benchmark table (3 models)
- [ ] Ablation table (baseline → full pipeline)
- [ ] Tokenizer/embedding internals analysis document
- [ ] Agentic multi-hop layer with classifier + planner + synthesizer
- [ ] FastAPI endpoint with OpenAPI docs
- [ ] Streamlit demo UI
- [ ] Dockerfile + docker-compose
- [ ] Comprehensive README
- [ ] Architecture diagram (draw.io / excalidraw)
- [ ] 2-3 minute demo video
- [ ] Results writeup with all tables and findings
- [ ] Clean GitHub history (not one giant "final commit")

---

## 14. Resume Bullets

**RegulatoryRAG** — Production-grade Q&A system over Indian financial regulations with integrated LLM evaluation

- Architected hybrid retrieval pipeline (BM25 + BGE embeddings + cross-encoder reranker using RRF fusion) over 150 RBI/SEBI/IRDAI regulatory documents; improved Recall@5 from 0.62 → 0.89 over dense-only baseline
- Built LLM-as-Judge evaluation harness scoring faithfulness, answer relevance, citation validity, and hallucination across a hand-labeled 50-question gold set; reduced hallucination rate 23% → 6% through citation-grounded prompting
- Benchmarked GPT-4o-mini, Claude Haiku, and Gemini Flash on accuracy/cost/latency trade-offs; identified optimal model per query tier with ~40% cost savings over naive GPT-4o routing
- Developed agentic multi-hop reasoning layer (classifier + LLM planner + synthesizer) improving multi-regulation query coverage from 52% → 81% Recall@5
- Analyzed tokenizer fragmentation of Indian financial vocabulary (NBFC-ND-SI, ₹-denominated amounts) and embedding collisions between distinct regulations to diagnose retrieval failures
- Deployed as FastAPI service + Streamlit UI via Docker Compose
- Stack: Python, LlamaIndex, ChromaDB, BGE embeddings, OpenAI/Anthropic/Google APIs, FastAPI, Streamlit, Docker

---

## 15. Interview Preparation

### Likely Questions and Model Answers

**Q: Why hybrid retrieval and not just dense?**
A: Regulatory text has high-salience exact terms — clause numbers, specific acronyms like "NBFC-ND-SI," rupee amounts. Dense embeddings smooth these away. BM25 nails exact-term matching. RRF fusion combines them without needing score normalization. My ablation showed Recall@5 jumping from 0.62 (dense only) to 0.79 (hybrid).

**Q: How do you know your LLM-as-Judge is reliable?**
A: Three things. First, I used a significantly stronger judge model (GPT-4o) to judge weaker generators (mini/Haiku/Flash). Second, I manually scored 20 examples and checked correlation with the judge — Pearson ~0.88 on faithfulness. Third, I used rule-based validators in parallel for citation accuracy and retrieval metrics, so not all signals depend on LLM judgment.

**Q: What was the hardest bug you hit?**
A: Embedding-based retrieval was returning contextually similar but regulatorily irrelevant chunks — specifically, it conflated "digital lending guidelines" with "digital banking guidelines" at 0.91 cosine similarity. The fix was two-fold: acronym expansion at query time to bias toward exact-term matching, and the cross-encoder reranker, which sees the full query-passage interaction and penalized the false positives.

**Q: Why Indian regulations specifically?**
A: Navi operates across lending, payments, insurance, and investments — all three regulators (RBI, SEBI, IRDAI) matter. Generic RAG demos on Wikipedia or ArXiv don't show fintech understanding. Building against the actual regulatory corpus your target company navigates signals domain seriousness.

**Q: When would you NOT use an agent?**
A: Simple queries. The agent adds ~3x latency and cost. For single-regulation questions, a direct RAG pass is better. My classifier routes 70% of queries to the simple path.

### Questions You Should Ask Them

- "How does Navi currently handle regulatory research for new product launches?"
- "Are there internal knowledge base systems this would integrate with?"
- "What's the bar for evaluation rigor on GenAI features shipped to production?"

---

## 16. Troubleshooting Guide

### "ChromaDB returns empty results"

- Check: Did you actually add documents? Run `collection.count()`.
- Check: Are embeddings normalized? BGE requires `normalize_embeddings=True`.
- Check: Did you use the `query: ` prefix at query time for BGE?

### "LLM judge returns non-JSON"

- Always wrap JSON parsing in try/except with regex fallback (shown in `llm_judge.py`)
- Set temperature=0 for judging
- Consider switching to structured outputs (OpenAI) or tool-use (Claude) for guaranteed JSON

### "Reranker is too slow"

- First run downloads the model (~1.5GB) — subsequent runs are faster
- Reduce candidates to rerank from 20 to 10
- Run on GPU if available (Colab for dev, local CPU for final)

### "Rate limit errors"

- Add exponential backoff wrapper around API calls
- Use `openai.RateLimitError` handler with `time.sleep(60)`
- Consider running eval in batches of 10 with sleeps between batches

### "BM25 missing exact-term matches"

- Check: Is your tokenization preserving uppercase? BM25 expects lowercase consistently across indexing and query
- Check: Hyphenated terms like "NBFC-ND-SI" may split — consider a custom tokenizer

### "My eval numbers look too good / too bad"

- Too good (>0.95 on everything): Your eval set may be too easy. Add multi-hop and edge cases.
- Too bad (<0.5 on retrieval): Check chunk size (too small = context loss, too large = dilution). Check if your gold chunks are actually in the index.

---

## Appendix: Prompting Best Practices Used

- Zero temperature for all extractive/evaluation tasks
- Explicit output format specification (JSON schemas for judges)
- Few-shot examples for generation prompts
- Negative instructions ("do NOT use general knowledge") for grounding
- Structured refusal patterns to distinguish from hallucination

---

**Good luck building. When in doubt, ship something working end-to-end first, then improve each component. The worst failure mode is over-engineering week 1 and never getting to evaluation.**
