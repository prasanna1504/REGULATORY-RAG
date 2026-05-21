# RegulatoryRAG: Linguistic Failure Analysis

This analysis identifies why generic LLM components sometimes struggle with Indian financial regulations and how our **Hybrid + Reranker** approach mitigates these failures.

## 1. Tokenizer Fragmentation Study

Using the `cl100k_base` (GPT-4o-mini) tokenizer, common regulatory terms are fragmented into sub-word pieces. This fragmentation dilutes semantic meaning during the initial dense embedding pass.

| Regulatory Term | Token Count | Pieces (Breakdown) |
| :--- | :--- | :--- |
| **NBFC-ND-SI** | 6 | `NB`, `FC`, `-`, `ND`, `-S`, `I` |
| **KYC-CDD** | 4 | `KY`, `C`, `-C`, `DD` |
| **Section 45-IA** | 5 | `Section`, ` `, `45`, `-`, `IA` |
| **IRDAI** | 3 | `IR`, `DA`, `I` |

**Impact**: High fragmentation in vector space leads to "fuzzy" retrieval. Our **BM25 (Keyword)** layer solves this by matching the exact literal string (e.g., "NBFC-ND-SI") regardless of how the LLM tokenizes it.

## 2. Embedding Collisions (False Positives)

Using `paraphrase-multilingual-MiniLM-L12-v2`, we identified surface-similar terms that have dangerously high cosine similarity, potentially leading to incorrect context retrieval.

| Term A | Term B | Cosine Sim | Risk |
| :--- | :--- | :--- | :--- |
| **NBFC** | **NBFC-MFI** | **0.81** | High: General rules may be retrieved for specialized MFIs. |
| **KYC** | **KYC-CDD** | **0.70** | Moderate: General ID proof vs. specialized Due Diligence. |
| **CRR** | **LCR** | **0.69** | Moderate: Cash Reserve vs. Liquidity Coverage (Both relate to cash). |

**Solution**: The **Cross-Encoder Reranker** (`bge-reranker-large`) is the hero here. It performs full-interaction scoring between the query and the top 20 passages, effectively "de-duplicating" these similar but regulatorily distinct concepts.

## 3. Notable Failures in Unified Benchmark

*   **Failure Item**: "How do RTGS and NEFT relate to India's electronic funds transfer infrastructure?"
*   **Reason**: The ground-truth chunk used very abstract language ("EFT infrastructure utilizes both systems"). The retriever found the technical specification of RTGS instead.
*   **Fix**: Query expansion or "Question-Chunk" hypothetical generation (HyDE) would likely bridge this gap in the next iteration.
