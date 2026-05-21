# 🎯 Sample Queries for RegulatoryRAG

Use these questions to test the precision, speed, and reasoning capabilities of the system.

## 1. High-Precision Lookups (Tests Hybrid Retrieval)
*These questions target specific clauses. Use the **Simple Path** (Agentic Path unchecked).*

*   **RBI:** "What are the requirements for banks to reconcile SGL account balances with the Public Debt Office (PDO)?"
*   **SEBI:** "What is the maximum period for an Asset Management Company (AMC) to disclose the full portfolio of its schemes?"
*   **IRDAI:** "What are the specific requirements for filing 'Reinsurance Returns' by Indian insurers?"
*   **Acronym Test:** "What specific reporting data is required for the Internal Ombudsman (IO) of an NBFC-ND-SI?"

## 2. Multi-Hop Reasoning (Tests Agentic Path)
*Enable the **"Multi-hop agent"** checkbox for these. These require the system to synthesize an answer from multiple locations.*

*   **Cross-Regulator:** "Compare the KYC requirements for onboarding a minor across RBI and SEBI regulations. Are there any conflicting instructions?"
*   **Comparative:** "How does the definition of 'Standard Asset' differ between RBI prudential norms and IRDAI investment guidelines?"
*   **Integrated:** "What are the combined reporting obligations for a Non-Banking Financial Company (NBFC) that also functions as an insurance broker?"

## 3. Complex Financial Logic
*These test the Reranker's ability to pick the correct clause among many similar-sounding ones.*

*   **Risk Weights:** "What are the risk weights for individual housing loans up to ₹30 lakh with an LTV ratio of 85%?"
*   **Capital Adequacy:** "What are the specific guidelines for banks regarding the 'Internal Capital Adequacy Assessment Process' (ICAAP) as per Basel III?"
*   **Penalties:** "Explain the 'fit and proper' criteria for directors of an NBFC. What specific disqualifications lead to removal?"

## 4. Edge Cases & Citation Guardrails
*Tests if the system correctly refuses to hallucinate when info is missing.*

*   **Specific Deadline:** "What are the exact penalties for a bank failing to report a cyber-security breach within 2 hours under IRDAI norms?"
*   **Out of Scope:** "Does SEBI allow foreign investors to participate in the RBI's 'Retail Direct' scheme without a PAN card?"

---

**Note:** For the fastest experience, ensure you are using the **Groq** engine (`groq:llama-3.3-70b-versatile`).
