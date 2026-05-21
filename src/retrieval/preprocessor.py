"""Query preprocessing: acronym expansion tailored to Indian financial regs.

The idea is that BM25 hits exact tokens and embeddings hit paraphrases --
expanding "NBFC" to "NBFC (Non-Banking Financial Company)" lets both
retrievers fire on user queries written in shorthand.
"""
from __future__ import annotations

import re

# Curated from common RBI / SEBI / IRDAI vocabulary.
ACRONYMS: dict[str, str] = {
    "NBFC": "Non-Banking Financial Company",
    "NBFC-ND-SI": "Non-Banking Financial Company Non-Deposit Systemically Important",
    "RBI": "Reserve Bank of India",
    "SEBI": "Securities and Exchange Board of India",
    "IRDAI": "Insurance Regulatory and Development Authority of India",
    "KYC": "Know Your Customer",
    "CDD": "Customer Due Diligence",
    "AML": "Anti-Money Laundering",
    "CRR": "Cash Reserve Ratio",
    "SLR": "Statutory Liquidity Ratio",
    "LCR": "Liquidity Coverage Ratio",
    "UPI": "Unified Payments Interface",
    "PA": "Payment Aggregator",
    "PG": "Payment Gateway",
    "PPI": "Prepaid Payment Instrument",
    "MF": "Mutual Fund",
    "AIF": "Alternative Investment Fund",
    "PMS": "Portfolio Management Services",
    "IA": "Investment Adviser",
    "FPI": "Foreign Portfolio Investor",
    "NAV": "Net Asset Value",
    "TER": "Total Expense Ratio",
    "ULIP": "Unit Linked Insurance Plan",
    "IRB": "Insurance Repository",
    "CoI": "Certificate of Insurance",
    "CIC": "Credit Information Company",
    "DSA": "Direct Selling Agent",
    "FLDG": "First Loss Default Guarantee",
    "LSP": "Lending Service Provider",
}


_ACRONYM_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(ACRONYMS, key=len, reverse=True)) + r")\b"
)


def expand_acronyms(query: str) -> str:
    """Return query with each recognised acronym followed by its expansion.

    Idempotent-ish: if the expansion already appears in the query we don't
    double it up.
    """
    query_lower = query.lower()

    def _sub(match: re.Match[str]) -> str:
        acronym = match.group(1)
        expansion = ACRONYMS[acronym]
        if expansion.lower() in query_lower:
            return acronym
        return f"{acronym} ({expansion})"

    return _ACRONYM_RE.sub(_sub, query)


def preprocess_query(query: str) -> str:
    query = query.strip()
    query = expand_acronyms(query)
    return query
