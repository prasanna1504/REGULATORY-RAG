"""FastAPI service exposing the RAG pipeline.

Run locally:
    uvicorn src.api.main:app --reload --port 8000

Endpoints:
    GET  /health
    GET  /ready
    POST /query      -> simple RAG
    POST /query/agent-> multi-hop via AgenticRAG
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from src.agent.synthesizer import AgenticRAG, MultiHopResponse
from src.config import DEFAULT_GEN_MODEL, SUPPORTED_MODELS
from src.generation.generator import RAGGenerator


limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="RegulatoryRAG",
    description="Hybrid-retrieval Q&A over Indian financial regulations.",
    version="0.1.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    model: str = Field(default=DEFAULT_GEN_MODEL)
    use_reranker: bool = True
    top_k: int = 5


@lru_cache(maxsize=8)
def _simple_rag(model: str, use_reranker: bool, top_k: int) -> RAGGenerator:
    return RAGGenerator(model_id=model, top_k=top_k, use_reranker=use_reranker)


@lru_cache(maxsize=8)
def _agent_rag(model: str) -> AgenticRAG:
    return AgenticRAG(model_id=model)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "supported_models": list(SUPPORTED_MODELS)}


@app.get("/ready")
async def ready():
    try:
        _simple_rag(DEFAULT_GEN_MODEL, True, 5)
        return {"status": "ready"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@limiter.limit("20/minute")
@app.post("/query")
def query(request: Request, req: QueryRequest) -> dict[str, Any]:
    if req.model not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported model '{req.model}'. Supported: {list(SUPPORTED_MODELS)}",
        )
    try:
        rag = _simple_rag(req.model, req.use_reranker, req.top_k)
        resp = rag.answer(req.question)
        return resp.to_dict()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


@limiter.limit("20/minute")
@app.post("/query/agent")
def query_agent(request: Request, req: QueryRequest) -> dict[str, Any]:
    try:
        rag = _agent_rag(req.model)
        resp = rag.answer(req.question)
        if isinstance(resp, MultiHopResponse):
            return resp.to_dict()
        return resp.to_dict()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
