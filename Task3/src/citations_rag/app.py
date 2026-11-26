from __future__ import annotations

import hmac
import os
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from citations_rag.core import (
    DEFAULT_PDF,
    SourceChunk,
    extract_chunks,
    generate_answer,
    retrieve,
    validate_citations,
)


PROJECT_ROOT = DEFAULT_PDF.parent
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="Task3 Citation-Grounded Policy Q&A", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class SourceReference(BaseModel):
    source: str
    page: int
    citation: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    citation_validation: dict[str, object]


@lru_cache(maxsize=1)
def get_chunks() -> tuple[SourceChunk, ...]:
    return tuple(extract_chunks(DEFAULT_PDF))


@app.post("/ask", response_model=AskResponse)
def ask(
    payload: AskRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AskResponse:
    expected_api_key = os.getenv("TASK3_API_KEY")
    if not expected_api_key:
        raise HTTPException(
            status_code=503,
            detail="API key protection is not configured. Set TASK3_API_KEY.",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, expected_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    chunks = list(get_chunks())
    sources = retrieve(payload.question, chunks)
    if not sources:
        raise HTTPException(
            status_code=404,
            detail="No relevant policy source found for this question.",
        )
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="Answer generation is unavailable. Set OPENAI_API_KEY.",
        )

    answer = generate_answer(
        payload.question,
        sources,
        prompt_version="v3",
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )
    return AskResponse(
        answer=answer,
        sources=[
            SourceReference(
                source=chunk.filename,
                page=chunk.page,
                citation=chunk.citation,
            )
            for chunk in sources
        ],
        citation_validation=validate_citations(answer, sources),
    )
