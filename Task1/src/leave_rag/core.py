from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "Employee Leave Policy Q&A.pdf"
FAQ_PATTERN = re.compile(r"Q:\s*(.*?)\s*A:\s*(.*?)(?=\s*Q:\s*|\Z)", re.DOTALL)
TOKEN_PATTERN = re.compile(r"\b[\w'-]+\b")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str


@dataclass(frozen=True)
class RagConfig:
    chunk_size: int = 320
    chunk_overlap: int = 40
    hybrid_weight: float = 0.75
    top_k: int = 3
    prompt_version: str = "grounded-v2"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if not 0 <= self.hybrid_weight <= 1:
            raise ValueError("hybrid_weight must be between 0 and 1")
        if self.top_k < 1:
            raise ValueError("top_k must be positive")


BASELINE_CONFIG = RagConfig(
    chunk_size=900,
    chunk_overlap=100,
    hybrid_weight=0.5,
    prompt_version="baseline-v1",
)
TUNED_CONFIG = RagConfig()


def extract_pdf_text(pdf_path: Path = DEFAULT_SOURCE) -> str:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Policy PDF not found: {pdf_path}")
    from pypdf import PdfReader

    pages = [page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages]
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError(f"No extractable text found in {pdf_path}")
    return text


def _faq_entries(text: str) -> list[str]:
    return [
        f"Q: {match.group(1).strip()}\nA: {match.group(2).strip()}"
        for match in FAQ_PATTERN.finditer(text)
        if match.group(1).strip() and match.group(2).strip()
    ]


def chunk_text(text: str, chunk_size: int, chunk_overlap: int = 0) -> list[Chunk]:
    if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_size must be positive and chunk_overlap smaller than chunk_size"
        )

    entries = _faq_entries(text)
    if entries:
        groups: list[str] = []
        current = ""
        for entry in entries:
            candidate = f"{current}\n\n{entry}".strip() if current else entry
            if current and len(candidate) > chunk_size:
                groups.append(current)
                current = entry
            else:
                current = candidate
        if current:
            groups.append(current)
        return [Chunk(f"faq-{index:03}", value) for index, value in enumerate(groups, 1)]

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(paragraph):
                end = min(start + chunk_size, len(paragraph))
                chunks.append(paragraph[start:end])
                if end == len(paragraph):
                    break
                start = max(start + 1, end - chunk_overlap)
        else:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if current and len(candidate) > chunk_size:
                chunks.append(current)
                current = paragraph
            else:
                current = candidate
    if current:
        chunks.append(current)
    return [Chunk(f"chunk-{index:03}", value) for index, value in enumerate(chunks, 1)]


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _bm25_scores(query: str, documents: list[str]) -> list[float]:
    query_terms = _tokens(query)
    tokenized = [_tokens(document) for document in documents]
    if not tokenized or not query_terms:
        return [0.0] * len(documents)

    document_frequencies: dict[str, int] = {}
    for terms in tokenized:
        for term in set(terms):
            document_frequencies[term] = document_frequencies.get(term, 0) + 1

    average_length = sum(map(len, tokenized)) / len(tokenized) or 1
    scores: list[float] = []
    for terms in tokenized:
        frequencies: dict[str, int] = {}
        for term in terms:
            frequencies[term] = frequencies.get(term, 0) + 1
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            document_frequency = document_frequencies.get(term, 0)
            inverse_frequency = math.log(
                1 + (len(tokenized) - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * len(terms) / average_length)
            score += inverse_frequency * frequency * 2.5 / denominator
        scores.append(score)
    return scores


def _normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    minimum, maximum = min(scores), max(scores)
    if maximum == minimum:
        return [1.0 if maximum > 0 else 0.0 for _ in scores]
    return [(score - minimum) / (maximum - minimum) for score in scores]


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class LeavePolicyRag:
    def __init__(
        self,
        config: RagConfig = TUNED_CONFIG,
        pdf_path: Path = DEFAULT_SOURCE,
        client: Any | None = None,
    ) -> None:
        if client is None:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("Set OPENAI_API_KEY before running the RAG pipeline.")
            from openai import OpenAI

            client = OpenAI()
        self.client = client
        self.config = config
        self.chunks = chunk_text(
            extract_pdf_text(pdf_path), config.chunk_size, config.chunk_overlap
        )
        self.embeddings = self._embed([chunk.text for chunk in self.chunks])

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.config.embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def retrieve(self, question: str) -> list[Chunk]:
        query_embedding = self._embed([question])[0]
        dense = _normalize(
            [_cosine(query_embedding, embedding) for embedding in self.embeddings]
        )
        lexical = _normalize(
            _bm25_scores(question, [chunk.text for chunk in self.chunks])
        )
        weight = self.config.hybrid_weight
        ranked = sorted(
            range(len(self.chunks)),
            key=lambda index: weight * dense[index] + (1 - weight) * lexical[index],
            reverse=True,
        )
        return [self.chunks[index] for index in ranked[: self.config.top_k]]

    def answer(self, question: str) -> tuple[str, list[Chunk]]:
        contexts = self.retrieve(question)
        context_text = "\n\n".join(
            f"[{chunk.chunk_id}] {chunk.text}" for chunk in contexts
        )
        if self.config.prompt_version == "baseline-v1":
            instruction = (
                "Answer the question using the provided policy excerpts. "
                "If the answer is not present, say that the policy does not specify it."
            )
        else:
            instruction = (
                "Answer only with facts explicitly supported by the policy excerpts. "
                "Do not infer missing rules, dates, limits, or entitlements. "
                "If the excerpts do not establish an answer, say the policy does not specify it. "
                "Cite supporting excerpt IDs in square brackets."
            )
        completion = self.client.chat.completions.create(
            model=self.config.chat_model,
            temperature=0,
            messages=[
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": f"Policy excerpts:\n{context_text}\n\nQuestion: {question}",
                },
            ],
        )
        answer = completion.choices[0].message.content
        if not answer:
            raise RuntimeError("The chat model returned an empty answer.")
        return answer.strip(), contexts
