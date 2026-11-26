from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "Employee Leave Policy Q&A.pdf"
DEFAULT_GOLDEN = PROJECT_ROOT / "data" / "golden.jsonl"
FAQ_PATTERN = re.compile(r"Q:\s*(.*?)\s*A:\s*(.*?)(?=\s*Q:\s*|\Z)", re.DOTALL)
TOKEN_PATTERN = re.compile(r"\b[\w'-]+\b")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source: str
    page: int


@dataclass(frozen=True)
class RagConfig:
    top_k: int
    hybrid_weight: float = 0.75
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        if not 0 <= self.hybrid_weight <= 1:
            raise ValueError("hybrid_weight must be between 0 and 1")


BASELINE_CONFIG = RagConfig(top_k=1)
CANDIDATE_CONFIG = RagConfig(top_k=3)
SYSTEM_PROMPT = (
    "Answer only with facts explicitly supported by the supplied policy chunks. "
    "Do not infer missing rules, limits, or waiting periods. If the context does "
    "not establish an answer, say that the policy does not specify it. "
    "For multi-part questions, answer each part and use all relevant chunks."
)


def extract_chunks(pdf_path: Path = DEFAULT_SOURCE) -> list[Chunk]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Policy PDF not found: {pdf_path}")
    from pypdf import PdfReader

    chunks: list[Chunk] = []
    for page_number, page in enumerate(PdfReader(str(pdf_path)).pages, start=1):
        page_text = page.extract_text() or ""
        entries = [
            (match.group(1).strip(), match.group(2).strip())
            for match in FAQ_PATTERN.finditer(page_text)
            if match.group(1).strip() and match.group(2).strip()
        ]
        if entries:
            first_faq_number = len(chunks) + 1
            chunks.extend(
                Chunk(
                    chunk_id=f"p{page_number}-faq{first_faq_number + index:02}",
                    text=f"Q: {question}\nA: {answer}",
                    source=pdf_path.name,
                    page=page_number,
                )
                for index, (question, answer) in enumerate(entries)
            )
        elif page_text.strip():
            chunks.append(
                Chunk(
                    chunk_id=f"p{page_number}-text01",
                    text=page_text.strip(),
                    source=pdf_path.name,
                    page=page_number,
                )
            )
    if not chunks:
        raise ValueError(f"No extractable text found in {pdf_path}")
    return chunks


def load_golden(path: Path = DEFAULT_GOLDEN) -> list[dict[str, Any]]:
    import json

    questions = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(questions) != 15:
        raise ValueError(f"Expected 15 golden questions; found {len(questions)}.")
    counts = {
        category: sum(question["category"] == category for question in questions)
        for category in ("simple", "multi_chunk", "unanswerable")
    }
    if counts != {"simple": 8, "multi_chunk": 4, "unanswerable": 3}:
        raise ValueError(f"Unexpected golden dataset category counts: {counts}")
    required = {"id", "category", "question", "answer", "source", "page", "source_chunk_ids", "answerable"}
    for question in questions:
        if not required.issubset(question):
            raise ValueError(f"Golden question is missing fields: {question}")
    return questions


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
            denominator = frequency + 1.5 * (
                1 - 0.75 + 0.75 * len(terms) / average_length
            )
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


class PolicyRag:
    def __init__(
        self,
        chunks: list[Chunk],
        config: RagConfig,
        client: Any | None = None,
    ) -> None:
        if client is None:
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError("Set OPENAI_API_KEY in Task4/.env before evaluation.")
            from openai import OpenAI

            client = OpenAI()
        self.client = client
        self.chunks = chunks
        self.config = config
        response = self.client.embeddings.create(
            model=config.embedding_model,
            input=[chunk.text for chunk in chunks],
        )
        self.embeddings = [item.embedding for item in response.data]

    def retrieve(self, question: str) -> list[Chunk]:
        response = self.client.embeddings.create(
            model=self.config.embedding_model,
            input=[question],
        )
        query_embedding = response.data[0].embedding
        dense = _normalize(
            [
                _cosine(query_embedding, embedding)
                for embedding in self.embeddings
            ]
        )
        lexical = _normalize(
            _bm25_scores(question, [chunk.text for chunk in self.chunks])
        )
        weight = self.config.hybrid_weight
        ranked = sorted(
            range(len(self.chunks)),
            key=lambda index: (
                -(weight * dense[index] + (1 - weight) * lexical[index]),
                index,
            ),
        )
        return [self.chunks[index] for index in ranked[: self.config.top_k]]

    def answer(self, question: str) -> tuple[str, list[Chunk]]:
        contexts = self.retrieve(question)
        context_text = "\n\n".join(
            f"[{chunk.chunk_id} | Source: {chunk.source}, Page {chunk.page}]\n{chunk.text}"
            for chunk in contexts
        )
        completion = self.client.chat.completions.create(
            model=self.config.chat_model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Policy context:\n{context_text}\n\nQuestion: {question}",
                },
            ],
        )
        answer = completion.choices[0].message.content
        if not answer:
            raise RuntimeError("The chat model returned an empty answer.")
        return answer.strip(), contexts
