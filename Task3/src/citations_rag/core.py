from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF = PROJECT_ROOT / "Employee Leave Policy Q&A.pdf"
QA_PATTERN = re.compile(r"Q:\s*(.*?)\s*A:\s*(.*?)(?=\s*Q:\s*|\Z)", re.DOTALL)
TOKEN_PATTERN = re.compile(r"\b[\w'-]+\b")
STOP_WORDS = {
    "a", "an", "and", "are", "be", "can", "do", "does", "for", "how", "i",
    "in", "is", "it", "many", "must", "of", "on", "or", "should", "the", "to",
    "what", "when", "where", "who", "why", "with",
}
CITATION_PATTERN = re.compile(
    r"\[Source:\s*([^,\]]+),\s*Page\s+(\d+)\]",
    re.IGNORECASE,
)
ABSTENTION_PATTERN = re.compile(
    r"\b(i\s+)?(do\s+not|don't|cannot|can't)\s+know\b"
    r"|\bnot\s+(stated|specified|provided|available)\b"
    r"|\bno\s+(information|answer)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SourceChunk:
    text: str
    filename: str
    page: int

    @property
    def citation(self) -> str:
        return f"[Source: {self.filename}, Page {self.page}]"


def extract_chunks(pdf_path: Path = DEFAULT_PDF) -> list[SourceChunk]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Policy PDF not found: {pdf_path}")

    from pypdf import PdfReader

    chunks: list[SourceChunk] = []
    filename = pdf_path.name
    for page_number, page in enumerate(PdfReader(str(pdf_path)).pages, start=1):
        text = page.extract_text() or ""
        entries = [
            f"Question: {match.group(1).strip()}\nAnswer: {match.group(2).strip()}"
            for match in QA_PATTERN.finditer(text)
            if match.group(1).strip() and match.group(2).strip()
        ]
        if entries:
            chunks.extend(
                SourceChunk(entry, filename, page_number) for entry in entries
            )
        elif text.strip():
            chunks.append(SourceChunk(text.strip(), filename, page_number))
    if not chunks:
        raise ValueError(f"No extractable text found in {pdf_path}")
    return chunks


def _terms(text: str) -> list[str]:
    return [
        term.lower()
        for term in TOKEN_PATTERN.findall(text)
        if term.lower() not in STOP_WORDS
    ]


def retrieve(
    question: str,
    chunks: list[SourceChunk],
    top_k: int = 3,
) -> list[SourceChunk]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    query_terms = set(_terms(question))
    if not query_terms:
        return []

    document_terms = [_terms(chunk.text) for chunk in chunks]
    document_frequency = Counter(
        term for terms in document_terms for term in set(terms)
    )
    scored: list[tuple[float, int, SourceChunk]] = []
    for index, (chunk, terms) in enumerate(zip(chunks, document_terms)):
        frequencies = Counter(terms)
        score = sum(
            (1 + math.log(frequencies[term]))
            * math.log(1 + (len(chunks) + 1) / (document_frequency[term] + 1))
            for term in query_terms
            if frequencies[term]
        )
        if score > 0:
            scored.append((score, index, chunk))
    scored.sort(key=lambda result: (-result[0], result[1]))
    return [chunk for _, _, chunk in scored[:top_k]]


def format_context(chunks: list[SourceChunk]) -> str:
    return "\n\n".join(f"{chunk.citation}\n{chunk.text}" for chunk in chunks)


def validate_citations(answer: str, chunks: list[SourceChunk]) -> dict[str, object]:
    found = [
        {
            "filename": match.group(1).strip(),
            "page": int(match.group(2)),
            "citation": match.group(0),
        }
        for match in CITATION_PATTERN.finditer(answer)
    ]
    retrieved = {(chunk.filename.lower(), chunk.page) for chunk in chunks}
    invalid = [
        citation
        for citation in found
        if (citation["filename"].lower(), citation["page"]) not in retrieved
    ]

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+(?!\[Source:)|\n+", answer)
        if sentence.strip()
    ]
    uncited_facts = [
        sentence
        for sentence in sentences
        if not CITATION_PATTERN.search(sentence) and not ABSTENTION_PATTERN.search(sentence)
    ]
    return {
        "citations": found,
        "invalid_citations": invalid,
        "uncited_facts": uncited_facts,
        "valid": not invalid and not uncited_facts,
    }


PROMPTS = {
    "v1": (
        "Answer the question using the context. Be concise. "
        "If the answer is not present, respond that you do not know."
    ),
    "v2": (
        "Answer ONLY using information explicitly stated in the context. "
        "Do not use outside knowledge or infer missing details. "
        "If the answer is not present, say you do not know."
    ),
    "v3": (
        "Answer ONLY using information explicitly stated in the context. "
        "Do not use outside knowledge or infer missing details. "
        "Put a citation in the exact format [Source: file.pdf, Page n] after "
        "every factual sentence, using only citations shown in the context. "
        "If the context does not answer the question, clearly say you do not know."
    ),
}


def generate_answer(
    question: str,
    chunks: list[SourceChunk],
    prompt_version: str,
    model: str,
) -> str:
    if prompt_version not in PROMPTS:
        raise ValueError(f"Unknown prompt version: {prompt_version}")
    if not chunks:
        raise ValueError("Cannot generate an answer without retrieved source chunks.")

    from openai import OpenAI

    response = OpenAI().chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": PROMPTS[prompt_version]},
            {
                "role": "user",
                "content": (
                    f"Context:\n{format_context(chunks)}\n\n"
                    f"Question: {question}"
                ),
            },
        ],
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The language model returned an empty answer.")
    return answer.strip()
