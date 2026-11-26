from __future__ import annotations

import argparse
import re
import time
from collections.abc import Sequence
from typing import Any

from advanced_retrieval.data import QUESTIONS, build_documents, filtered_documents


TOKEN_PATTERN = re.compile(r"\b[\w'-]+\b")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[str]:
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    sequence = 0
    for ranking in rankings:
        for rank, document_id in enumerate(ranking, start=1):
            scores[document_id] = scores.get(document_id, 0.0) + 1 / (k + rank)
            if document_id not in first_seen:
                first_seen[document_id] = sequence
                sequence += 1
    return sorted(
        scores,
        key=lambda document_id: (-scores[document_id], first_seen[document_id]),
    )


class RetrievalBenchmark:
    def __init__(
        self,
        documents: list[dict[str, Any]],
        embedding_model_name: str,
        reranker_model_name: str,
    ) -> None:
        try:
            from rank_bm25 import BM25Okapi
            from sentence_transformers import CrossEncoder, SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Install Task2 dependencies with `pip install -r requirements.txt`."
            ) from error

        self.documents = documents
        self.by_id = {document["id"]: document for document in documents}
        self.bm25 = BM25Okapi([tokenize(document["text"]) for document in documents])
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.reranker = CrossEncoder(reranker_model_name)
        self.document_ids = [document["id"] for document in documents]
        self.embeddings = self.embedding_model.encode(
            [document["text"] for document in documents],
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def _index_subset(self, subset: list[dict[str, Any]] | None) -> list[int]:
        if subset is None:
            return list(range(len(self.documents)))
        return [
            index
            for index, document in enumerate(self.documents)
            if document in subset
        ]

    def bm25_ranking(
        self, query: str, subset: list[dict[str, Any]] | None = None
    ) -> list[str]:
        indices = self._index_subset(subset)
        scores = self.bm25.get_scores(tokenize(query))
        return [
            self.document_ids[index]
            for index in sorted(indices, key=lambda index: (-scores[index], index))
        ]

    def vector_ranking(
        self, query: str, subset: list[dict[str, Any]] | None = None
    ) -> list[str]:
        indices = self._index_subset(subset)
        query_embedding = self.embedding_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        similarities = self.embeddings @ query_embedding
        return [
            self.document_ids[index]
            for index in sorted(indices, key=lambda index: (-similarities[index], index))
        ]

    def hybrid_ranking(
        self, query: str, subset: list[dict[str, Any]] | None = None
    ) -> list[str]:
        return reciprocal_rank_fusion(
            [self.bm25_ranking(query, subset), self.vector_ranking(query, subset)]
        )

    def rewritten_ranking(
        self, question: dict[str, Any], subset: list[dict[str, Any]] | None = None
    ) -> list[str]:
        rewrites = question["rewrites"]
        if len(rewrites) != 3:
            raise ValueError(f"{question['id']} must contain exactly three rewrites.")
        return reciprocal_rank_fusion(
            [self.hybrid_ranking(rewrite, subset) for rewrite in rewrites]
        )

    def rerank(
        self,
        query: str,
        ranking: list[str],
        candidate_count: int = 50,
        result_count: int = 5,
    ) -> list[str]:
        candidate_ids = ranking[:candidate_count]
        pairs = [
            (query, self.by_id[document_id]["text"]) for document_id in candidate_ids
        ]
        scores = self.reranker.predict(pairs, show_progress_bar=False)
        reranked_indices = sorted(
            range(len(candidate_ids)), key=lambda index: (-scores[index], index)
        )
        return [candidate_ids[index] for index in reranked_indices[:result_count]]


def hit_at_k(
    rankings: dict[str, list[str]],
    questions: list[dict[str, Any]],
    k: int = 3,
) -> float:
    if not questions:
        raise ValueError("Cannot calculate hit rate for an empty question set.")
    hits = sum(
        question["answer_id"] in rankings[question["id"]][:k]
        for question in questions
    )
    return hits / len(questions)


def mean_latency_ms(
    function: Any,
    questions: list[dict[str, Any]],
) -> tuple[dict[str, list[str]], float]:
    rankings: dict[str, list[str]] = {}
    started = time.perf_counter()
    for question in questions:
        rankings[question["id"]] = function(question)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return rankings, elapsed_ms / len(questions)


def _format_rank(ranking: list[str], answer_id: str) -> str:
    try:
        return str(ranking.index(answer_id) + 1)
    except ValueError:
        return "not in top 5"


def run(embedding_model: str, reranker_model: str) -> None:
    documents = build_documents()
    questions = QUESTIONS
    engine = RetrievalBenchmark(documents, embedding_model, reranker_model)

    bm25_results = {
        question["id"]: engine.bm25_ranking(question["question"])
        for question in questions
    }
    vector_results, _ = mean_latency_ms(
        lambda question: engine.vector_ranking(question["question"]), questions
    )
    hybrid_results, hybrid_latency = mean_latency_ms(
        lambda question: engine.hybrid_ranking(question["question"]), questions
    )
    reranked_results = {
        question["id"]: engine.rerank(
            question["question"], hybrid_results[question["id"]]
        )
        for question in questions
    }
    rewritten_results, rewrite_latency = mean_latency_ms(
        lambda question: engine.rewritten_ranking(question), questions
    )

    print(
        f"\nCorpus: {len(documents)} documents; questions: {len(questions)} "
        "(6 exact-term, 6 meaning-based)"
    )
    print("\nHit@3")
    print(f"BM25:            {hit_at_k(bm25_results, questions):.2f}")
    print(f"Vector:          {hit_at_k(vector_results, questions):.2f}")
    print(f"Hybrid (RRF):    {hit_at_k(hybrid_results, questions):.2f}")
    print(f"Hybrid + rerank: {hit_at_k(reranked_results, questions):.2f}")
    print(
        f"Hybrid + 3 rewrites (RRF): {hit_at_k(rewritten_results, questions):.2f}"
    )
    print(f"Hybrid query latency: {hybrid_latency:.1f} ms/question (BM25 + vector + RRF)")
    print(
        f"Rewritten query latency: {rewrite_latency:.1f} ms/question "
        "(3 rewrites, model warm)"
    )

    print("\nCorrect chunk rank before/after cross-encoder reranking (10 questions)")
    print("| Question | Hybrid rank before | Rank after reranking (top 5) |")
    print("|---|---:|---:|")
    for question in questions[:10]:
        print(
            f"| {question['id']} | "
            f"{hybrid_results[question['id']].index(question['answer_id']) + 1} | "
            f"{_format_rank(reranked_results[question['id']], question['answer_id'])} |"
        )

    filter_demo_query = "What is the current annual leave entitlement?"
    unfiltered = engine.bm25_ranking(filter_demo_query)
    people_current = filtered_documents(documents, department="People", min_year=2025)
    filtered = engine.bm25_ranking(filter_demo_query, subset=people_current)
    print("\nMetadata filtering demo (People department, year >= 2025)")
    print(
        f"Unfiltered top result: {unfiltered[0]} - "
        f"{engine.by_id[unfiltered[0]]['text']}"
    )
    print(
        f"Filtered top result:   {filtered[0]} - "
        f"{engine.by_id[filtered[0]]['text']}"
    )
    print(f"Outdated D13 included before filter: {'D13' in unfiltered}")
    print(f"Outdated D13 included after filter:  {'D13' in filtered}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare advanced retrieval strategies.")
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument(
        "--reranker-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    args = parser.parse_args()
    run(args.embedding_model, args.reranker_model)


if __name__ == "__main__":
    main()
