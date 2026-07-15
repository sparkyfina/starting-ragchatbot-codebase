"""
RAG retrieval accuracy tests.

Uses a real VectorStore (temp ChromaDB) loaded with FIXTURE_COURSE_TEXT from
conftest.py. No Anthropic API calls are made — this tests the embedding and
retrieval pipeline only.

Metrics reported:
  - Hit Rate @k  : fraction of queries where the expected lesson appears in the
                   top-k retrieved chunks  (k=3 and k=5)
  - MRR          : Mean Reciprocal Rank — average of 1/rank of the first correct
                   chunk across all queries

Thresholds (test fails if not met):
  - Hit Rate @5 >= 0.80
  - MRR         >= 0.60
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from vector_store import VectorStore

# ---------------------------------------------------------------------------
# Golden query set
# Each entry maps a natural-language query to the lesson number whose content
# should be retrieved.  Queries are intentionally paraphrased to test semantic
# matching (not keyword overlap).
# ---------------------------------------------------------------------------

GOLDEN_QUERIES = [
    # Lesson 1 — embeddings / vector representations
    {"query": "how do neural networks turn text into vectors", "expected_lesson": 1},
    {"query": "what does word embedding capture about language", "expected_lesson": 1},
    {"query": "cosine similarity between sentence vectors", "expected_lesson": 1},

    # Lesson 2 — semantic search
    {"query": "finding documents by meaning rather than exact words", "expected_lesson": 2},
    {"query": "approximate nearest neighbour retrieval at scale", "expected_lesson": 2},

    # Lesson 3 — RAG
    {"query": "grounding language model answers in retrieved documents", "expected_lesson": 3},
    {"query": "reducing hallucination with external knowledge injection", "expected_lesson": 3},

    # Lesson 4 — ChromaDB
    {"query": "open source vector database for AI applications", "expected_lesson": 4},
    {"query": "how to filter a ChromaDB collection by metadata", "expected_lesson": 4},
]


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _hit_at_k(results_metadata: list[dict], expected_lesson: int, k: int) -> int:
    """Return 1 if expected_lesson appears in the first k results, else 0."""
    for meta in results_metadata[:k]:
        if meta.get("lesson_number") == expected_lesson:
            return 1
    return 0


def _reciprocal_rank(results_metadata: list[dict], expected_lesson: int) -> float:
    """Return 1/rank of first hit, or 0 if not found."""
    for rank, meta in enumerate(results_metadata, start=1):
        if meta.get("lesson_number") == expected_lesson:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRetrievalAccuracy:
    """Evaluates the semantic retrieval quality of the VectorStore."""

    def _run_all_queries(self, store: VectorStore):
        """Run every golden query and return per-query result metadata."""
        all_meta = []
        for item in GOLDEN_QUERIES:
            results = store.search(query=item["query"], limit=5)
            all_meta.append(results.metadata)
        return all_meta

    def test_hit_rate_at_5(self, rag_vector_store: VectorStore):
        all_meta = self._run_all_queries(rag_vector_store)
        hits = sum(
            _hit_at_k(meta, item["expected_lesson"], k=5)
            for meta, item in zip(all_meta, GOLDEN_QUERIES)
        )
        hit_rate = hits / len(GOLDEN_QUERIES)
        print(f"\n  Hit Rate @5 : {hit_rate:.2%}  ({hits}/{len(GOLDEN_QUERIES)})")
        assert hit_rate >= 0.80, (
            f"Hit Rate @5 = {hit_rate:.2%} — below the 80% threshold. "
            "Consider adjusting CHUNK_SIZE or CHUNK_OVERLAP in config.py."
        )

    def test_hit_rate_at_3(self, rag_vector_store: VectorStore):
        all_meta = self._run_all_queries(rag_vector_store)
        hits = sum(
            _hit_at_k(meta, item["expected_lesson"], k=3)
            for meta, item in zip(all_meta, GOLDEN_QUERIES)
        )
        hit_rate = hits / len(GOLDEN_QUERIES)
        print(f"\n  Hit Rate @3 : {hit_rate:.2%}  ({hits}/{len(GOLDEN_QUERIES)})")
        # Softer threshold than @5
        assert hit_rate >= 0.60, (
            f"Hit Rate @3 = {hit_rate:.2%} — below the 60% threshold."
        )

    def test_mrr(self, rag_vector_store: VectorStore):
        all_meta = self._run_all_queries(rag_vector_store)
        rr_scores = [
            _reciprocal_rank(meta, item["expected_lesson"])
            for meta, item in zip(all_meta, GOLDEN_QUERIES)
        ]
        mrr = sum(rr_scores) / len(rr_scores)
        print(f"\n  MRR         : {mrr:.3f}")
        assert mrr >= 0.60, (
            f"MRR = {mrr:.3f} — below 0.60. The retrieval model is not ranking "
            "correct chunks highly enough."
        )

    def test_no_errors_on_any_query(self, rag_vector_store: VectorStore):
        """Ensure no query returns a SearchResults error."""
        for item in GOLDEN_QUERIES:
            results = rag_vector_store.search(query=item["query"], limit=5)
            assert results.error is None, (
                f"Query '{item['query']}' returned error: {results.error}"
            )

    def test_results_are_nonempty_for_every_query(self, rag_vector_store: VectorStore):
        """Ensure the vector store always returns at least one result per query."""
        for item in GOLDEN_QUERIES:
            results = rag_vector_store.search(query=item["query"], limit=5)
            assert not results.is_empty(), (
                f"Query '{item['query']}' returned no results."
            )

    def test_per_query_breakdown(self, rag_vector_store: VectorStore, capsys):
        """Print a human-readable breakdown of each query result (informational)."""
        print()
        for item in GOLDEN_QUERIES:
            results = rag_vector_store.search(query=item["query"], limit=5)
            expected = item["expected_lesson"]
            hit3 = _hit_at_k(results.metadata, expected, k=3)
            hit5 = _hit_at_k(results.metadata, expected, k=5)
            rr = _reciprocal_rank(results.metadata, expected)
            retrieved_lessons = [m.get("lesson_number", "?") for m in results.metadata]
            status = "✓" if hit5 else "✗"
            print(
                f"  {status} Lesson {expected:>2} | "
                f"Hit@3={hit3} Hit@5={hit5} RR={rr:.2f} | "
                f"Got lessons: {retrieved_lessons} | "
                f"Query: {item['query'][:55]}"
            )
