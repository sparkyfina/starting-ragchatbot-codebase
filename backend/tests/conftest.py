"""
Shared fixtures for the RAG chatbot test suite.

Provides:
  - FIXTURE_COURSE_TEXT: in-memory course document with known content per lesson
  - rag_vector_store: session-scoped real VectorStore loaded with the fixture course
    (uses a temp ChromaDB directory, cleaned up after the session)
  - mock_rag_system: function-scoped MagicMock standing in for RAGSystem, used by
    the API endpoint tests so no real Anthropic/ChromaDB calls happen
"""

import sys
import os
import tempfile
import shutil

import pytest
from unittest.mock import MagicMock

# Make backend/ importable when tests run from backend/tests/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ---------------------------------------------------------------------------
# Fixture course document
# Each lesson has distinctive vocabulary so golden-query tests can verify
# that the correct lesson is retrieved.
# ---------------------------------------------------------------------------
FIXTURE_COURSE_TEXT = """\
Course Title: Test Course Alpha
Course Link: https://example.com/course-alpha
Course Instructor: Test Instructor

Lesson 1: Introduction to Embeddings
Lesson Link: https://example.com/lesson1
Embeddings are dense vector representations of text produced by neural networks. \
Each word or sentence is mapped to a point in high-dimensional space so that \
semantically similar items cluster together. Word embeddings capture linguistic \
relationships, enabling arithmetic on meaning such as king minus man plus woman \
equals queen. Sentence embeddings encode the overall meaning of a phrase into a \
single vector that can be compared with cosine similarity.

Lesson 2: Semantic Search
Lesson Link: https://example.com/lesson2
Semantic search goes beyond keyword matching by understanding the intent and \
meaning behind a query. Instead of looking for exact word overlap, it converts \
both the query and documents into embedding vectors and retrieves the closest \
matches by cosine distance. This allows users to find conceptually related content \
even when the wording differs completely. Approximate nearest-neighbour indexes \
such as HNSW make this retrieval fast at scale.

Lesson 3: Retrieval-Augmented Generation
Lesson Link: https://example.com/lesson3
Retrieval-Augmented Generation, commonly abbreviated as RAG, combines a retrieval \
step with a large language model. When a user poses a question, relevant documents \
are fetched from a vector store and injected into the prompt so the model can \
ground its answer in factual source material. RAG reduces hallucination by giving \
the model authoritative context rather than relying solely on parametric memory. \
The retrieved passages act as evidence that the model synthesises into a coherent \
response.

Lesson 4: ChromaDB and Vector Stores
Lesson Link: https://example.com/lesson4
ChromaDB is an open-source embedding database optimised for AI applications. \
It persists collections of vectors alongside their metadata and supports filtered \
queries that combine semantic similarity with structured attribute constraints. \
A collection groups related documents and exposes a simple query interface. \
ChromaDB can run embedded inside a Python process or as a separate server, \
making it suitable for both prototyping and production deployments.
"""

# ---------------------------------------------------------------------------
# Session-scoped VectorStore loaded with the fixture course
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def rag_vector_store():
    """
    Real VectorStore instance backed by a temporary ChromaDB directory.
    Loaded once per test session with FIXTURE_COURSE_TEXT.
    Directory is deleted after the session.
    """
    from document_processor import DocumentProcessor
    from vector_store import VectorStore

    tmp_dir = tempfile.mkdtemp(prefix="chroma_test_")
    fixture_path = os.path.join(tmp_dir, "test_course_alpha.txt")

    # Write fixture document to a temp file so DocumentProcessor can read it
    with open(fixture_path, "w", encoding="utf-8") as fh:
        fh.write(FIXTURE_COURSE_TEXT)

    # Use small chunk size so each lesson produces at least one chunk
    processor = DocumentProcessor(chunk_size=800, chunk_overlap=100)
    course, chunks = processor.process_course_document(fixture_path)

    store = VectorStore(
        chroma_path=os.path.join(tmp_dir, "chroma"),
        embedding_model="all-MiniLM-L6-v2",
        max_results=5,
    )
    store.add_course_metadata(course)
    store.add_course_content(chunks)

    yield store

    # Cleanup
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Mocked RAGSystem for API endpoint tests
# Configured with sane defaults so most tests need no per-test overrides;
# individual tests can still reassign return_value/side_effect as needed.
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_rag_system():
    """MagicMock standing in for RAGSystem - no real Anthropic or ChromaDB calls."""
    mock = MagicMock()

    mock.session_manager.create_session.return_value = "test-session-123"

    mock.query.return_value = (
        "This is a mocked answer about the course content.",
        ["Course Alpha - Lesson 1", "Course Alpha - Lesson 2"],
        ["https://example.com/lesson1", "https://example.com/lesson2"],
    )

    mock.get_course_analytics.return_value = {
        "total_courses": 2,
        "course_titles": ["Course Alpha", "Course Beta"],
    }

    return mock


@pytest.fixture
def sample_query_payload():
    """A minimal valid request body for POST /api/query."""
    return {"query": "What is semantic search?"}
