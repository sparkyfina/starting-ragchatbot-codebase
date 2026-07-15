"""
Tests for CourseSearchTool.execute() — all using a mocked VectorStore.
No real ChromaDB or Anthropic API calls are made.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import MagicMock
import pytest

from search_tools import CourseSearchTool
from vector_store import SearchResults


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_store(search_return: SearchResults, lesson_link: str | None = None) -> MagicMock:
    """Return a mock VectorStore whose search() returns the given SearchResults."""
    store = MagicMock()
    store.search.return_value = search_return
    store.get_lesson_link.return_value = lesson_link
    return store


def make_results(docs, metas, distances=None) -> SearchResults:
    if distances is None:
        distances = [0.1] * len(docs)
    return SearchResults(documents=docs, metadata=metas, distances=distances)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TWO_DOC_RESULTS = make_results(
    docs=["Embeddings are dense vector representations.", "Semantic search understands intent."],
    metas=[
        {"course_title": "Course Alpha", "lesson_number": 1},
        {"course_title": "Course Alpha", "lesson_number": 2},
    ],
)

EMPTY_RESULTS = SearchResults(documents=[], metadata=[], distances=[])
ERROR_RESULTS = SearchResults.empty("ChromaDB connection failed")


# ---------------------------------------------------------------------------
# Test: normal formatted output
# ---------------------------------------------------------------------------

class TestExecuteNormalResults:
    def setup_method(self):
        self.store = make_store(TWO_DOC_RESULTS, lesson_link="https://example.com/lesson1")
        self.tool = CourseSearchTool(self.store)

    def test_returns_string(self):
        result = self.tool.execute(query="embeddings")
        assert isinstance(result, str)

    def test_contains_both_headers(self):
        result = self.tool.execute(query="embeddings")
        assert "[Course Alpha - Lesson 1]" in result
        assert "[Course Alpha - Lesson 2]" in result

    def test_contains_doc_content(self):
        result = self.tool.execute(query="embeddings")
        assert "Embeddings are dense vector representations." in result
        assert "Semantic search understands intent." in result

    def test_store_called_with_correct_args(self):
        self.tool.execute(query="test query", course_name="Alpha", lesson_number=2)
        self.store.search.assert_called_once_with(
            query="test query",
            course_name="Alpha",
            lesson_number=2,
        )


# ---------------------------------------------------------------------------
# Test: sources and source_links populated after execute()
# ---------------------------------------------------------------------------

class TestSourcesPopulated:
    def setup_method(self):
        self.store = make_store(TWO_DOC_RESULTS, lesson_link="https://example.com/lessonX")
        self.tool = CourseSearchTool(self.store)

    def test_last_sources_populated(self):
        self.tool.execute(query="anything")
        assert self.tool.last_sources == [
            "Course Alpha - Lesson 1",
            "Course Alpha - Lesson 2",
        ]

    def test_last_source_links_populated(self):
        self.tool.execute(query="anything")
        # Both results have lesson_number so get_lesson_link is called twice
        assert len(self.tool.last_source_links) == 2
        assert all(link == "https://example.com/lessonX" for link in self.tool.last_source_links)


# ---------------------------------------------------------------------------
# Test: empty results — various filter combinations
# ---------------------------------------------------------------------------

class TestEmptyResults:
    def _make_tool(self):
        store = make_store(EMPTY_RESULTS)
        return CourseSearchTool(store)

    def test_no_filter_message(self):
        tool = self._make_tool()
        result = tool.execute(query="unknown topic")
        assert result == "No relevant content found."

    def test_course_filter_message(self):
        tool = self._make_tool()
        result = tool.execute(query="unknown topic", course_name="Missing Course")
        assert "Missing Course" in result
        assert "No relevant content found" in result

    def test_lesson_filter_message(self):
        tool = self._make_tool()
        result = tool.execute(query="unknown topic", lesson_number=7)
        assert "lesson 7" in result
        assert "No relevant content found" in result

    def test_both_filters_message(self):
        tool = self._make_tool()
        result = tool.execute(query="unknown", course_name="X", lesson_number=3)
        assert "X" in result
        assert "3" in result


# ---------------------------------------------------------------------------
# Test: error propagation
# ---------------------------------------------------------------------------

class TestErrorResults:
    def test_returns_error_string(self):
        store = make_store(ERROR_RESULTS)
        tool = CourseSearchTool(store)
        result = tool.execute(query="anything")
        assert result == "ChromaDB connection failed"

    def test_sources_remain_empty_on_error(self):
        store = make_store(ERROR_RESULTS)
        tool = CourseSearchTool(store)
        tool.execute(query="anything")
        assert tool.last_sources == []
        assert tool.last_source_links == []


# ---------------------------------------------------------------------------
# Test: result without lesson_number in metadata
# ---------------------------------------------------------------------------

class TestResultWithoutLessonNumber:
    def test_header_omits_lesson(self):
        results = make_results(
            docs=["General course info."],
            metas=[{"course_title": "Course Beta"}],  # no lesson_number key
        )
        store = make_store(results)
        tool = CourseSearchTool(store)
        result = tool.execute(query="info")
        assert "[Course Beta]" in result
        assert "Lesson" not in result

    def test_source_has_no_lesson(self):
        results = make_results(
            docs=["General course info."],
            metas=[{"course_title": "Course Beta"}],
        )
        store = make_store(results)
        tool = CourseSearchTool(store)
        tool.execute(query="info")
        assert tool.last_sources == ["Course Beta"]
