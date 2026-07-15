"""
Tests for the FastAPI endpoints in app.py — /api/query, /api/courses,
/api/session/{session_id}, and / — against a mocked RAGSystem.

Mocking strategy:
  - app.py is NOT imported directly. At import time it calls
    app.mount("/", StaticFiles(directory="../frontend", html=True), ...),
    which resolves relative to the process's working directory and raises
    if that directory isn't present - a real risk under pytest, where cwd
    is typically the repo root rather than backend/. To keep these tests
    independent of cwd and the frontend/ directory's existence, the app's
    routes are redefined inline here (same Pydantic models, same handler
    logic, same status codes) wired to a mocked RAGSystem instead of a
    real one. The "/" route is a minimal stand-in for the production
    static-file mount, which isn't exercised by these tests.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from typing import List, Optional

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Inline app factory — mirrors app.py's request/response models and route
# logic exactly, minus the static file mount.
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    source_links: List[Optional[str]] = []
    session_id: str


class CourseStats(BaseModel):
    total_courses: int
    course_titles: List[str]


def create_test_app(rag_system) -> FastAPI:
    app = FastAPI(title="Course Materials RAG System - Test")

    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = request.session_id
            if not session_id:
                session_id = rag_system.session_manager.create_session()

            answer, sources, source_links = rag_system.query(request.query, session_id)

            return QueryResponse(
                answer=answer,
                sources=sources,
                source_links=source_links,
                session_id=session_id,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.delete("/api/session/{session_id}")
    async def delete_session(session_id: str):
        rag_system.session_manager.clear_session(session_id)
        return {"status": "ok"}

    @app.get("/api/courses", response_model=CourseStats)
    async def get_course_stats():
        try:
            analytics = rag_system.get_course_analytics()
            return CourseStats(
                total_courses=analytics["total_courses"],
                course_titles=analytics["course_titles"],
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/")
    async def root():
        # Stand-in for the production StaticFiles mount (not testable here).
        return {"status": "ok"}

    return app


@pytest.fixture
def client(mock_rag_system):
    app = create_test_app(mock_rag_system)
    return TestClient(app)


# ---------------------------------------------------------------------------
# POST /api/query
# ---------------------------------------------------------------------------

class TestQueryEndpoint:
    def test_new_session_created_when_none_provided(self, client, mock_rag_system):
        response = client.post("/api/query", json={"query": "What is semantic search?"})

        assert response.status_code == 200
        mock_rag_system.session_manager.create_session.assert_called_once()
        assert response.json()["session_id"] == "test-session-123"

    def test_existing_session_id_is_reused(self, client, mock_rag_system):
        response = client.post(
            "/api/query",
            json={"query": "What is RAG?", "session_id": "existing-session-1"},
        )

        assert response.status_code == 200
        mock_rag_system.session_manager.create_session.assert_not_called()
        assert response.json()["session_id"] == "existing-session-1"
        mock_rag_system.query.assert_called_once_with("What is RAG?", "existing-session-1")

    def test_response_shape(self, client, mock_rag_system):
        response = client.post("/api/query", json={"query": "What is RAG?"})

        body = response.json()
        assert set(body.keys()) == {"answer", "sources", "source_links", "session_id"}
        assert isinstance(body["answer"], str)
        assert isinstance(body["sources"], list)
        assert isinstance(body["source_links"], list)
        assert isinstance(body["session_id"], str)
        assert body["answer"] == "This is a mocked answer about the course content."
        assert body["sources"] == ["Course Alpha - Lesson 1", "Course Alpha - Lesson 2"]

    def test_rag_system_called_with_correct_args(self, client, mock_rag_system):
        client.post("/api/query", json={"query": "explain embeddings", "session_id": "sess-9"})
        mock_rag_system.query.assert_called_once_with("explain embeddings", "sess-9")

    def test_missing_query_field_returns_422(self, client):
        response = client.post("/api/query", json={"session_id": "sess-1"})
        assert response.status_code == 422

    def test_query_exception_returns_500(self, client, mock_rag_system):
        mock_rag_system.query.side_effect = Exception("vector store unavailable")

        response = client.post("/api/query", json={"query": "anything"})

        assert response.status_code == 500
        assert "vector store unavailable" in response.json()["detail"]


# ---------------------------------------------------------------------------
# GET /api/courses
# ---------------------------------------------------------------------------

class TestCoursesEndpoint:
    def test_returns_200(self, client):
        response = client.get("/api/courses")
        assert response.status_code == 200

    def test_response_shape_reflects_analytics(self, client, mock_rag_system):
        response = client.get("/api/courses")

        body = response.json()
        assert body["total_courses"] == 2
        assert body["course_titles"] == ["Course Alpha", "Course Beta"]

    def test_analytics_exception_returns_500(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.side_effect = Exception("db error")

        response = client.get("/api/courses")

        assert response.status_code == 500
        assert "db error" in response.json()["detail"]


# ---------------------------------------------------------------------------
# DELETE /api/session/{session_id}
# ---------------------------------------------------------------------------

class TestSessionEndpoint:
    def test_returns_ok_status(self, client):
        response = client.delete("/api/session/some-session-id")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_clear_session_called_with_correct_id(self, client, mock_rag_system):
        client.delete("/api/session/abc-123")
        mock_rag_system.session_manager.clear_session.assert_called_once_with("abc-123")


# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------

class TestRootEndpoint:
    def test_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200
