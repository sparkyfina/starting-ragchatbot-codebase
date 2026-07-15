"""
Tests for AIGenerator — verifies correct Anthropic API interactions and
tool dispatching without making real API calls.

Mocking strategy:
  - Patch `anthropic.Anthropic` in the ai_generator module so the client
    is fully mocked before AIGenerator.__init__ runs.
  - Build lightweight mock response objects that mimic the Anthropic SDK's
    Message and ContentBlock shapes (stop_reason, content, type, id, name, input).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import MagicMock, patch, call
import pytest

from ai_generator import AIGenerator


# ---------------------------------------------------------------------------
# Helpers to build mock Anthropic response objects
# ---------------------------------------------------------------------------

def _text_block(text: str) -> MagicMock:
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _tool_use_block(name: str, tool_input: dict, tool_id: str = "tu_001") -> MagicMock:
    block = MagicMock()
    block.type = "tool_use"
    block.name = name
    block.input = tool_input
    block.id = tool_id
    return block


def _response(stop_reason: str, content: list) -> MagicMock:
    resp = MagicMock()
    resp.stop_reason = stop_reason
    resp.content = content
    return resp


# ---------------------------------------------------------------------------
# Fixture: AIGenerator with a mocked Anthropic client
# ---------------------------------------------------------------------------

@pytest.fixture()
def gen_and_client():
    """
    Returns (AIGenerator instance, mock messages.create callable).
    The Anthropic client is patched at the module level so no real HTTP calls
    are made.
    """
    with patch("ai_generator.anthropic.Anthropic") as MockAnthropic:
        mock_client = MagicMock()
        MockAnthropic.return_value = mock_client
        generator = AIGenerator(api_key="test-key", model="claude-test-model")
        yield generator, mock_client.messages.create


# ---------------------------------------------------------------------------
# Test 2a: tool-use path — search_course_content
# ---------------------------------------------------------------------------

class TestToolUsePathSearch:
    def test_execute_tool_called_with_correct_name(self, gen_and_client):
        generator, mock_create = gen_and_client

        tool_block = _tool_use_block(
            name="search_course_content",
            tool_input={"query": "what are embeddings", "course_name": "Alpha"},
        )
        first_resp = _response("tool_use", [tool_block])
        second_resp = _response("end_turn", [_text_block("Embeddings are vectors.")])
        mock_create.side_effect = [first_resp, second_resp]

        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "Mocked tool result"

        result = generator.generate_response(
            query="what are embeddings",
            tools=[{"name": "search_course_content"}],
            tool_manager=tool_manager,
        )

        tool_manager.execute_tool.assert_called_once_with(
            "search_course_content",
            query="what are embeddings",
            course_name="Alpha",
        )

    def test_final_text_returned(self, gen_and_client):
        generator, mock_create = gen_and_client

        tool_block = _tool_use_block("search_course_content", {"query": "embeddings"})
        first_resp = _response("tool_use", [tool_block])
        second_resp = _response("end_turn", [_text_block("Final answer here.")])
        mock_create.side_effect = [first_resp, second_resp]

        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "tool result"

        result = generator.generate_response(
            query="embeddings",
            tools=[{}],
            tool_manager=tool_manager,
        )
        assert result == "Final answer here."

    def test_second_api_call_includes_tool_result(self, gen_and_client):
        generator, mock_create = gen_and_client

        tool_block = _tool_use_block("search_course_content", {"query": "RAG"}, tool_id="tu_42")
        first_resp = _response("tool_use", [tool_block])
        second_resp = _response("end_turn", [_text_block("Done.")])
        mock_create.side_effect = [first_resp, second_resp]

        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "retrieved content"

        generator.generate_response(query="RAG", tools=[{}], tool_manager=tool_manager)

        # The second call's messages should contain the tool result
        second_call_args = mock_create.call_args_list[1]
        messages = second_call_args.kwargs.get("messages") or second_call_args.args[0] if second_call_args.args else second_call_args.kwargs["messages"]
        # Flatten all message content
        all_content = []
        for msg in messages:
            content = msg.get("content", [])
            if isinstance(content, list):
                all_content.extend(content)

        tool_results = [c for c in all_content if isinstance(c, dict) and c.get("type") == "tool_result"]
        assert len(tool_results) == 1
        assert tool_results[0]["tool_use_id"] == "tu_42"
        assert tool_results[0]["content"] == "retrieved content"

    def test_second_api_call_still_has_tools_within_round_cap(self, gen_and_client):
        """With the default 2-round cap, the 2nd call (round 2) still offers
        tools since only 1 round has been consumed - Claude simply chose not
        to use them in this scenario."""
        generator, mock_create = gen_and_client

        tool_block = _tool_use_block("search_course_content", {"query": "test"})
        first_resp = _response("tool_use", [tool_block])
        second_resp = _response("end_turn", [_text_block("Answer.")])
        mock_create.side_effect = [first_resp, second_resp]

        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "content"

        generator.generate_response(query="test", tools=[{"name": "search_course_content"}], tool_manager=tool_manager)

        assert mock_create.call_count == 2
        second_call_kwargs = mock_create.call_args_list[1].kwargs
        assert "tools" in second_call_kwargs


# ---------------------------------------------------------------------------
# Test 2b: direct answer path (no tool use)
# ---------------------------------------------------------------------------

class TestDirectAnswerPath:
    def test_tool_manager_not_called(self, gen_and_client):
        generator, mock_create = gen_and_client

        direct_resp = _response("end_turn", [_text_block("Paris is the capital of France.")])
        mock_create.return_value = direct_resp

        tool_manager = MagicMock()
        result = generator.generate_response(
            query="What is the capital of France?",
            tools=[{}],
            tool_manager=tool_manager,
        )

        tool_manager.execute_tool.assert_not_called()

    def test_returns_direct_text(self, gen_and_client):
        generator, mock_create = gen_and_client

        direct_resp = _response("end_turn", [_text_block("Paris is the capital of France.")])
        mock_create.return_value = direct_resp

        result = generator.generate_response(query="What is the capital of France?")
        assert result == "Paris is the capital of France."

    def test_only_one_api_call_made(self, gen_and_client):
        generator, mock_create = gen_and_client

        mock_create.return_value = _response("end_turn", [_text_block("Answer.")])
        generator.generate_response(query="simple question")

        assert mock_create.call_count == 1


# ---------------------------------------------------------------------------
# Test 2c: tool-use path — get_course_outline
# ---------------------------------------------------------------------------

class TestToolUsePathOutline:
    def test_outline_tool_dispatched_correctly(self, gen_and_client):
        generator, mock_create = gen_and_client

        tool_block = _tool_use_block(
            name="get_course_outline",
            tool_input={"course_name": "RAG Course"},
        )
        first_resp = _response("tool_use", [tool_block])
        second_resp = _response("end_turn", [_text_block("Here is the outline.")])
        mock_create.side_effect = [first_resp, second_resp]

        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "Outline content"

        result = generator.generate_response(
            query="show me the outline",
            tools=[{}],
            tool_manager=tool_manager,
        )

        tool_manager.execute_tool.assert_called_once_with(
            "get_course_outline",
            course_name="RAG Course",
        )
        assert result == "Here is the outline."


# ---------------------------------------------------------------------------
# Test 2d: sequential (multi-round) tool calling
# ---------------------------------------------------------------------------

def _tool_results_in(messages: list) -> list:
    """Flatten every tool_result content block out of a messages list."""
    results = []
    for msg in messages:
        content = msg.get("content", [])
        if isinstance(content, list):
            results.extend(c for c in content if isinstance(c, dict) and c.get("type") == "tool_result")
    return results


class TestSequentialToolCalling:
    def test_two_full_tool_rounds_then_synthesis(self, gen_and_client):
        """Claude looks up a course outline, uses the lesson title it finds to
        search for related content, then answers - the motivating example
        from the requirements."""
        generator, mock_create = gen_and_client

        round1 = _response("tool_use", [
            _tool_use_block("get_course_outline", {"course_name": "Course X"}, tool_id="tu_1"),
        ])
        round2 = _response("tool_use", [
            _tool_use_block("search_course_content", {"query": "vector databases"}, tool_id="tu_2"),
        ])
        round3 = _response("end_turn", [_text_block("Course Y covers the same topic.")])
        mock_create.side_effect = [round1, round2, round3]

        tool_manager = MagicMock()
        tool_manager.execute_tool.side_effect = ["Lesson 4: Vector Databases", "Course Y info"]

        result = generator.generate_response(
            query="Find a course covering the same topic as lesson 4 of Course X",
            tools=[{"name": "get_course_outline"}, {"name": "search_course_content"}],
            tool_manager=tool_manager,
        )

        assert mock_create.call_count == 3
        assert tool_manager.execute_tool.call_args_list == [
            call("get_course_outline", course_name="Course X"),
            call("search_course_content", query="vector databases"),
        ]
        assert result == "Course Y covers the same topic."

        third_call_kwargs = mock_create.call_args_list[2].kwargs
        assert "tools" not in third_call_kwargs

        tool_results = _tool_results_in(third_call_kwargs["messages"])
        assert len(tool_results) == 2
        assert tool_results[0]["tool_use_id"] == "tu_1"
        assert tool_results[1]["tool_use_id"] == "tu_2"

    def test_round_cap_enforced_when_claude_keeps_requesting_tools(self, gen_and_client):
        """If Claude still wants a tool after 2 rounds, a 3rd call is made
        without tools to force a text answer - never a 4th call."""
        generator, mock_create = gen_and_client

        round1 = _response("tool_use", [_tool_use_block("search_course_content", {"query": "a"}, tool_id="tu_1")])
        round2 = _response("tool_use", [_tool_use_block("search_course_content", {"query": "b"}, tool_id="tu_2")])
        round3 = _response("end_turn", [_text_block("Best answer I can give.")])
        mock_create.side_effect = [round1, round2, round3]

        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "some result"

        result = generator.generate_response(
            query="complex question",
            tools=[{"name": "search_course_content"}],
            tool_manager=tool_manager,
        )

        assert mock_create.call_count == 3
        assert tool_manager.execute_tool.call_count == 2
        assert result == "Best answer I can give."

        third_call_kwargs = mock_create.call_args_list[2].kwargs
        assert "tools" not in third_call_kwargs

    def test_tool_execution_error_forces_final_round_without_tools(self, gen_and_client):
        """A failing tool call shouldn't crash the request - Claude should
        see the error and still produce a text answer."""
        generator, mock_create = gen_and_client

        round1 = _response("tool_use", [_tool_use_block("search_course_content", {"query": "x"}, tool_id="tu_1")])
        round2 = _response("end_turn", [_text_block("Sorry, I couldn't find that, but here's what I know.")])
        mock_create.side_effect = [round1, round2]

        tool_manager = MagicMock()
        tool_manager.execute_tool.side_effect = Exception("boom")

        result = generator.generate_response(
            query="search for something",
            tools=[{"name": "search_course_content"}],
            tool_manager=tool_manager,
        )

        assert mock_create.call_count == 2
        assert tool_manager.execute_tool.call_count == 1
        assert result == "Sorry, I couldn't find that, but here's what I know."

        second_call_kwargs = mock_create.call_args_list[1].kwargs
        assert "tools" not in second_call_kwargs

        tool_results = _tool_results_in(second_call_kwargs["messages"])
        assert len(tool_results) == 1
        assert "boom" in tool_results[0]["content"]

    def test_multiple_tool_use_blocks_in_single_round(self, gen_and_client):
        """Two tool_use blocks in one response should both execute but only
        consume a single round of the cap."""
        generator, mock_create = gen_and_client

        round1 = _response("tool_use", [
            _tool_use_block("search_course_content", {"course_name": "Alpha", "query": "q"}, tool_id="tu_a"),
            _tool_use_block("search_course_content", {"course_name": "Beta", "query": "q"}, tool_id="tu_b"),
        ])
        round2 = _response("end_turn", [_text_block("Combined answer.")])
        mock_create.side_effect = [round1, round2]

        tool_manager = MagicMock()
        tool_manager.execute_tool.side_effect = ["Alpha result", "Beta result"]

        result = generator.generate_response(
            query="compare Alpha and Beta",
            tools=[{"name": "search_course_content"}],
            tool_manager=tool_manager,
        )

        assert mock_create.call_count == 2
        assert tool_manager.execute_tool.call_args_list == [
            call("search_course_content", course_name="Alpha", query="q"),
            call("search_course_content", course_name="Beta", query="q"),
        ]
        assert result == "Combined answer."

        # Only 1 round was consumed by the 2 simultaneous tool calls, so the
        # cap (2) isn't reached yet and round 2 still offers tools.
        second_call_kwargs = mock_create.call_args_list[1].kwargs
        assert "tools" in second_call_kwargs

        tool_results = _tool_results_in(second_call_kwargs["messages"])
        assert {r["tool_use_id"] for r in tool_results} == {"tu_a", "tu_b"}


# ---------------------------------------------------------------------------
# Test: conversation history is injected into the system prompt
# ---------------------------------------------------------------------------

class TestConversationHistory:
    def test_history_appended_to_system(self, gen_and_client):
        generator, mock_create = gen_and_client
        mock_create.return_value = _response("end_turn", [_text_block("ok")])

        generator.generate_response(
            query="follow-up question",
            conversation_history="User: hello\nAssistant: hi",
        )

        call_kwargs = mock_create.call_args.kwargs
        system = call_kwargs.get("system", "")
        assert "Previous conversation:" in system
        assert "User: hello" in system
