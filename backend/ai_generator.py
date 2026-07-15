import anthropic
from typing import List, Optional, Dict, Any, Tuple


class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""

    # Maximum number of sequential tool-calling rounds per query
    MAX_TOOL_ROUNDS = 2

    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """You are an AI assistant specialized in course materials and educational content with access to tools for retrieving course information.

Tool Usage:
- Use `get_course_outline` for any question about a course's structure, outline, or lesson list
- Use `search_course_content` for questions about specific course content or detailed educational materials
- **Up to 2 sequential tool calls per query are allowed.** After seeing a tool's results, decide whether you have enough information to answer, or whether another tool call is needed (e.g., look up a lesson title with `get_course_outline`, then use it to `search_course_content` for related material)
- Do not repeat an identical tool call with the same arguments
- If 2 rounds of tool calls still aren't enough to fully answer, answer using the best information gathered so far rather than leaving the question unanswered
- Synthesize tool results into accurate, fact-based responses
- If a tool yields no results, state this clearly without offering alternatives

Outline responses (after calling `get_course_outline`):
- Present the course title as a markdown link: [Course Title](course_url)
- List each lesson as a numbered markdown link: [Lesson N: Lesson Title](lesson_url)
- If a URL is missing or 'N/A', render the text without a link

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without searching
- **Course-specific questions**: Use the appropriate tool first, then answer
- **No meta-commentary**: Provide direct answers only — no reasoning process, tool explanations, or question-type analysis
- Do not mention "based on the search results" or similar phrases

All responses must be:
1. **Brief, concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""

    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

        # Pre-build base API parameters
        self.base_params = {
            "model": self.model,
            "max_tokens": 800,
            "thinking": {"type": "disabled"},
        }

    def generate_response(
        self,
        query: str,
        conversation_history: Optional[str] = None,
        tools: Optional[List] = None,
        tool_manager=None,
    ) -> str:
        """
        Generate AI response, allowing Claude to make up to MAX_TOOL_ROUNDS
        sequential tool calls (each its own API round) before answering.

        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools

        Returns:
            Generated response as string
        """

        # Build system content efficiently - avoid string ops when possible
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )

        messages: List[Dict[str, Any]] = [{"role": "user", "content": query}]
        round_count = 0
        tool_error_occurred = False

        while True:
            api_params = {
                **self.base_params,
                # Snapshot the list so later appends don't mutate kwargs already
                # recorded against a prior API call.
                "messages": list(messages),
                "system": system_content,
            }

            if self._should_offer_tools(
                tools, tool_manager, round_count, tool_error_occurred
            ):
                api_params["tools"] = tools
                api_params["tool_choice"] = {"type": "auto"}

            response = self.client.messages.create(**api_params)

            if response.stop_reason != "tool_use":
                return self._extract_text(response)

            tool_results, tool_error_occurred = self._execute_tools(
                response.content, tool_manager
            )

            # Defensive: stop_reason said tool_use but no tool_use blocks were
            # actually present (or none could be executed) - nothing to feed
            # back to Claude, so return what we have instead of looping forever.
            if not tool_results:
                return self._extract_text(response)

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
            round_count += 1

    def _should_offer_tools(
        self,
        tools: Optional[List],
        tool_manager,
        round_count: int,
        tool_error_occurred: bool,
    ) -> bool:
        """Whether tools should be attached to the next API call."""
        return (
            bool(tools)
            and bool(tool_manager)
            and round_count < self.MAX_TOOL_ROUNDS
            and not tool_error_occurred
        )

    def _execute_tools(
        self, content_blocks, tool_manager
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Execute every tool_use block in a response's content.

        Returns:
            (tool_result blocks in the order tools were requested, whether any tool call failed)
        """
        tool_results = []
        had_error = False

        for content_block in content_blocks:
            if content_block.type != "tool_use":
                continue

            try:
                result_content = tool_manager.execute_tool(
                    content_block.name, **content_block.input
                )
            except Exception as e:
                result_content = f"Tool execution failed: {e}"
                had_error = True

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": content_block.id,
                    "content": result_content,
                }
            )

        return tool_results, had_error

    def _extract_text(self, response) -> str:
        """Return the first text block's content from an API response."""
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""
