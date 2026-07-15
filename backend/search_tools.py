from typing import Dict, Any, Optional, List, Protocol
from abc import ABC, abstractmethod
from vector_store import VectorStore, SearchResults


class Tool(ABC):
    """Abstract base class for all tools"""
    
    @abstractmethod
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Execute the tool with given parameters"""
        pass


class CourseSearchTool(Tool):
    """Tool for searching course content with semantic course name matching"""
    
    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources = []
        self.last_source_links: List[Optional[str]] = []
    
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "search_course_content",
            "description": "Search course materials with smart course name matching and lesson filtering",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", 
                        "description": "What to search for in the course content"
                    },
                    "course_name": {
                        "type": "string",
                        "description": "Course title (partial matches work, e.g. 'MCP', 'Introduction')"
                    },
                    "lesson_number": {
                        "type": "integer",
                        "description": "Specific lesson number to search within (e.g. 1, 2, 3)"
                    }
                },
                "required": ["query"]
            }
        }
    
    def execute(self, query: str, course_name: Optional[str] = None, lesson_number: Optional[int] = None) -> str:
        """
        Execute the search tool with given parameters.
        
        Args:
            query: What to search for
            course_name: Optional course filter
            lesson_number: Optional lesson filter
            
        Returns:
            Formatted search results or error message
        """
        
        # Use the vector store's unified search interface
        results = self.store.search(
            query=query,
            course_name=course_name,
            lesson_number=lesson_number
        )
        
        # Handle errors
        if results.error:
            return results.error
        
        # Handle empty results
        if results.is_empty():
            filter_info = ""
            if course_name:
                filter_info += f" in course '{course_name}'"
            if lesson_number:
                filter_info += f" in lesson {lesson_number}"
            return f"No relevant content found{filter_info}."
        
        # Format and return results
        return self._format_results(results)
    
    def _format_results(self, results: SearchResults) -> str:
        """Format search results with course and lesson context"""
        formatted = []
        sources = []
        source_links = []

        for doc, meta in zip(results.documents, results.metadata):
            course_title = meta.get('course_title', 'unknown')
            lesson_num = meta.get('lesson_number')

            header = f"[{course_title}"
            if lesson_num is not None:
                header += f" - Lesson {lesson_num}"
            header += "]"

            source = course_title
            if lesson_num is not None:
                source += f" - Lesson {lesson_num}"
            sources.append(source)

            link = self.store.get_lesson_link(course_title, lesson_num) if lesson_num is not None else None
            source_links.append(link)

            formatted.append(f"{header}\n{doc}")

        # Accumulate rather than overwrite: a single query can now trigger
        # multiple sequential tool-calling rounds (see AIGenerator), and
        # sources from an earlier round shouldn't be dropped when a later
        # round's execute() call runs. RAGSystem.query() resets these via
        # ToolManager.reset_sources() once per query, so accumulation here
        # never leaks across queries.
        self.last_sources.extend(sources)
        self.last_source_links.extend(source_links)

        return "\n\n".join(formatted)

class CourseOutlineTool(Tool):
    """Tool for retrieving a course outline: title, link, and full lesson list"""

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store

    def get_tool_definition(self) -> Dict[str, Any]:
        return {
            "name": "get_course_outline",
            "description": "Retrieve the full outline of a course: its title, course link, and a numbered list of lessons with their titles. Use this for any question about a course's structure, outline, or lesson list.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "course_name": {
                        "type": "string",
                        "description": "Course title to look up (partial matches work, e.g. 'MCP', 'RAG')"
                    }
                },
                "required": ["course_name"]
            }
        }

    def execute(self, course_name: str) -> str:
        outline = self.store.get_course_outline(course_name)
        if not outline:
            return f"No course found matching '{course_name}'."

        lines = [
            f"Course Title: {outline['title']}",
            f"Course Link: {outline['course_link'] or 'N/A'}",
            "",
            "Lessons:"
        ]
        for lesson in outline['lessons']:
            num = lesson.get('lesson_number', '?')
            title = lesson.get('lesson_title', 'Untitled')
            link = lesson.get('lesson_link', '')
            lines.append(f"  Lesson {num}: {title} | Link: {link or 'N/A'}")

        return "\n".join(lines)


class ToolManager:
    """Manages available tools for the AI"""
    
    def __init__(self):
        self.tools = {}
    
    def register_tool(self, tool: Tool):
        """Register any tool that implements the Tool interface"""
        tool_def = tool.get_tool_definition()
        tool_name = tool_def.get("name")
        if not tool_name:
            raise ValueError("Tool must have a 'name' in its definition")
        self.tools[tool_name] = tool

    
    def get_tool_definitions(self) -> list:
        """Get all tool definitions for Anthropic tool calling"""
        return [tool.get_tool_definition() for tool in self.tools.values()]
    
    def execute_tool(self, tool_name: str, **kwargs) -> str:
        """Execute a tool by name with given parameters"""
        if tool_name not in self.tools:
            return f"Tool '{tool_name}' not found"
        
        return self.tools[tool_name].execute(**kwargs)
    
    def get_last_sources(self) -> list:
        for tool in self.tools.values():
            if hasattr(tool, 'last_sources') and tool.last_sources:
                return tool.last_sources
        return []

    def get_last_source_links(self) -> list:
        for tool in self.tools.values():
            if hasattr(tool, 'last_source_links') and tool.last_source_links:
                return tool.last_source_links
        return []

    def reset_sources(self):
        for tool in self.tools.values():
            if hasattr(tool, 'last_sources'):
                tool.last_sources = []
            if hasattr(tool, 'last_source_links'):
                tool.last_source_links = []