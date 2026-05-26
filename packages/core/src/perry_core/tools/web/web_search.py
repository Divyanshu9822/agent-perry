"""Brave Search API web search."""

import json
import os
from typing import Optional

import httpx
from pydantic import BaseModel, Field

from perry_core.tools.base import (
    BaseDeclarativeTool,
    ToolInvocation,
)
from perry_core.tools.types import (
    ToolKind,
    ToolResult,
    ToolError,
    ToolErrorType,
)


_REQUEST_TIMEOUT = 10.0


class WebSearchParams(BaseModel):
    query: str = Field(description="The search query to look up on the web")
    count: int = Field(
        default=10,
        description="Number of search results to return (default: 10, max: 20)"
    )

    class Config:
        frozen = True


class WebSearchInvocation(ToolInvocation[WebSearchParams, ToolResult]):

    def __init__(self, params: WebSearchParams, api_key: Optional[str] = None):
        super().__init__(params)
        self.api_key = api_key or os.getenv("BRAVE_API_KEY")
        self.base_url = "https://api.search.brave.com/res/v1/web/search"

    def get_description(self) -> str:
        return f"Search web for: {self.params.query} (returning {self.params.count} results)"

    async def execute(self) -> ToolResult:
        if not self.api_key:
            return ToolResult(
                llm_content="Error: Brave Search API key not found. Please set BRAVE_API_KEY environment variable.",
                return_display="❌ API key not configured",
                error=ToolError(
                    message="BRAVE_API_KEY environment variable not set",
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )
        
        try:
            headers = {
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": self.api_key,
            }
            params = {
                "q": self.params.query,
                "count": self.params.count,
            }

            async with httpx.AsyncClient(timeout=_REQUEST_TIMEOUT) as client:
                response = await client.get(
                    self.base_url, headers=headers, params=params,
                )

            if response.status_code != 200:
                return ToolResult(
                    llm_content=(
                        f"Error: Brave Search API returned status code "
                        f"{response.status_code}: {response.text[:500]}"
                    ),
                    return_display=f"❌ API Error: Status {response.status_code}",
                    error=ToolError(
                        message=f"API returned status {response.status_code}",
                        type=ToolErrorType.EXECUTION_FAILED,
                    ),
                )

            data = response.json()

            web_results = data.get("web", {}).get("results", [])

            if not web_results:
                return ToolResult(
                    llm_content=f"No results found for query: {self.params.query}",
                    return_display="ℹ️  No results found",
                )

            llm_content_parts = [f"Web search results for '{self.params.query}':"]
            for idx, result in enumerate(web_results, 1):
                title = result.get("title", "No title")
                description = result.get("description", "No description")
                url = result.get("url", "")

                llm_content_parts.append(
                    f"\n{idx}. {title}\n   URL: {url}\n   {description}"
                )

            llm_content = "\n".join(llm_content_parts)

            display_parts = [f"### 🔍 Search Results for '{self.params.query}'\n"]
            for idx, result in enumerate(web_results, 1):
                title = result.get("title", "No title")
                description = result.get("description", "No description")
                url = result.get("url", "")
                
                display_parts.append(
                    f"**{idx}. [{title}]({url})**\n{description}\n"
                )
            
            return_display = "\n".join(display_parts)
            
            return ToolResult(
                llm_content=llm_content,
                return_display=return_display,
            )
            
        except httpx.TimeoutException:
            return ToolResult(
                llm_content=f"Error: Search request timed out after {_REQUEST_TIMEOUT:.0f} seconds",
                return_display="❌ Request timed out",
                error=ToolError(
                    message="Request timeout",
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )

        except httpx.ConnectError:
            return ToolResult(
                llm_content="Error: Failed to connect to Brave Search API. Check your internet connection.",
                return_display="❌ Connection failed",
                error=ToolError(
                    message="Connection error",
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )

        except httpx.RequestError as e:
            return ToolResult(
                llm_content=f"Error: Request failed: {e}",
                return_display=f"❌ Request error: {e}",
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )

        except (json.JSONDecodeError, ValueError) as e:
            return ToolResult(
                llm_content=f"Error: Failed to parse JSON response: {e}",
                return_display="❌ Invalid response format",
                error=ToolError(
                    message=f"JSON parse error: {e}",
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )

        except Exception as e:
            return ToolResult(
                llm_content=f"Error: Unexpected error during web search: {e}",
                return_display=f"❌ Unexpected error: {e}",
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )


class WebSearchTool(BaseDeclarativeTool[WebSearchParams, ToolResult]):
    """Web search via the Brave Search API."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        
        super().__init__(
            name="web_search",
            display_name="Web Search",
            description="Search the web for information using Brave Search API. Returns web search results with titles, descriptions, and URLs.",
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up on the web",
                    },
                    "count": {
                        "type": "integer",
                        "description": "Number of search results to return (default: 10, max: 20)",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 20,
                    },
                },
                "required": ["query"],
            },
            params_model=WebSearchParams,
        )
    
    def _validate_value_constraints(self, params: dict) -> str | None:
        query = params.get("query", "").strip()
        
        if not query:
            return "Search query cannot be empty"
        
        count = params.get("count", 10)
        if count < 1:
            return "Count must be at least 1"
        if count > 20:
            return "Count cannot exceed 20"
        
        return None
    
    def create_invocation(self, params: WebSearchParams) -> ToolInvocation:
        return WebSearchInvocation(params, api_key=self.api_key)
