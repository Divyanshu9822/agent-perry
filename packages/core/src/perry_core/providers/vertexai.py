"""Vertex AI provider for OpenAI-compatible Vertex models (e.g. Kimi K2)."""

import json
import logging
from typing import AsyncGenerator, List, Dict, Any, Optional

from .base import BaseProvider, ToolSchemaInput
from perry_core.providers.chunks import (
    FINISH_MAX_TOKENS,
    StreamChunk,
    TextChunk,
    ThinkingChunk,
    ToolCallChunk,
    UsageChunk,
)
from perry_core.utils.errors import ProviderError, RetriableError

logger = logging.getLogger(__name__)


class VertexAIProvider(BaseProvider):

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        if 'project_id' not in config:
            raise ValueError("VertexAI requires 'project_id' in config")

        self.project_id = config['project_id']
        self.location = config.get('location', 'global')
        endpoint = config.get('endpoint', 'aiplatform.googleapis.com')

        self.api_url = (
            f"https://{endpoint}/v1beta1/projects/{self.project_id}"
            f"/locations/{self.location}/endpoints/openapi/chat/completions"
        )

        self._creds = None

    def _get_access_token(self) -> str:
        """Return a valid OAuth2 token via google-auth, refreshing if needed."""
        try:
            import google.auth
            from google.auth.transport.requests import Request as GoogleRequest

            if self._creds is None:
                self._creds, _ = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )

            if not self._creds.valid:
                self._creds.refresh(GoogleRequest())

            return self._creds.token

        except ImportError:
            raise ProviderError(
                "google-auth is required for Vertex AI. "
                "Install it: pip install google-auth"
            )
        except Exception as e:
            raise ProviderError(f"Vertex AI authentication failed: {e}")

    async def create_message(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[ToolSchemaInput]] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        info = self.get_model_info()
        payload: Dict[str, Any] = {
            "model": self.config['model'],
            "messages": self._convert_messages(system_prompt, messages),
            "temperature": self.config.get('temperature', 0),
            "max_tokens": info.get('max_output_tokens') or 32_000,
            "stream": True,
        }

        if tools:
            payload['tools'] = self._format_tools(tools)
            payload['tool_choice'] = 'auto'

        try:
            token = self._get_access_token()
        except ProviderError:
            raise

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        current_tool_calls: Dict[int, Dict] = {}
        usage_data = {'input_tokens': 0, 'output_tokens': 0}

        def _status_handler(code: int) -> Optional[BaseException]:
            if code in (401, 403):
                # Invalidate cached creds so the next call refreshes.
                self._creds = None
                return ProviderError(
                    f"Authentication error ({code}). "
                    "Run: gcloud auth application-default login"
                )
            if code >= 500:
                return RetriableError(
                    f"Server error: {code}", retry_after=30,
                )
            return None

        async for data in self._post_sse(
            self.api_url,
            headers=headers,
            payload=payload,
            api_name="Vertex AI",
            extra_status_handler=_status_handler,
            done_sentinel="[DONE]",
        ):
            async for chunk in self._parse_chunk(
                data, current_tool_calls, usage_data
            ):
                yield chunk

    async def _parse_chunk(
        self,
        data: Dict,
        current_tool_calls: Dict[int, Dict],
        usage_data: Dict,
    ) -> AsyncGenerator[StreamChunk, None]:
        # Some Vertex MaaS endpoints (Kimi K2, Qwen) emit `usage` in a final
        # chunk with empty `choices`, with `finish_reason` arriving on the
        # preceding chunk. Stash it so the trailing usage can attach it.
        if 'choices' not in data or not data['choices']:
            usage = data.get('usage')
            if usage:
                pending = usage_data.pop('pending_finish_reason', '')
                async for c in self._emit_usage(usage, finish_reason=pending):
                    yield c
            return

        choice = data['choices'][0]
        delta = choice.get('delta', {})

        reasoning = delta.get('reasoning_content')
        if reasoning:
            yield ThinkingChunk(reasoning=reasoning)

        content = delta.get('content')
        if content:
            yield TextChunk(text=content)

        tool_calls = delta.get('tool_calls')
        if tool_calls:
            for tc in tool_calls:
                index = tc.get('index', 0)
                if index not in current_tool_calls:
                    current_tool_calls[index] = {'id': '', 'name': '', 'arguments': ''}

                if tc.get('id'):
                    current_tool_calls[index]['id'] = tc['id']

                fn = tc.get('function', {})
                if fn.get('name'):
                    current_tool_calls[index]['name'] = fn['name']
                if fn.get('arguments'):
                    current_tool_calls[index]['arguments'] += fn['arguments']

                if current_tool_calls[index]['id']:
                    yield ToolCallChunk(
                        tool_id=current_tool_calls[index]['id'],
                        tool_name=current_tool_calls[index]['name'],
                        arguments=fn.get('arguments', ''),
                    )

        usage = data.get('usage')
        # OpenAI-compatible streams use lowercase "length" for output-token
        # truncation; normalise to FINISH_MAX_TOKENS for parity.
        finish = choice.get('finish_reason') or ''
        if finish == 'length':
            finish = FINISH_MAX_TOKENS
        if usage:
            async for c in self._emit_usage(usage, finish_reason=finish):
                yield c
        elif finish:
            usage_data['pending_finish_reason'] = finish

    async def _emit_usage(
        self,
        usage: Dict,
        finish_reason: str,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Emit a UsageChunk from an OpenAI-style usage dict."""
        prompt = usage.get('prompt_tokens', 0) or 0
        completion = usage.get('completion_tokens', 0) or 0
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
        input_uncached = max(prompt - cached, 0)
        yield UsageChunk(
            input_tokens=input_uncached,
            output_tokens=completion,
            cache_read_tokens=cached,
            total_cost=self._cost(
                input_tokens=input_uncached,
                output_tokens=completion,
                cache_read_tokens=cached,
            ),
            finish_reason=finish_reason,
        )

    def _convert_messages(self, system_prompt: str, messages: List[Dict]) -> List[Dict]:
        """Map internal blocks to OpenAI-compatible messages."""
        result: List[Dict] = []

        if system_prompt:
            result.append({'role': 'system', 'content': system_prompt})

        for msg in messages:
            role = msg['role']
            if role == 'system':
                continue

            if role == 'assistant':
                text_parts: List[str] = []
                tool_calls: List[Dict] = []

                for block in msg.get('content', []):
                    btype = block.get('type')
                    if btype == 'text':
                        text_parts.append(block['text'])
                    elif btype == 'tool_call':
                        args = block['arguments']
                        if not isinstance(args, str):
                            args = json.dumps(args)
                        tool_calls.append({
                            'id': block['tool_id'],
                            'type': 'function',
                            'function': {
                                'name': block['tool_name'],
                                'arguments': args,
                            },
                        })

                assistant_msg: Dict[str, Any] = {'role': 'assistant'}
                if text_parts:
                    assistant_msg['content'] = '\n'.join(text_parts)
                if tool_calls:
                    assistant_msg['tool_calls'] = tool_calls
                result.append(assistant_msg)

            elif role == 'user':
                text_parts = []
                tool_results: List[Dict] = []

                for block in msg.get('content', []):
                    btype = block.get('type')
                    if btype == 'text':
                        text_parts.append(block['text'])
                    elif btype == 'image':
                        text_parts.append(f"[Image: {block.get('source', '')}]")
                    elif btype == 'tool_result':
                        tool_results.append({
                            'role': 'tool',
                            'tool_call_id': block['tool_id'],
                            'content': block['content'],
                        })

                if text_parts:
                    result.append({'role': 'user', 'content': '\n'.join(text_parts)})
                result.extend(tool_results)

        return result

    def _format_tools(self, tools: List[ToolSchemaInput]) -> List[Dict]:
        return [
            {
                'type': 'function',
                'function': {
                    'name': t['name'],
                    'description': t['description'],
                    'parameters': t['parameters'],
                },
            }
            for t in tools
        ]

    def get_model_info(self) -> Dict[str, Any]:
        if self._model_info_cache is not None:
            return self._model_info_cache

        model_id = self.config['model']
        info = self._litellm_info(model_id, f"vertex_ai/{model_id}")

        self._model_info_cache = {
            "model_id": model_id,
            "context_window": info.get("context_window") or 128_000,
            "max_output_tokens": info.get("max_output_tokens") or 32_000,
            "input_price_per_million": info.get("input_price_per_million") or 0.60,
            "output_price_per_million": info.get("output_price_per_million") or 2.50,
            "cache_read_price_per_million": info.get("cache_read_price_per_million") or 0.0,
            "cache_write_price_per_million": info.get("cache_write_price_per_million") or 0.0,
            "supports_tools": info.get("supports_tools", True),
            "supports_thinking": bool(
                self.config.get("thinking_budget") or "thinking" in model_id.lower()
            ),
        }
        return self._model_info_cache
