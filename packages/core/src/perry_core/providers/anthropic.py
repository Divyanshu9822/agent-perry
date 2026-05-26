"""Anthropic Claude provider — raw HTTP, no SDK dependency."""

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

_BASE_URL = "https://api.anthropic.com"
_API_VERSION = "2023-06-01"


class AnthropicProvider(BaseProvider):

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        if 'api_key' not in config:
            raise ValueError("Anthropic requires 'api_key' in config")

    def _headers(self) -> Dict[str, str]:
        headers = {
            "x-api-key": self.config['api_key'],
            "anthropic-version": _API_VERSION,
            "content-type": "application/json",
        }
        if self.config.get('thinking_budget', 0) > 0:
            # Required for thinking interleaved with tool calls.
            headers["anthropic-beta"] = "interleaved-thinking-2025-05-14"
        return headers

    async def create_message(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[ToolSchemaInput]] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        thinking_budget = self.config.get('thinking_budget', 0)

        info = self.get_model_info()
        payload: Dict[str, Any] = {
            "model": self.config['model'],
            "max_tokens": info.get('max_output_tokens') or 32_000,
            # Anthropic requires temperature=1 when thinking is enabled.
            "temperature": 1 if thinking_budget > 0 else self.config.get('temperature', 0),
            "system": self._format_system_prompt(system_prompt),
            "messages": self._convert_messages_with_cache(messages),
            "stream": True,
        }

        if thinking_budget > 0:
            payload['thinking'] = {'type': 'enabled', 'budget_tokens': thinking_budget}

        if tools:
            payload['tools'] = self._format_tools(tools)

        # Per-request state — local vars avoid leakage across concurrent calls.
        usage_data: Dict[str, int] = {
            'input_tokens': 0, 'output_tokens': 0,
            'cache_read': 0, 'cache_write': 0,
        }
        current_tools: Dict[int, Dict] = {}
        current_thinking: Dict[int, Dict] = {}

        def _status_handler(code: int) -> Optional[BaseException]:
            if code == 529:
                return RetriableError("Service overloaded", retry_after=30)
            return None

        async for event in self._post_sse(
            f"{_BASE_URL}/v1/messages",
            headers=self._headers(),
            payload=payload,
            api_name="Anthropic",
            extra_status_handler=_status_handler,
        ):
            async for chunk in self._parse_event(
                event, usage_data, current_tools, current_thinking
            ):
                yield chunk

    async def _parse_event(
        self,
        event: Dict,
        usage_data: Dict,
        current_tools: Dict[int, Dict],
        current_thinking: Dict[int, Dict],
    ) -> AsyncGenerator[StreamChunk, None]:
        event_type = event.get('type')

        if event_type == 'message_start':
            usage = event.get('message', {}).get('usage', {})
            usage_data['input_tokens'] = usage.get('input_tokens', 0)
            usage_data['cache_read'] = usage.get('cache_read_input_tokens', 0)
            usage_data['cache_write'] = usage.get('cache_creation_input_tokens', 0)

        elif event_type == 'content_block_start':
            block = event.get('content_block', {})
            block_type = block.get('type')
            index = event.get('index', 0)

            if block_type == 'thinking':
                current_thinking[index] = {'reasoning': '', 'signature': None}

            elif block_type == 'tool_use':
                current_tools[index] = {
                    'id': block.get('id', ''),
                    'name': block.get('name', ''),
                }
                yield ToolCallChunk(
                    tool_id=block.get('id', ''),
                    tool_name=block.get('name', ''),
                    arguments="",
                    block_index=index,
                )

        elif event_type == 'content_block_delta':
            delta = event.get('delta', {})
            delta_type = delta.get('type')
            index = event.get('index', 0)

            if delta_type == 'text_delta':
                yield TextChunk(text=delta.get('text', ''), block_index=index)

            elif delta_type == 'thinking_delta' and index in current_thinking:
                text = delta.get('thinking', '')
                current_thinking[index]['reasoning'] += text
                yield ThinkingChunk(reasoning=text, signature=None, block_index=index)

            elif delta_type == 'signature_delta' and index in current_thinking:
                sig = delta.get('signature', '')
                current_thinking[index]['signature'] = sig
                yield ThinkingChunk(reasoning='', signature=sig, block_index=index)

            elif delta_type == 'input_json_delta' and index in current_tools:
                tool = current_tools[index]
                yield ToolCallChunk(
                    tool_id=tool['id'],
                    tool_name=tool['name'],
                    arguments=delta.get('partial_json', ''),
                    block_index=index,
                )

        elif event_type == 'content_block_stop':
            index = event.get('index')
            current_thinking.pop(index, None)
            current_tools.pop(index, None)

        elif event_type == 'message_delta':
            usage = event.get('usage', {})
            usage_data['output_tokens'] = usage.get('output_tokens', 0)
            # Normalise Anthropic's lowercase `max_tokens` to FINISH_MAX_TOKENS
            # so the agent's truncation check works the same as for Gemini.
            stop_reason = (event.get('delta') or {}).get('stop_reason', '') or ''
            if stop_reason == 'max_tokens':
                stop_reason = FINISH_MAX_TOKENS
            yield UsageChunk(
                input_tokens=usage_data['input_tokens'],
                output_tokens=usage_data['output_tokens'],
                cache_read_tokens=usage_data['cache_read'],
                cache_write_tokens=usage_data['cache_write'],
                total_cost=self._cost(
                    input_tokens=usage_data['input_tokens'],
                    output_tokens=usage_data['output_tokens'],
                    cache_read_tokens=usage_data['cache_read'],
                    cache_write_tokens=usage_data['cache_write'],
                ),
                finish_reason=stop_reason,
            )

        elif event_type == 'error':
            error = event.get('error', {})
            if error.get('type') == 'overloaded_error':
                raise RetriableError("Service overloaded", retry_after=30)
            raise ProviderError(f"Anthropic stream error: {error.get('message')}")

    def _convert_messages_with_cache(self, messages: List[Dict]) -> List[Dict]:
        """Map internal blocks to Anthropic format; cache the last 2 user messages."""
        anthropic_msgs = []
        user_msg_indices: List[int] = []

        for msg in messages:
            role = msg['role']
            if role == 'system':
                continue

            content = []
            for block in msg.get('content', []):
                btype = block['type']

                if btype == 'text':
                    content.append({'type': 'text', 'text': block['text']})

                elif btype == 'image':
                    content.append({'type': 'image', 'source': block['source']})

                elif btype == 'thinking':
                    # Anthropic requires thinking blocks to be sent back when
                    # the same assistant turn also contains tool calls.
                    has_tool_calls = any(
                        b.get('type') == 'tool_call' for b in msg.get('content', [])
                    )
                    if has_tool_calls and block.get('signature'):
                        content.append({
                            'type': 'thinking',
                            'thinking': block['reasoning'],
                            'signature': block['signature'],
                        })

                elif btype == 'tool_call':
                    try:
                        args = (
                            json.loads(block['arguments'])
                            if isinstance(block['arguments'], str)
                            else block['arguments']
                        )
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    content.append({
                        'type': 'tool_use',
                        'id': block['tool_id'],
                        'name': block['tool_name'],
                        'input': args,
                    })

                elif btype == 'tool_result':
                    content.append({
                        'type': 'tool_result',
                        'tool_use_id': block['tool_id'],
                        'content': block['content'],
                    })

            anthropic_msgs.append({'role': role, 'content': content})
            if role == 'user':
                user_msg_indices.append(len(anthropic_msgs) - 1)

        for idx in user_msg_indices[-2:]:
            msg_content = anthropic_msgs[idx].get('content', [])
            if msg_content:
                msg_content[-1]['cache_control'] = {'type': 'ephemeral'}

        return anthropic_msgs

    def _format_system_prompt(self, system_prompt: str) -> List[Dict]:
        return [{
            'type': 'text',
            'text': system_prompt,
            'cache_control': {'type': 'ephemeral'},
        }]

    def _format_tools(self, tools: List[ToolSchemaInput]) -> List[Dict]:
        return [
            {
                'name': t['name'],
                'description': t['description'],
                'input_schema': t['parameters'],
            }
            for t in tools
        ]

    def get_model_info(self) -> Dict[str, Any]:
        if self._model_info_cache is not None:
            return self._model_info_cache

        model_id = self.config['model']
        info = self._litellm_info(model_id, f"anthropic/{model_id}")

        self._model_info_cache = {
            "model_id": model_id,
            "context_window": info.get("context_window") or 200_000,
            "max_output_tokens": info.get("max_output_tokens") or 32_000,
            "input_price_per_million": info.get("input_price_per_million") or 3.0,
            "output_price_per_million": info.get("output_price_per_million") or 15.0,
            "cache_read_price_per_million": info.get("cache_read_price_per_million") or 0.30,
            "cache_write_price_per_million": info.get("cache_write_price_per_million") or 3.75,
            "supports_tools": info.get("supports_tools", True),
            "supports_thinking": bool(self.config.get("thinking_budget")),
        }
        return self._model_info_cache
