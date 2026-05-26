"""Gemini provider — raw HTTP, no google-genai SDK dependency."""

import json
import logging
from typing import AsyncGenerator, List, Dict, Any, Optional

from .base import BaseProvider, ToolSchemaInput
from perry_core.providers.chunks import (
    StreamChunk,
    TextChunk,
    ThinkingChunk,
    ToolCallChunk,
    UsageChunk,
)
from perry_core.utils.errors import ProviderError

logger = logging.getLogger(__name__)

_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Keys Gemini's function-calling API rejects outright.
_GEMINI_UNSUPPORTED_KEYS = {
    "additionalProperties", "$schema", "$id", "$ref",
    "exclusiveMinimum", "exclusiveMaximum",
}


def _sanitize_schema_for_gemini(schema: Any) -> Any:
    """Strip JSON-schema constructs Gemini can't parse; convert nullable form.

    - `type: [X, "null"]` becomes `type: X, nullable: true`.
    - True union types (no null) collapse to the first type with a warning —
      Gemini can't express unions, so this is lossy.
    """
    if isinstance(schema, list):
        return [_sanitize_schema_for_gemini(s) for s in schema]
    if not isinstance(schema, dict):
        return schema

    out: Dict[str, Any] = {}
    for key, value in schema.items():
        if key in _GEMINI_UNSUPPORTED_KEYS:
            continue
        if key == "type" and isinstance(value, list):
            non_null = [t for t in value if t != "null"]
            if len(non_null) < len(value):
                out["nullable"] = True
            if not non_null:
                out["type"] = "string"
            elif len(non_null) == 1:
                out["type"] = non_null[0]
            else:
                logger.warning(
                    f"Gemini schema sanitizer: dropping union type {value} → {non_null[0]}"
                )
                out["type"] = non_null[0]
            continue
        out[key] = _sanitize_schema_for_gemini(value)
    return out


class GeminiProvider(BaseProvider):
    """Gemini provider supporting direct API and Vertex AI endpoints."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        is_vertex = config.get('is_vertex', False)
        if is_vertex:
            if 'project_id' not in config or 'region' not in config:
                raise ValueError("Vertex AI Gemini requires 'project_id' and 'region'")
        elif 'api_key' not in config:
            raise ValueError("Gemini requires 'api_key' in config")

        self._creds = None

    def _stream_url(self) -> str:
        model = self.config['model']
        if self.config.get('is_vertex', False):
            project = self.config['project_id']
            region = self.config['region']
            return (
                f"https://{region}-aiplatform.googleapis.com/v1/projects/{project}"
                f"/locations/{region}/publishers/google/models/{model}"
                f":streamGenerateContent?alt=sse"
            )
        return f"{_GEMINI_BASE}/models/{model}:streamGenerateContent?alt=sse"

    def _headers(self) -> Dict[str, str]:
        if self.config.get('is_vertex', False):
            return {
                "Authorization": f"Bearer {self._get_vertex_token()}",
                "content-type": "application/json",
            }
        return {
            "x-goog-api-key": self.config['api_key'],
            "content-type": "application/json",
        }

    def _get_vertex_token(self) -> str:
        """Refresh or fetch an OAuth token for Vertex AI."""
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
                "google-auth is required for Vertex AI Gemini. "
                "Install it: pip install google-auth"
            )
        except Exception as e:
            raise ProviderError(f"Vertex AI authentication failed: {e}")

    def _is_gemini3(self) -> bool:
        # Gemini 3.x uses thinkingLevel; Gemini 2.5 uses thinkingBudget.
        return 'gemini-3' in self.config['model'].lower()

    async def create_message(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[ToolSchemaInput]] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        info = self.get_model_info()
        gen_config: Dict[str, Any] = {
            "temperature": self.config.get('temperature', 1.0),
            "maxOutputTokens": info.get('max_output_tokens') or 32_000,
        }

        thinking_cfg = self._build_thinking_config()
        if thinking_cfg:
            gen_config["thinkingConfig"] = thinking_cfg

        payload: Dict[str, Any] = {
            "contents": self._convert_messages(messages),
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": gen_config,
        }

        if tools:
            payload["tools"] = [{"functionDeclarations": self._format_tools(tools)}]
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}

        # Gemini doesn't expose block indices; count each emitted part as
        # its own block, but collapse consecutive `thought=True` parts into
        # one thinking block (one thought, multiple deltas).
        block_state: Dict[str, Any] = {"counter": -1, "current_thought": None}

        async for data in self._post_sse(
            self._stream_url(),
            headers=self._headers(),
            payload=payload,
            api_name="Gemini",
        ):
            async for chunk in self._parse_response(data, block_state):
                yield chunk

    async def _parse_response(
        self, data: Dict, block_state: Dict[str, Any]
    ) -> AsyncGenerator[StreamChunk, None]:
        candidates = data.get('candidates', [])
        if not candidates:
            return

        candidate = candidates[0]
        content = candidate.get('content', {})
        parts = content.get('parts') or []
        response_id = data.get('responseId', '')

        for part in parts:
            is_thought = part.get('thought', False)
            text = part.get('text', '')
            fn_call = part.get('functionCall')
            signature = part.get('thoughtSignature')

            if is_thought:
                if block_state['current_thought'] is None:
                    block_state['counter'] += 1
                    block_state['current_thought'] = block_state['counter']
                yield ThinkingChunk(
                    reasoning=text,
                    signature=signature,
                    block_index=block_state['current_thought'],
                )
                continue

            block_state['current_thought'] = None

            if fn_call:
                block_state['counter'] += 1
                args = fn_call.get('args', {})
                yield ToolCallChunk(
                    tool_id=fn_call.get('id') or response_id,
                    tool_name=fn_call.get('name', ''),
                    arguments=json.dumps(args),
                    signature=signature,
                    block_index=block_state['counter'],
                )
            elif text or signature:
                # Gemini 3.x parks the response signature on a trailing
                # `text=""` part; keep the block so the signature survives
                # for thinking continuity on the next turn.
                block_state['counter'] += 1
                yield TextChunk(
                    text=text,
                    signature=signature,
                    block_index=block_state['counter'],
                )

        usage = data.get('usageMetadata')
        finish_reason = candidate.get('finishReason', '') or ''
        if usage:
            # UsageChunk contract: input_tokens is the UNCACHED portion.
            # Gemini's `promptTokenCount` is total and already includes
            # `cachedContentTokenCount`, so subtract.
            prompt = usage.get('promptTokenCount', 0) or 0
            cached = usage.get('cachedContentTokenCount', 0) or 0
            output = usage.get('candidatesTokenCount', 0) or 0
            thoughts = usage.get('thoughtsTokenCount', 0) or 0
            yield UsageChunk(
                input_tokens=max(prompt - cached, 0),
                output_tokens=output,
                cache_read_tokens=cached,
                thoughts_token_count=thoughts,
                # Gemini bills thinking at the output rate, so fold thoughts
                # into output_tokens for cost computation.
                total_cost=self._cost(
                    input_tokens=max(prompt - cached, 0),
                    output_tokens=output + thoughts,
                    cache_read_tokens=cached,
                ),
                finish_reason=finish_reason,
            )

    def _convert_messages(self, messages: List[Dict]) -> List[Dict]:
        """Map internal blocks to Gemini `contents`, preserving per-block signatures."""
        contents = []

        for msg in messages:
            role = msg['role']
            if role == 'system':
                continue

            gemini_role = 'user' if role == 'user' else 'model'

            parts = []
            for block in msg.get('content', []):
                btype = block.get('type')

                if btype == 'text':
                    part: Dict[str, Any] = {'text': block['text']}
                    # Gemini 3.x parks the response signature on a trailing
                    # `text=""` part; surface it back on the same part.
                    if block.get('signature') and gemini_role == 'model':
                        part['thoughtSignature'] = block['signature']
                    parts.append(part)

                elif btype == 'image':
                    parts.append({'inlineData': block['source']})

                elif btype == 'thinking':
                    part = {
                        'text': block['reasoning'],
                        'thought': True,
                    }
                    if block.get('signature'):
                        part['thoughtSignature'] = block['signature']
                    parts.append(part)

                elif btype == 'tool_call':
                    args = block['arguments']
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}

                    fn_part: Dict[str, Any] = {
                        'functionCall': {
                            'name': block['tool_name'],
                            'args': args,
                        }
                    }
                    if block.get('tool_id'):
                        fn_part['functionCall']['id'] = block['tool_id']

                    if block.get('signature') and gemini_role == 'model':
                        fn_part['thoughtSignature'] = block['signature']

                    parts.append(fn_part)

                elif btype == 'tool_result':
                    parts.append({
                        'functionResponse': {
                            'id': block.get('tool_id', ''),
                            'name': block.get('tool_name', 'unknown'),
                            'response': {'result': block['content']},
                        }
                    })

            if parts:
                contents.append({'role': gemini_role, 'parts': parts})

        return contents

    def _build_thinking_config(self) -> Optional[Dict]:
        """Build the Gemini thinking config — budget for 2.5, level for 3.x."""
        thinking_budget = self.config.get('thinking_budget', 0)
        thinking_level = self.config.get('thinking_level')

        if not thinking_budget and not thinking_level:
            return None

        cfg: Dict[str, Any] = {'includeThoughts': True}

        if self._is_gemini3():
            if thinking_level:
                cfg['thinkingLevel'] = thinking_level.lower()
            else:
                if thinking_budget >= 16000:
                    cfg['thinkingLevel'] = 'high'
                elif thinking_budget >= 8000:
                    cfg['thinkingLevel'] = 'medium'
                elif thinking_budget >= 2000:
                    cfg['thinkingLevel'] = 'low'
                else:
                    cfg['thinkingLevel'] = 'minimal'
        else:
            if thinking_budget:
                cfg['thinkingBudget'] = thinking_budget
            elif thinking_level:
                level_map = {'minimal': 512, 'low': 2048, 'medium': 8192, 'high': 16384}
                cfg['thinkingBudget'] = level_map.get(thinking_level.lower(), 8192)

        return cfg

    def _format_tools(self, tools: List[ToolSchemaInput]) -> List[Dict]:
        return [
            {
                'name': t['name'],
                'description': t['description'],
                'parameters': _sanitize_schema_for_gemini(t['parameters']),
            }
            for t in tools
        ]

    def get_model_info(self) -> Dict[str, Any]:
        if self._model_info_cache is not None:
            return self._model_info_cache

        model_id = self.config['model']
        info = self._litellm_info(model_id, f"gemini/{model_id}")

        self._model_info_cache = {
            "model_id": model_id,
            "context_window": info.get("context_window") or 1_000_000,
            "max_output_tokens": info.get("max_output_tokens") or 32_000,
            "input_price_per_million": info.get("input_price_per_million") or 0.075,
            "output_price_per_million": info.get("output_price_per_million") or 0.30,
            "cache_read_price_per_million": info.get("cache_read_price_per_million") or 0.0,
            "cache_write_price_per_million": info.get("cache_write_price_per_million") or 0.0,
            "supports_tools": info.get("supports_tools", True),
            "supports_thinking": bool(
                self.config.get("thinking_budget") or self.config.get("thinking_level")
            ),
        }
        return self._model_info_cache
