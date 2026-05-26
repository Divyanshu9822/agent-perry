"""Abstract base class shared by all LLM providers."""

import json
import logging
from abc import ABC, abstractmethod
from importlib import resources
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, TypedDict

import httpx

from perry_core.providers.chunks import StreamChunk
from perry_core.utils.errors import ProviderError, RetriableError


class ToolSchemaInput(TypedDict):
    """Provider-agnostic tool schema passed to ``create_message(tools=...)``."""
    name: str
    description: str
    parameters: Dict[str, Any]

logger = logging.getLogger(__name__)

_OVERRIDABLE_MODEL_INFO_KEYS = frozenset({
    "context_window",
    "max_output_tokens",
    "input_price_per_million",
    "output_price_per_million",
    "cache_read_price_per_million",
    "cache_write_price_per_million",
})

_MODEL_PRICES: Dict[str, Any] = {}


def _load_model_prices() -> Dict[str, Any]:
    """Load the bundled litellm model-price table; tolerate it being absent."""
    global _MODEL_PRICES
    if _MODEL_PRICES:
        return _MODEL_PRICES
    try:
        with resources.files("perry_core.data").joinpath("model_prices.json").open("r") as f:
            _MODEL_PRICES = json.load(f)
    except (FileNotFoundError, ModuleNotFoundError):
        logger.info("model_prices.json not bundled — run `make prices` for token-cost data")
        _MODEL_PRICES = {}
    except Exception as exc:
        logger.warning("Could not load model_prices.json: %s", exc)
        _MODEL_PRICES = {}
    return _MODEL_PRICES


def _per_million(raw: dict, key: str) -> float:
    return (raw.get(key) or 0.0) * 1_000_000


def _parse_model_entry(raw: dict) -> Dict[str, Any]:
    return {
        "context_window":                raw.get("max_input_tokens") or 0,
        "max_output_tokens":             raw.get("max_output_tokens") or 0,
        "input_price_per_million":       _per_million(raw, "input_cost_per_token"),
        "output_price_per_million":      _per_million(raw, "output_cost_per_token"),
        "cache_read_price_per_million":  _per_million(raw, "cache_read_input_token_cost"),
        "cache_write_price_per_million": _per_million(raw, "cache_creation_input_token_cost"),
        "supports_tools":                raw.get("supports_function_calling", True),
    }


class BaseProvider(ABC):
    """Provider interface: subclasses implement `create_message` and `get_model_info`."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.client = None
        self._model_info_cache: Optional[Dict[str, Any]] = None
        self._validate_config()

    def _validate_config(self) -> None:
        if "model" not in self.config:
            raise ValueError(f"{self.__class__.__name__} requires 'model' in config")

    def _litellm_info(self, *candidates: str) -> Dict[str, Any]:
        """Resolve model metadata: config overrides > bundled prices > empty."""
        prices = _load_model_prices()
        model_data: Dict[str, Any] = {}

        for candidate in candidates:
            raw = prices.get(candidate)
            if raw:
                model_data = _parse_model_entry(raw)
                break

        overrides = {
            k: v
            for k, v in self.config.get("model_info", {}).items()
            if k in _OVERRIDABLE_MODEL_INFO_KEYS and v is not None
        }

        return {**model_data, **overrides}

    @abstractmethod
    async def create_message(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[ToolSchemaInput]] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream a response from the LLM as standardised StreamChunk objects."""

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata with the keys consumed by the agent loop.

        Required keys: model_id, context_window, max_output_tokens,
        input/output/cache_read/cache_write price_per_million,
        supports_tools, supports_thinking.
        """

    def _cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        """Compute USD cost from token counts using this model's pricing.

        Token-field semantics follow the UsageChunk contract: `input_tokens`
        is the uncached portion; cache_read/cache_write are additive.
        Providers that bill thinking at the output rate (e.g. Gemini) pass
        `output_tokens = completion + thoughts`.
        """
        info = self.get_model_info()
        return (
            input_tokens       * info.get('input_price_per_million', 0) / 1_000_000
            + output_tokens    * info.get('output_price_per_million', 0) / 1_000_000
            + cache_read_tokens  * info.get('cache_read_price_per_million', 0) / 1_000_000
            + cache_write_tokens * info.get('cache_write_price_per_million', 0) / 1_000_000
        )

    def _ensure_client(self) -> None:
        """Lazy client initialisation hook for subclasses."""

    async def _post_sse(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        api_name: str,
        extra_status_handler: Optional[Callable[[int], Optional[BaseException]]] = None,
        done_sentinel: Optional[str] = None,
        timeout: float = 120.0,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """POST to an SSE endpoint and yield each ``data: …`` line as a decoded JSON object.

        Default status-code mapping:
          200       → proceed
          429       → RetriableError(retry_after=60)
          other     → ProviderError("<api_name> API error <code>: <body>")

        ``extra_status_handler`` runs first; if it returns an exception
        that exception is raised in place of the default mapping. Use it
        to add provider-specific handling (e.g. Anthropic's 529, Vertex's
        401/403 + 5xx).

        ``done_sentinel`` terminates the stream when a literal-matching
        payload line is seen (e.g. ``[DONE]`` on OpenAI-compatible
        endpoints).
        """
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST", url, headers=headers, json=payload,
                ) as response:
                    if extra_status_handler is not None:
                        err = extra_status_handler(response.status_code)
                        if err is not None:
                            raise err
                    if response.status_code == 429:
                        raise RetriableError("Rate limited", retry_after=60)
                    if response.status_code != 200:
                        body = await response.aread()
                        raise ProviderError(
                            f"{api_name} API error {response.status_code}: {body.decode()}"
                        )

                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        payload_str = line[6:]
                        if done_sentinel is not None and payload_str.strip() == done_sentinel:
                            break
                        try:
                            yield json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue

        except (RetriableError, ProviderError):
            raise
        except httpx.TimeoutException:
            raise RetriableError("Request timeout", retry_after=10)
        except Exception as e:
            raise ProviderError(f"{api_name} API error: {e}")

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(model={self.config.get('model')})"
