"""Base classes for tools following the Builder pattern.

This mirrors Gemini CLI's tool architecture with:
- ToolInvocation: Validated, ready-to-execute tool call
- ToolBuilder: Interface for building invocations
- DeclarativeTool: Base implementation with validation
- BaseDeclarativeTool: Template method for subclasses
"""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Optional, List, Dict, Any
from pydantic import BaseModel, ValidationError
import jsonschema

from .types import (
    ToolKind,
    ToolResult,
    ToolLocation,
    ToolConfirmationDetails,
    FunctionDeclaration,
    ToolError,
    ToolErrorType,
)

TParams = TypeVar('TParams', bound=BaseModel)
TResult = TypeVar('TResult', bound=ToolResult)


class ToolInvocation(ABC, Generic[TParams, TResult]):
    """A validated, ready-to-execute tool call."""

    def __init__(self, params: TParams):
        self._params = params

    @property
    def params(self) -> TParams:
        return self._params

    @abstractmethod
    def get_description(self) -> str:
        """Human-readable description of the pending operation."""
        pass

    def tool_locations(self) -> List[ToolLocation]:
        """Filesystem locations this invocation will affect."""
        return []

    async def should_confirm_execute(self) -> Optional[ToolConfirmationDetails]:
        """Return confirmation details if user approval is required, else None."""
        return None

    @abstractmethod
    async def execute(self) -> TResult:
        pass


class ToolBuilder(ABC, Generic[TParams, TResult]):
    """Validates raw params and builds invocations."""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def display_name(self) -> str:
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        pass

    @property
    @abstractmethod
    def kind(self) -> ToolKind:
        pass

    @property
    @abstractmethod
    def schema(self) -> FunctionDeclaration:
        pass

    @abstractmethod
    def build(self, params: Dict[str, Any]) -> ToolInvocation[TParams, TResult]:
        """Validate params and return a ready-to-execute invocation.

        Raises:
            ValueError: If validation fails.
        """
        pass

    async def build_and_execute(self, params: Dict[str, Any]) -> TResult:
        invocation = self.build(params)
        return await invocation.execute()


class DeclarativeTool(ToolBuilder[TParams, TResult], ABC):
    """Tool builder with JSON-schema-driven param validation."""

    def __init__(
        self,
        name: str,
        display_name: str,
        description: str,
        kind: ToolKind,
        parameter_schema: Dict[str, Any],
        params_model: type[TParams],
    ):
        self._name = name
        self._display_name = display_name
        self._description = description
        self._kind = kind
        self._parameter_schema = parameter_schema
        self._params_model = params_model
    
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def display_name(self) -> str:
        return self._display_name
    
    @property
    def description(self) -> str:
        return self._description
    
    @property
    def kind(self) -> ToolKind:
        return self._kind
    
    @property
    def schema(self) -> FunctionDeclaration:
        return FunctionDeclaration(
            name=self.name,
            description=self.description,
            parametersJsonSchema=self._parameter_schema,
        )
    
    def validate_params(self, params: Dict[str, Any]) -> Optional[str]:
        """Return an error message if params fail validation, else None."""
        try:
            jsonschema.validate(params, self._parameter_schema)
        except jsonschema.ValidationError as e:
            return f"Schema validation failed: {e.message}"
        return self._validate_value_constraints(params)

    def _validate_value_constraints(self, params: Dict[str, Any]) -> Optional[str]:
        """Subclass hook for value-level validation after schema passes."""
        return None

    @abstractmethod
    def build(self, params: Dict[str, Any]) -> ToolInvocation[TParams, TResult]:
        pass


class BaseDeclarativeTool(DeclarativeTool[TParams, TResult]):
    """DeclarativeTool whose build() delegates to ``create_invocation``."""

    def build(self, params: Dict[str, Any]) -> ToolInvocation[TParams, TResult]:
        error = self.validate_params(params)
        if error:
            raise ValueError(error)

        try:
            validated_params = self._params_model(**params)
        except ValidationError as e:
            raise ValueError(f"Parameter validation failed: {e}")

        return self.create_invocation(validated_params)

    @abstractmethod
    def create_invocation(self, params: TParams) -> ToolInvocation[TParams, TResult]:
        """Subclass hook returning the concrete invocation."""
        pass

    async def validate_build_and_execute(self, params: Dict[str, Any]) -> ToolResult:
        """Build and execute, returning errors as ToolResults instead of raising."""
        try:
            invocation = self.build(params)
            return await invocation.execute()
        except ValueError as e:
            return ToolResult(
                llm_content=f"Error: Invalid parameters. {str(e)}",
                return_display=str(e),
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.INVALID_PARAMS,
                ),
            )
        except Exception as e:
            return ToolResult(
                llm_content=f"Error: Tool execution failed. {str(e)}",
                return_display=str(e),
                error=ToolError(
                    message=str(e),
                    type=ToolErrorType.EXECUTION_FAILED,
                ),
            )
