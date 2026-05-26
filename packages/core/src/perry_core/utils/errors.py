"""Custom exception types."""


class CodingAgentError(Exception):
    pass


class ProviderError(CodingAgentError):
    pass


class RetriableError(CodingAgentError):
    """Error that should trigger a retry; `retry_after` hints the delay."""

    def __init__(self, message: str, retry_after: float = None):
        super().__init__(message)
        self.retry_after = retry_after


class ToolExecutionError(CodingAgentError):
    pass


class ConfigurationError(CodingAgentError):
    pass


class MessageFormatError(CodingAgentError):
    pass
