"""Custom exceptions for LocalAssist.

Using explicit exception types makes failures easier to understand and handle
in the UI, logs, and tests.
"""


class LocalAssistError(Exception):
    """Base exception for the application."""


class ConfigurationError(LocalAssistError):
    """Raised when configuration is missing or invalid."""


class OllamaConnectionError(LocalAssistError):
    """Raised when the local Ollama server cannot be reached."""


class ModelNotFoundError(LocalAssistError):
    """Raised when a requested model is not available in Ollama."""


class ModelGenerationError(LocalAssistError):
    """Raised when a model fails to generate a usable response."""


class DocumentExtractionError(LocalAssistError):
    """Raised when an uploaded document cannot be read or parsed."""


class UnsupportedDocumentError(LocalAssistError):
    """Raised when an uploaded file type is not supported."""


class StructuredOutputError(LocalAssistError):
    """Raised when model output cannot be parsed into the required schema."""


class ValidationRetryExhaustedError(StructuredOutputError):
    """Raised when structured-output retries are exhausted."""


class BenchmarkError(LocalAssistError):
    """Raised for benchmark dataset or execution errors."""
