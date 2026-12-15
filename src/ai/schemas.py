"""Pydantic schemas for structured LLM outputs.

These schemas enforce a consistent response shape across all models.
The benchmark record schema matches the fields required by the project spec.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ValidationStatus(str, Enum):
    """Validation outcome for a model response."""

    VALID = "valid"
    INVALID_JSON = "invalid_json"
    SCHEMA_INVALID = "schema_invalid"
    MISSING_FIELDS = "missing_fields"
    TYPE_ERROR = "type_error"
    EMPTY_RESPONSE = "empty_response"
    MODEL_ERROR = "model_error"


class ModelAnswer(BaseModel):
    """The user-facing answer content a model must produce.

    `reasoning_summary` is a short explanation for the user. It must NOT contain
    private/internal chain-of-thought.
    """

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., min_length=1, description="Direct answer to the question.")
    summary: str = Field(..., min_length=1, description="Short summary of the answer.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model self-reported confidence from 0.0 to 1.0.",
    )
    reasoning_summary: str = Field(
        ...,
        min_length=1,
        description="Brief user-facing explanation of how the answer was derived.",
    )

    @field_validator("answer", "summary", "reasoning_summary")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty.")
        return cleaned


class BenchmarkRecord(BaseModel):
    """Full benchmark record for one model response.

    This schema is used for validation, storage, and reporting.
    """

    model_config = ConfigDict(extra="allow")

    question_id: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    answer: str = Field(default="")
    summary: str = Field(default="")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning_summary: str = Field(default="")
    processing_time: float = Field(default=0.0, ge=0.0, description="Seconds.")
    tokens_per_second: float = Field(default=0.0, ge=0.0)
    validation_status: ValidationStatus = Field(default=ValidationStatus.VALID)
    retry_count: int = Field(default=0, ge=0)
    error: Optional[str] = None
    raw_response: Optional[str] = None

    @field_validator("question_id", "model_name")
    @classmethod
    def _strip_ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ID/name cannot be empty.")
        return cleaned


class QAResult(BaseModel):
    """Result returned by the Phase 1/3 question-answering flow."""

    model_config = ConfigDict(extra="allow")

    question: str
    model_name: str
    answer: str
    summary: str = ""
    confidence: float = 0.0
    reasoning_summary: str = ""
    processing_time: float = 0.0
    tokens_per_second: float = 0.0
    validation_status: ValidationStatus = ValidationStatus.VALID
    retry_count: int = 0
    sources: list[dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None
