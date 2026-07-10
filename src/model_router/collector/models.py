"""Pydantic v2 data models for OpenRouter and Artificial Analysis APIs."""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class OpenRouterModel(BaseModel):
    """Schema for a single model from the OpenRouter /api/v1/models endpoint."""

    id: str
    name: str
    created: int
    architecture: str | None = None
    context_length: int | None = None
    pricing: dict[str, Any] = Field(default_factory=dict)
    provider: dict[str, Any] = Field(default_factory=dict)


class AAModel(BaseModel):
    """Schema for a single model from the Artificial Analysis /api/v2/language/models endpoint."""

    model_id: str
    provider: str
    coding_index: float | None = None
    output_speed: float | None = None
    ttft: float | None = None
    input_cost: float | None = None
    output_cost: float | None = None


class UnifiedModel(BaseModel):
    """Normalised model record combining data from both sources."""

    id: str
    openrouter_id: str | None = None
    aa_id: str | None = None
    provider: str
    context_length: int | None = None
    coding_index: float | None = None
    speed_tokens_per_sec: float | None = None
    ttft_seconds: float | None = None
    pricing: dict[str, Any] | None = None
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
