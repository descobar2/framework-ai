"""Tests for model schemas — validation, serialization, and defaults."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from model_router.collector.models import AAModel, OpenRouterModel, UnifiedModel


# ── OpenRouterModel ──────────────────────────────────────────────────────────


class TestOpenRouterModel:
    def test_minimal(self) -> None:
        """Succeeds with only required fields."""
        m = OpenRouterModel(id="openai/gpt-4", name="GPT-4", created=1700000000)
        assert m.id == "openai/gpt-4"
        assert m.name == "GPT-4"
        assert m.created == 1700000000
        assert m.architecture is None
        assert m.context_length is None
        assert m.pricing == {}
        assert m.provider == {}

    def test_full(self) -> None:
        m = OpenRouterModel(
            id="openai/gpt-4",
            name="GPT-4",
            created=1700000000,
            architecture="gpt-4",
            context_length=8192,
            pricing={"prompt": 0.03, "completion": 0.06},
            provider={"name": "OpenAI"},
        )
        assert m.architecture == "gpt-4"
        assert m.context_length == 8192
        assert m.pricing["prompt"] == 0.03
        assert m.provider["name"] == "OpenAI"

    def test_missing_required_raises(self) -> None:
        with pytest.raises(ValidationError):
            OpenRouterModel()  # type: ignore[call-arg]

    def test_json_roundtrip(self) -> None:
        original = OpenRouterModel(
            id="openai/gpt-4", name="GPT-4", created=1700000000
        )
        dumped = original.model_dump_json()
        restored = OpenRouterModel.model_validate_json(dumped)
        assert restored == original


# ── AAModel ──────────────────────────────────────────────────────────────────


class TestAAModel:
    def test_minimal(self) -> None:
        """Succeeds with only required fields."""
        m = AAModel(model_id="gpt-4", provider="OpenAI")
        assert m.model_id == "gpt-4"
        assert m.provider == "OpenAI"
        assert m.coding_index is None
        assert m.output_speed is None
        assert m.ttft is None
        assert m.input_cost is None
        assert m.output_cost is None

    def test_full(self) -> None:
        m = AAModel(
            model_id="gpt-4",
            provider="OpenAI",
            coding_index=0.85,
            output_speed=42.5,
            ttft=0.32,
            input_cost=3.0,
            output_cost=6.0,
        )
        assert m.coding_index == 0.85
        assert m.output_speed == 42.5
        assert m.ttft == 0.32
        assert m.input_cost == 3.0
        assert m.output_cost == 6.0

    def test_missing_required_raises(self) -> None:
        with pytest.raises(ValidationError):
            AAModel()  # type: ignore[call-arg]

    def test_json_roundtrip(self) -> None:
        original = AAModel(model_id="gpt-4", provider="OpenAI", coding_index=0.9)
        dumped = original.model_dump_json()
        restored = AAModel.model_validate_json(dumped)
        assert restored == original


# ── UnifiedModel ─────────────────────────────────────────────────────────────


class TestUnifiedModel:
    def test_minimal(self) -> None:
        m = UnifiedModel(id="openai/gpt-4", provider="OpenAI")
        assert m.id == "openai/gpt-4"
        assert m.provider == "OpenAI"
        assert m.openrouter_id is None
        assert m.aa_id is None
        assert m.context_length is None
        assert m.coding_index is None
        assert m.speed_tokens_per_sec is None
        assert m.ttft_seconds is None
        assert m.pricing is None
        assert isinstance(m.last_updated, datetime)

    def test_last_updated_defaults_to_now_utc(self) -> None:
        m = UnifiedModel(id="test", provider="Test")
        now = datetime.now(timezone.utc)
        diff = abs((m.last_updated - now).total_seconds())
        assert diff < 5  # within 5 seconds

    def test_full(self) -> None:
        dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
        m = UnifiedModel(
            id="openai/gpt-4",
            openrouter_id="openai/gpt-4",
            aa_id="gpt-4",
            provider="OpenAI",
            context_length=8192,
            coding_index=0.85,
            speed_tokens_per_sec=42.0,
            ttft_seconds=0.3,
            pricing={"prompt": 3.0, "completion": 6.0},
            last_updated=dt,
        )
        assert m.openrouter_id == "openai/gpt-4"
        assert m.context_length == 8192
        assert m.coding_index == 0.85
        assert m.last_updated == dt

    def test_json_roundtrip(self) -> None:
        original = UnifiedModel(
            id="openai/gpt-4",
            provider="OpenAI",
            coding_index=0.75,
            pricing={"prompt": 3.0},
        )
        dumped = original.model_dump_json()
        restored = UnifiedModel.model_validate_json(dumped)
        assert restored == original
        assert restored.pricing == {"prompt": 3.0}
