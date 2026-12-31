"""Typed data models and curated model identifiers for GMI Cloud."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .exceptions import GMIInvalidResponseError

RoutingMode = Literal["cost", "balanced", "quality"]

VALID_ROUTING_MODES: frozenset[str] = frozenset({"cost", "balanced", "quality"})

MODEL_DEEPSEEK_V4_FLASH = "deepseek-ai/DeepSeek-V4-Flash-0731"
MODEL_DEEPSEEK_V4_PRO = "deepseek-ai/DeepSeek-V4-Pro"
MODEL_KIMI_K3 = "moonshotai/kimi-k3"
MODEL_GLM_5_3_FLASH = "zai-org/GLM-5.3-Flash"
MODEL_QWEN_3_8_MAX = "Qwen/Qwen3.8-Max"

DEFAULT_MODEL_ID = MODEL_DEEPSEEK_V4_FLASH

CURATED_MODELS: tuple[str, ...] = (
    MODEL_DEEPSEEK_V4_FLASH,
    MODEL_DEEPSEEK_V4_PRO,
    MODEL_KIMI_K3,
    MODEL_GLM_5_3_FLASH,
    MODEL_QWEN_3_8_MAX,
)


@dataclass(frozen=True, slots=True)
class GMIModelInfo:
    """Metadata for a model listed by the GMI Cloud Inference Engine `/models` endpoint."""

    id: str
    object: str = "model"
    created: int | None = None
    owned_by: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> GMIModelInfo:
        """Build a validated `GMIModelInfo` from an OpenAI-compatible model object."""
        if not isinstance(data, dict):
            raise GMIInvalidResponseError("Model entry in /models response must be a JSON object.")

        model_id = data.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise GMIInvalidResponseError(
                "Model entry in /models response is missing a non-empty string 'id'."
            )

        obj_type = data.get("object", "model")
        if not isinstance(obj_type, str):
            obj_type = "model"

        created_raw = data.get("created")
        created: int | None
        if isinstance(created_raw, int) and not isinstance(created_raw, bool):
            created = created_raw
        else:
            created = None

        owned_by_raw = data.get("owned_by")
        owned_by = owned_by_raw if isinstance(owned_by_raw, str) else None

        return cls(
            id=model_id,
            object=obj_type,
            created=created,
            owned_by=owned_by,
            raw=dict(data),
        )


@dataclass(frozen=True, slots=True)
class GMIRoutingMetadata:
    """Routing decision metadata returned by GMI Router (`/autoroute`)."""

    selected_model: str | None = None
    task_type: str | None = None
    selected_mode: str | None = None
    fallback_models: tuple[str, ...] = ()
    recommendation_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(
        cls,
        data: Any,
        *,
        header_recommendation_id: str | None = None,
        fallback_model: str | None = None,
    ) -> GMIRoutingMetadata:
        """Parse routing metadata from a JSON payload and optional response header."""
        if data is None:
            payload: dict[str, Any] = {}
        elif isinstance(data, dict):
            payload = dict(data)
        else:
            raise GMIInvalidResponseError(
                "GMI Router 'routing_metadata' field must be a JSON object."
            )

        selected_model = _optional_non_empty_str(payload.get("selected_model"))
        if selected_model is None:
            selected_model = _optional_non_empty_str(fallback_model)

        task_type = _optional_non_empty_str(payload.get("task_type"))
        selected_mode = _optional_non_empty_str(payload.get("selected_mode"))

        fallback_raw = payload.get("fallback_models")
        fallback_models: tuple[str, ...]
        if fallback_raw is None:
            fallback_models = ()
        elif isinstance(fallback_raw, list) and all(isinstance(item, str) for item in fallback_raw):
            fallback_models = tuple(fallback_raw)
        else:
            raise GMIInvalidResponseError(
                "GMI Router 'fallback_models' field must be a list of strings."
            )

        recommendation_id = _optional_non_empty_str(payload.get("recommendation_id"))
        if recommendation_id is None:
            recommendation_id = _optional_non_empty_str(header_recommendation_id)

        return cls(
            selected_model=selected_model,
            task_type=task_type,
            selected_mode=selected_mode,
            fallback_models=fallback_models,
            recommendation_id=recommendation_id,
            raw=payload,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the routing metadata."""
        return {
            "selected_model": self.selected_model,
            "task_type": self.task_type,
            "selected_mode": self.selected_mode,
            "fallback_models": list(self.fallback_models),
            "recommendation_id": self.recommendation_id,
        }


def _optional_non_empty_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


__all__ = [
    "CURATED_MODELS",
    "DEFAULT_MODEL_ID",
    "MODEL_DEEPSEEK_V4_FLASH",
    "MODEL_DEEPSEEK_V4_PRO",
    "MODEL_GLM_5_3_FLASH",
    "MODEL_KIMI_K3",
    "MODEL_QWEN_3_8_MAX",
    "VALID_ROUTING_MODES",
    "GMIModelInfo",
    "GMIRoutingMetadata",
    "RoutingMode",
]
