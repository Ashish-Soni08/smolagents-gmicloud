"""Hugging Face smolagents provider for GMI Cloud Inference Engine and GMI Router."""

from __future__ import annotations

from ._config import (
    DEFAULT_BASE_URL,
    DEFAULT_ROUTER_BASE_URL,
    DEFAULT_TIMEOUT,
    GMICloudConfig,
    redact_credentials,
    validate_base_url,
    validate_header_value,
    validate_routing_mode,
    validate_timeout,
)
from .exceptions import (
    GMIAPIError,
    GMIAuthError,
    GMICloudError,
    GMIConfigError,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIStreamError,
    GMITransportError,
)
from .model import GMICloudModel
from .router_model import GMIRouterModel
from .types import (
    CURATED_MODELS,
    DEFAULT_MODEL_ID,
    MODEL_DEEPSEEK_V4_FLASH,
    MODEL_DEEPSEEK_V4_PRO,
    MODEL_GLM_5_3_FLASH,
    MODEL_KIMI_K3,
    MODEL_QWEN_3_8_MAX,
    VALID_ROUTING_MODES,
    GMIModelInfo,
    GMIRoutingMetadata,
    RoutingMode,
)

__version__ = "0.1.0"

__all__ = [
    "CURATED_MODELS",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL_ID",
    "DEFAULT_ROUTER_BASE_URL",
    "DEFAULT_TIMEOUT",
    "MODEL_DEEPSEEK_V4_FLASH",
    "MODEL_DEEPSEEK_V4_PRO",
    "MODEL_GLM_5_3_FLASH",
    "MODEL_KIMI_K3",
    "MODEL_QWEN_3_8_MAX",
    "VALID_ROUTING_MODES",
    "GMIAPIError",
    "GMIAuthError",
    "GMICloudConfig",
    "GMICloudError",
    "GMICloudModel",
    "GMIConfigError",
    "GMIInvalidResponseError",
    "GMIModelInfo",
    "GMIRateLimitError",
    "GMIRouterModel",
    "GMIRoutingMetadata",
    "GMIStreamError",
    "GMITransportError",
    "RoutingMode",
    "__version__",
    "redact_credentials",
    "validate_base_url",
    "validate_header_value",
    "validate_routing_mode",
    "validate_timeout",
]
