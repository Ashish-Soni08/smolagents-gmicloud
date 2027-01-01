"""Configuration, strict validation, and credential redaction helpers."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast
from urllib.parse import urlsplit

from .exceptions import GMIConfigError
from .types import VALID_ROUTING_MODES, RoutingMode

DEFAULT_BASE_URL = "https://api.gmi-serving.com/v1"
DEFAULT_ROUTER_BASE_URL = "https://console.gmicloud.ai/api/v1/ie/recommendation"

# Client-side default timeout in seconds. Note that GMI Router non-streaming requests
# may run up to 10 minutes on the server; pass a higher timeout (e.g., 600.0) when needed.
DEFAULT_TIMEOUT: float = 120.0

ENV_API_KEY = "GMI_API_KEY"
ENV_ORG_ID = "GMI_ORG_ID"
ENV_BASE_URL = "GMI_BASE_URL"
ENV_ROUTER_BASE_URL = "GMI_ROUTER_BASE_URL"

_REDACTED = "[REDACTED]"

_BEARER_HEADER_RE = re.compile(r"(?i)(authorization\s*[:=]\s*['\"]?bearer\s+)([^\s'\",;}\]]+)")
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9._\-~+/=]{6,})")
_API_KEY_KV_RE = re.compile(r"(?i)((?:x-api-key|api[_-]?key)\s*[:=]\s*['\"]?)([^\s'\",;}\]]+)")
_PREFIXED_KEY_RE = re.compile(r"\b(?:gmi_|sk-)[A-Za-z0-9_\-]{6,}")


def validate_header_value(value: str, name: str = "header value") -> str:
    """Validate an HTTP header value without ever echoing the value in error messages.

    Rejects non-strings, empty strings, leading/trailing whitespace, control characters
    (including CR/LF), and non-ASCII characters.
    """
    if not isinstance(value, str):
        raise GMIConfigError(f"{name} must be a string.")
    if not value:
        raise GMIConfigError(f"{name} must not be empty.")
    if value != value.strip():
        raise GMIConfigError(f"{name} must not contain leading or trailing whitespace.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise GMIConfigError(f"{name} must not contain control characters or newlines.")
    if not value.isascii():
        raise GMIConfigError(f"{name} must contain only ASCII characters.")
    return value


def validate_base_url(url: str, name: str = "base_url") -> str:
    """Validate and normalize an HTTP(S) base URL."""
    if not isinstance(url, str):
        raise GMIConfigError(f"{name} must be a string.")
    if not url:
        raise GMIConfigError(f"{name} must not be empty.")
    if url != url.strip():
        raise GMIConfigError(f"{name} must not contain leading or trailing whitespace.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise GMIConfigError(f"{name} must not contain control characters or newlines.")
    if not url.isascii():
        raise GMIConfigError(f"{name} must contain only ASCII characters.")
    if any(ch.isspace() for ch in url):
        raise GMIConfigError(f"{name} must not contain whitespace.")

    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise GMIConfigError(f"{name} must use http or https scheme.")
    if not parsed.netloc or not parsed.hostname:
        raise GMIConfigError(f"{name} must include a valid host.")
    try:
        port = parsed.port
    except ValueError:
        raise GMIConfigError(f"{name} contains an invalid port.") from None
    if port is not None and not (1 <= port <= 65535):
        raise GMIConfigError(f"{name} contains an invalid port.")
    if parsed.username is not None or parsed.password is not None:
        raise GMIConfigError(f"{name} must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise GMIConfigError(f"{name} must not include query parameters or fragments.")

    return url.rstrip("/")


def validate_timeout(timeout: float, name: str = "timeout") -> float:
    """Validate a positive, finite timeout value in seconds."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise GMIConfigError(f"{name} must be a positive number.")
    numeric = float(timeout)
    if not math.isfinite(numeric) or numeric <= 0:
        raise GMIConfigError(f"{name} must be a positive, finite number.")
    return numeric


def validate_routing_mode(mode: str) -> RoutingMode:
    """Validate a GMI Router routing mode (`cost`, `balanced`, or `quality`)."""
    if not isinstance(mode, str) or mode not in VALID_ROUTING_MODES:
        allowed = ", ".join(sorted(VALID_ROUTING_MODES))
        raise GMIConfigError(f"Invalid routing mode {mode!r}. Expected one of: {allowed}.")
    return cast(RoutingMode, mode)


def redact_credentials(text: str, secrets: Sequence[str | None] = ()) -> str:
    """Scrub explicit secrets and common Authorization/API-key token patterns from text."""
    if not text:
        return text

    redacted = text
    candidates: list[str] = []
    for secret in secrets:
        if isinstance(secret, str) and secret:
            candidates.append(secret)
            stripped = secret.strip()
            if stripped and stripped != secret:
                candidates.append(stripped)

    # Replace longest secrets first to avoid partial masking leaks.
    for secret in sorted(set(candidates), key=len, reverse=True):
        redacted = redacted.replace(secret, _REDACTED)

    redacted = _BEARER_HEADER_RE.sub(rf"\1{_REDACTED}", redacted)
    redacted = _BEARER_TOKEN_RE.sub(rf"\1{_REDACTED}", redacted)
    redacted = _API_KEY_KV_RE.sub(rf"\1{_REDACTED}", redacted)
    redacted = _PREFIXED_KEY_RE.sub(_REDACTED, redacted)
    return redacted


@dataclass(frozen=True, slots=True)
class GMICloudConfig:
    """Validated runtime configuration for GMI Cloud Inference Engine and GMI Router."""

    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    router_base_url: str = DEFAULT_ROUTER_BASE_URL
    organization_id: str | None = None
    timeout: float = DEFAULT_TIMEOUT

    def __post_init__(self) -> None:
        validate_header_value(self.api_key, "api_key")
        normalized_base_url = validate_base_url(self.base_url, "base_url")
        normalized_router_url = validate_base_url(self.router_base_url, "router_base_url")
        object.__setattr__(self, "base_url", normalized_base_url)
        object.__setattr__(self, "router_base_url", normalized_router_url)

        if self.organization_id is not None:
            validate_header_value(self.organization_id, "organization_id")

        validated_timeout = validate_timeout(self.timeout, "timeout")
        object.__setattr__(self, "timeout", validated_timeout)

    def __repr__(self) -> str:
        org_repr = _REDACTED if self.organization_id is not None else None
        return (
            f"GMICloudConfig(base_url={self.base_url!r}, "
            f"router_base_url={self.router_base_url!r}, "
            f"organization_id={org_repr!r}, "
            f"timeout={self.timeout!r}, "
            f"api_key={_REDACTED!r})"
        )

    def secrets(self) -> tuple[str, ...]:
        """Return credential and sensitive header values to redact from logs and errors."""
        if self.organization_id is not None:
            return (self.api_key, self.organization_id)
        return (self.api_key,)

    def auth_headers(self) -> dict[str, str]:
        """Return HTTP authorization headers for GMI Cloud API requests."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if self.organization_id is not None:
            headers["X-Organization-ID"] = self.organization_id
        return headers

    def extra_headers(self) -> dict[str, str]:
        """Return non-Authorization optional headers (such as `X-Organization-ID`)."""
        if self.organization_id is not None:
            return {"X-Organization-ID": self.organization_id}
        return {}

    @classmethod
    def from_env(
        cls,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        router_base_url: str | None = None,
        organization_id: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> GMICloudConfig:
        """Resolve configuration from explicit arguments with environment variable fallbacks."""
        resolved_api_key = os.environ.get(ENV_API_KEY) if api_key is None else api_key
        if resolved_api_key is None:
            raise GMIConfigError(
                "GMI API key is required. "
                f"Pass api_key or set the {ENV_API_KEY} environment variable."
            )

        resolved_base_url: str
        if base_url is not None:
            resolved_base_url = base_url
        else:
            env_base_url = os.environ.get(ENV_BASE_URL)
            resolved_base_url = (
                env_base_url
                if env_base_url is not None and env_base_url != ""
                else DEFAULT_BASE_URL
            )

        resolved_router_url: str
        if router_base_url is not None:
            resolved_router_url = router_base_url
        else:
            env_router_url = os.environ.get(ENV_ROUTER_BASE_URL)
            resolved_router_url = (
                env_router_url
                if env_router_url is not None and env_router_url != ""
                else DEFAULT_ROUTER_BASE_URL
            )

        resolved_org_id: str | None
        if organization_id is not None:
            resolved_org_id = organization_id
        else:
            env_org_id = os.environ.get(ENV_ORG_ID)
            resolved_org_id = env_org_id if env_org_id is not None and env_org_id != "" else None

        return cls(
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            router_base_url=resolved_router_url,
            organization_id=resolved_org_id,
            timeout=timeout,
        )


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_ROUTER_BASE_URL",
    "DEFAULT_TIMEOUT",
    "ENV_API_KEY",
    "ENV_BASE_URL",
    "ENV_ORG_ID",
    "ENV_ROUTER_BASE_URL",
    "GMICloudConfig",
    "redact_credentials",
    "validate_base_url",
    "validate_header_value",
    "validate_routing_mode",
    "validate_timeout",
]
