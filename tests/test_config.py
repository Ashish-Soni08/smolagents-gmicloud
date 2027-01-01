"""Tests for configuration resolution, strict validation, and URL/header hygiene."""

from __future__ import annotations

import math

import pytest

from smolagents_gmicloud import (
    DEFAULT_BASE_URL,
    DEFAULT_ROUTER_BASE_URL,
    DEFAULT_TIMEOUT,
    GMICloudConfig,
    GMIConfigError,
    validate_base_url,
    validate_header_value,
    validate_routing_mode,
    validate_timeout,
)


@pytest.mark.parametrize(
    "bad_value",
    [
        "",
        " ",
        " leading-space-secret",
        "trailing-space-secret ",
        "\ttab-secret",
        "secret\nwith-lf",
        "secret\r\nwith-crlf",
        "secret\x00nul",
        "secret\x7fdel",
        "secret-non-ascii-\u00e9",
        "secret-emoji-\U0001f511",
    ],
)
def test_validate_header_value_rejects_invalid_and_never_echoes(bad_value: str) -> None:
    with pytest.raises(GMIConfigError) as exc_info:
        validate_header_value(bad_value, "api_key")
    message = str(exc_info.value)
    if bad_value.strip():
        assert bad_value not in message
        assert bad_value.strip() not in message


def test_validate_header_value_rejects_non_string() -> None:
    with pytest.raises(GMIConfigError):
        validate_header_value(12345, "api_key")  # type: ignore[arg-type]


def test_validate_header_value_accepts_clean_ascii() -> None:
    assert validate_header_value("gmi_abc-123.XYZ_456", "api_key") == "gmi_abc-123.XYZ_456"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        " https://api.gmi-serving.com/v1",
        "https://api.gmi-serving.com/v1 ",
        "https://api.gmi-serving.com/v1\n",
        "https://api.gmi-serving.com/v1/\u00e9",
        "ftp://api.gmi-serving.com/v1",
        "file:///etc/passwd",
        "https://",
        "https://user:pass@api.gmi-serving.com/v1",
        "https://api.gmi-serving.com/v1?key=secret",
        "https://api.gmi-serving.com/v1#frag",
        "https://api.gmi-serving.com:notaport/v1",
        "https://api.gmi-serving.com:99999/v1",
        "https://api.gmi-serving.com:0/v1",
        "https://api.gmi-serving.com:80:80/v1",
        "https://api.gmi-serving.com/v1 /evil",
        "https://api.gmi-serving.com/v1\t/evil",
        "https://api.gmi serving.com/v1",
        "https://api.gmi-serving.com/v1\x00/evil",
    ],
)
def test_validate_base_url_rejects_unsafe_values(bad_url: str) -> None:
    with pytest.raises(GMIConfigError):
        validate_base_url(bad_url)


def test_validate_base_url_normalizes_trailing_slash() -> None:
    assert validate_base_url("https://api.gmi-serving.com/v1/") == "https://api.gmi-serving.com/v1"
    assert validate_base_url("http://127.0.0.1:8000/v1///") == "http://127.0.0.1:8000/v1"


@pytest.mark.parametrize(
    "bad_timeout", [0, -1, -0.5, math.nan, math.inf, -math.inf, True, False, "10"]
)
def test_validate_timeout_rejects_invalid(bad_timeout: object) -> None:
    with pytest.raises(GMIConfigError):
        validate_timeout(bad_timeout)  # type: ignore[arg-type]


def test_validate_routing_mode() -> None:
    assert validate_routing_mode("cost") == "cost"
    assert validate_routing_mode("balanced") == "balanced"
    assert validate_routing_mode("quality") == "quality"
    with pytest.raises(GMIConfigError):
        validate_routing_mode("fast")


def test_config_from_env_uses_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GMI_API_KEY", "gmi_env_key_12345")
    monkeypatch.setenv("GMI_ORG_ID", "org_test_99")
    monkeypatch.setenv("GMI_BASE_URL", "https://custom.gmi.test/v1/")
    monkeypatch.setenv("GMI_ROUTER_BASE_URL", "https://custom-router.gmi.test/api/")

    cfg = GMICloudConfig.from_env()
    assert cfg.api_key == "gmi_env_key_12345"
    assert cfg.organization_id == "org_test_99"
    assert cfg.base_url == "https://custom.gmi.test/v1"
    assert cfg.router_base_url == "https://custom-router.gmi.test/api"
    assert cfg.timeout == DEFAULT_TIMEOUT
    assert cfg.auth_headers() == {
        "Authorization": "Bearer gmi_env_key_12345",
        "X-Organization-ID": "org_test_99",
    }
    assert "gmi_env_key_12345" not in repr(cfg)
    assert "org_test_99" not in repr(cfg)
    assert "[REDACTED]" in repr(cfg)


def test_config_from_env_defaults_and_missing_key_error() -> None:
    with pytest.raises(GMIConfigError, match="GMI_API_KEY"):
        GMICloudConfig.from_env()

    cfg = GMICloudConfig.from_env(api_key="gmi_explicit_key_12345")
    assert cfg.base_url == DEFAULT_BASE_URL
    assert cfg.router_base_url == DEFAULT_ROUTER_BASE_URL
    assert cfg.organization_id is None
    assert cfg.auth_headers() == {"Authorization": "Bearer gmi_explicit_key_12345"}


def test_config_from_env_explicit_empty_api_key_does_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GMI_API_KEY", "gmi_env_should_not_be_used")
    with pytest.raises(GMIConfigError, match="must not be empty"):
        GMICloudConfig.from_env(api_key="")
