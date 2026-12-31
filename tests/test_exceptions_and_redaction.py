"""Tests for credential redaction across repr, to_dict, errors, and tracebacks."""

from __future__ import annotations

import traceback

import httpx
import pytest

from smolagents_gmicloud import (
    GMIAPIError,
    GMIAuthError,
    GMICloudModel,
    GMIRateLimitError,
    GMIRouterModel,
    GMIStreamError,
    GMITransportError,
    redact_credentials,
)
from tests.helpers import TEST_API_KEY, TEST_BASE_URL, TEST_ROUTER_URL, make_mock_client


def test_redact_credentials_scrubs_explicit_and_pattern_tokens() -> None:
    raw = (
        f"Failed with Authorization: Bearer {TEST_API_KEY}, "
        "x-api-key=secret_token_abc, sk-proj12345678, and gmi_anothersecret99"
    )
    cleaned = redact_credentials(raw, secrets=(TEST_API_KEY,))
    assert TEST_API_KEY not in cleaned
    assert "secret_token_abc" not in cleaned
    assert "sk-proj12345678" not in cleaned
    assert "gmi_anothersecret99" not in cleaned
    assert "[REDACTED]" in cleaned


def test_model_and_router_never_expose_api_key_in_str_repr_or_to_dict(
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = GMICloudModel(api_key=TEST_API_KEY, base_url=TEST_BASE_URL)
    router = GMIRouterModel(mode="cost", api_key=TEST_API_KEY, router_base_url=TEST_ROUTER_URL)
    try:
        for obj in (model, router):
            assert TEST_API_KEY not in str(obj)
            assert TEST_API_KEY not in repr(obj)
            serialized = obj.to_dict()
            assert "api_key" not in serialized
            assert TEST_API_KEY not in repr(serialized)
        assert TEST_API_KEY not in repr(model.client_kwargs)
        assert capsys.readouterr().out == ""
    finally:
        model.close()
        router.close()


def test_model_generate_error_scrubs_secret_from_str_repr_and_traceback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid token Bearer {TEST_API_KEY}"}},
            headers={"X-Request-ID": "req-auth-1"},
        )

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
            max_retries=0,
        ) as model,
    ):
        with pytest.raises(GMIAuthError) as exc_info:
            model.generate([{"role": "user", "content": "hi"}])

        tb = "".join(traceback.format_exception(exc_info.value))
        assert TEST_API_KEY not in str(exc_info.value)
        assert TEST_API_KEY not in repr(exc_info.value)
        assert TEST_API_KEY not in tb
        assert exc_info.value.__cause__ is None
        assert exc_info.value.status_code == 401
        assert exc_info.value.request_id == "req-auth-1"


def test_model_transport_error_scrubs_secret_from_traceback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            f"Connection failed with Authorization: Bearer {TEST_API_KEY}",
            request=request,
        )

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
            max_retries=0,
        ) as model,
    ):
        with pytest.raises(GMITransportError) as exc_info:
            model.generate([{"role": "user", "content": "hi"}])

        tb = "".join(traceback.format_exception(exc_info.value))
        assert TEST_API_KEY not in str(exc_info.value)
        assert TEST_API_KEY not in repr(exc_info.value)
        assert TEST_API_KEY not in tb
        assert exc_info.value.__cause__ is None


def test_router_stream_error_scrubs_secret_from_str_repr_and_traceback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = (
            f'event: error\ndata: {{"error": "Unauthorized for Bearer {TEST_API_KEY}"}}\n\n'
        ).encode()
        return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        with pytest.raises(GMIStreamError) as exc_info:
            list(router.generate_stream([{"role": "user", "content": "hi"}]))

        tb = "".join(traceback.format_exception(exc_info.value))
        assert TEST_API_KEY not in str(exc_info.value)
        assert TEST_API_KEY not in repr(exc_info.value)
        assert TEST_API_KEY not in tb
        assert exc_info.value.__cause__ is None


def test_error_body_read_is_capped_at_64_kib() -> None:
    huge_payload = ("A" * 200_000).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=huge_payload)

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="cost",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        with pytest.raises(GMIAPIError) as exc_info:
            router.generate([{"role": "user", "content": "hello"}])

        assert exc_info.value.status_code == 500
        assert exc_info.value.response_body is not None
        assert len(exc_info.value.response_body.encode("utf-8")) <= 65_536


def test_rate_limit_error_parses_retry_after() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "Too many requests"}},
            headers={"Retry-After": "12.5"},
        )

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        with pytest.raises(GMIRateLimitError) as exc_info:
            router.generate([{"role": "user", "content": "hello"}])

        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after == pytest.approx(12.5)
