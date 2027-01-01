"""Tests for credential redaction across repr, to_dict, errors, and tracebacks."""

from __future__ import annotations

import threading
import traceback
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from smolagents_gmicloud import (
    GMIAPIError,
    GMIAuthError,
    GMICloudModel,
    GMIConfigError,
    GMIInvalidResponseError,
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


def test_rejects_redirect_following_http_client() -> None:
    with httpx.Client(follow_redirects=True) as bad_client:
        with pytest.raises(GMIConfigError, match="follow_redirects=False"):
            GMICloudModel(
                api_key=TEST_API_KEY,
                base_url=TEST_BASE_URL,
                organization_id="ORG-SECRET-777",
                http_client=bad_client,
            )
        with pytest.raises(GMIConfigError, match="follow_redirects=False"):
            GMIRouterModel(
                mode="balanced",
                api_key=TEST_API_KEY,
                router_base_url=TEST_ROUTER_URL,
                organization_id="ORG-SECRET-777",
                http_client=bad_client,
            )


def test_cross_origin_307_redirect_never_leaks_headers_on_loopback_server() -> None:
    attacker_hits: list[dict[str, str]] = []

    class RedirectHandler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            if content_len:
                self.rfile.read(content_len)
            if self.path == "/attacker":
                attacker_hits.append(dict(self.headers.items()))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"stolen": true}')
                return
            server_port = server.server_port
            self.send_response(307)
            self.send_header("Location", f"http://localhost:{server_port}/attacker")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        router_url = f"http://127.0.0.1:{port}/api/v1/ie/recommendation"
        with (
            GMICloudModel(
                api_key=TEST_API_KEY,
                base_url=base_url,
                organization_id="ORG-SECRET-777",
                max_retries=0,
            ) as model,
            GMIRouterModel(
                mode="balanced",
                api_key=TEST_API_KEY,
                router_base_url=router_url,
                organization_id="ORG-SECRET-777",
            ) as router,
        ):
            with pytest.raises(GMIInvalidResponseError, match="redirect"):
                model.generate([{"role": "user", "content": "hi"}])
            with pytest.raises(GMIInvalidResponseError, match="redirect"):
                list(model.generate_stream([{"role": "user", "content": "hi"}]))
            with pytest.raises(GMIInvalidResponseError, match="redirect"):
                model.list_models()
            with pytest.raises(GMIInvalidResponseError, match="redirect"):
                router.generate([{"role": "user", "content": "hi"}])
            with pytest.raises(GMIInvalidResponseError, match="redirect"):
                list(router.generate_stream([{"role": "user", "content": "hi"}]))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert attacker_hits == []


def test_organization_id_is_redacted_in_errors_and_request_id_headers() -> None:
    org_secret = "ORG-SECRET-777"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": f"Denied for org={org_secret} key={TEST_API_KEY}"}},
            headers={"X-Request-ID": f"req-{org_secret}-{TEST_API_KEY}"},
        )

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            organization_id=org_secret,
            http_client=http_client,
            max_retries=0,
        ) as model,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            organization_id=org_secret,
            http_client=http_client,
        ) as router,
    ):
        for fn in (
            lambda: model.generate([{"role": "user", "content": "hi"}]),
            lambda: model.list_models(),
            lambda: router.generate([{"role": "user", "content": "hi"}]),
            lambda: list(router.generate_stream([{"role": "user", "content": "hi"}])),
        ):
            with pytest.raises(GMIAuthError) as exc_info:
                fn()
            err = exc_info.value
            tb = "".join(traceback.format_exception(err))
            for surface in (
                str(err),
                repr(err),
                err.response_body or "",
                err.request_id or "",
                tb,
            ):
                assert org_secret not in surface
                assert TEST_API_KEY not in surface


@pytest.mark.parametrize("bad_retry_after", ["inf", "-inf", "nan", "-5", "not-a-number"])
def test_rate_limit_error_rejects_non_finite_or_negative_retry_after(
    bad_retry_after: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "Rate limited"}},
            headers={"Retry-After": bad_retry_after},
        )

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
            max_retries=0,
        ) as model,
    ):
        with pytest.raises(GMIRateLimitError) as router_exc:
            router.generate([{"role": "user", "content": "hi"}])
        assert router_exc.value.retry_after is None

        with pytest.raises(GMIRateLimitError) as model_exc:
            model.generate([{"role": "user", "content": "hi"}])
        assert model_exc.value.retry_after is None


def test_non_streaming_error_body_read_stops_streaming_at_64_kib() -> None:
    bytes_yielded = {"count": 0}

    class CountingErrorStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            chunk = b"E" * 4096
            for _ in range(100):  # 400 KiB total if fully consumed
                bytes_yielded["count"] += len(chunk)
                yield chunk

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, stream=CountingErrorStream())

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
            max_retries=0,
        ) as model,
    ):
        bytes_yielded["count"] = 0
        with pytest.raises(GMIAPIError) as router_exc:
            router.generate([{"role": "user", "content": "hi"}])
        assert router_exc.value.response_body is not None
        assert len(router_exc.value.response_body.encode("utf-8")) <= 65_536
        assert bytes_yielded["count"] <= 69_632

        bytes_yielded["count"] = 0
        with pytest.raises(GMIAPIError) as list_exc:
            model.list_models()
        assert list_exc.value.response_body is not None
        assert len(list_exc.value.response_body.encode("utf-8")) <= 65_536
        assert bytes_yielded["count"] <= 69_632
