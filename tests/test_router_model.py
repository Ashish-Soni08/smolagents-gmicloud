"""Unit tests for GMIRouterModel (GMI Router /autoroute)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from smolagents import ChatMessage, MessageRole, Model
from smolagents.models import agglomerate_stream_deltas

from smolagents_gmicloud import (
    MODEL_DEEPSEEK_V4_FLASH,
    MODEL_DEEPSEEK_V4_PRO,
    GMIAPIError,
    GMIAuthError,
    GMIConfigError,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIRouterModel,
    GMIRoutingMetadata,
    GMIStreamError,
    GMITransportError,
)
from tests.helpers import TEST_API_KEY, TEST_ROUTER_URL, make_mock_client, make_sse_bytes


def test_router_inherits_model_and_validates_mode() -> None:
    with GMIRouterModel(
        mode="cost", api_key=TEST_API_KEY, router_base_url=TEST_ROUTER_URL
    ) as router:
        assert isinstance(router, Model)
        assert router.mode == "cost"
        assert router.model_id == "gmi-router/cost"
        assert router.supports_stop_parameter is False

    with pytest.raises(GMIConfigError):
        GMIRouterModel(mode="turbo", api_key=TEST_API_KEY)  # type: ignore[arg-type]


def test_router_generate_captures_routing_metadata_and_callback() -> None:
    captured: dict[str, Any] = {}
    callback_events: list[GMIRoutingMetadata] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["org"] = request.headers.get("x-organization-id")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": MODEL_DEEPSEEK_V4_PRO,
                "message": {"role": "assistant", "content": "Answer before STOP ignored tail"},
                "routing_metadata": {
                    "selected_model": MODEL_DEEPSEEK_V4_PRO,
                    "task_type": "reasoning",
                    "selected_mode": "quality",
                    "fallback_models": [MODEL_DEEPSEEK_V4_FLASH],
                    "recommendation_id": "rec_body_123",
                },
                "usage": {"prompt_tokens": 20, "completion_tokens": 9},
            },
        )

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="quality",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            organization_id="org_r",
            on_routing_metadata=callback_events.append,
            http_client=http_client,
        ) as router,
    ):
        msg = router.generate(
            [
                ChatMessage(role=MessageRole.SYSTEM, content=[{"type": "text", "text": "System"}]),
                ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Line 1"}]),
                ChatMessage(role=MessageRole.TOOL_RESPONSE, content="Tool result"),
            ],
            stop_sequences=["STOP"],
        )

    assert captured["url"] == f"{TEST_ROUTER_URL}/autoroute"
    assert captured["auth"] == f"Bearer {TEST_API_KEY}"
    assert captured["org"] == "org_r"
    assert captured["body"] == {
        "messages": [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Line 1\nTool result"},
        ],
        "mode": "quality",
        "stream": False,
    }

    assert msg.role == MessageRole.ASSISTANT
    assert msg.content == "Answer before "
    assert msg.token_usage is not None
    assert msg.token_usage.input_tokens == 20
    assert msg.token_usage.output_tokens == 9

    assert router.last_routing_metadata is not None
    assert router.last_routing_metadata.selected_model == MODEL_DEEPSEEK_V4_PRO
    assert router.last_routing_metadata.task_type == "reasoning"
    assert router.last_routing_metadata.selected_mode == "quality"
    assert router.last_routing_metadata.fallback_models == (MODEL_DEEPSEEK_V4_FLASH,)
    assert router.last_routing_metadata.recommendation_id == "rec_body_123"
    assert len(callback_events) == 1
    assert callback_events[0] == router.last_routing_metadata


def test_router_generate_uses_header_recommendation_id_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"X-Recommendation-ID": "rec_hdr_999"},
            json={
                "model": MODEL_DEEPSEEK_V4_FLASH,
                "message": {"role": "assistant", "content": "Fast reply"},
                "routing_metadata": {
                    "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                    "selected_mode": "cost",
                },
            },
        )

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="cost",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        msg = router.generate([{"role": "user", "content": "Hi"}])

    assert msg.content == "Fast reply"
    assert router.last_routing_metadata is not None
    assert router.last_routing_metadata.recommendation_id == "rec_hdr_999"
    assert router.last_routing_metadata.to_dict()["recommendation_id"] == "rec_hdr_999"


@pytest.mark.parametrize("use_named_event", [False, True])
def test_router_generate_stream_parses_sse_and_routing_metadata(use_named_event: bool) -> None:
    meta_event: tuple[str | None, dict[str, Any]]
    if use_named_event:
        meta_event = (
            "routing_metadata",
            {
                "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                "task_type": "code",
                "selected_mode": "balanced",
                "fallback_models": [MODEL_DEEPSEEK_V4_PRO],
            },
        )
    else:
        meta_event = (
            None,
            {
                "routing_metadata": {
                    "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                    "task_type": "code",
                    "selected_mode": "balanced",
                    "fallback_models": [MODEL_DEEPSEEK_V4_PRO],
                }
            },
        )

    sse = make_sse_bytes(
        [
            meta_event,
            (None, {"choices": [{"delta": {"content": "Hello "}}]}),
            (None, {"choices": [{"delta": {"content": "stream!"}}]}),
            (None, {"usage": {"prompt_tokens": 9, "completion_tokens": 3}}),
            (None, "[DONE]"),
        ]
    )

    callback_events: list[GMIRoutingMetadata] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(
            200,
            content=sse,
            headers={
                "Content-Type": "text/event-stream",
                "X-Recommendation-ID": "rec_stream_hdr",
            },
        )

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            on_routing_metadata=callback_events.append,
            http_client=http_client,
        ) as router,
    ):
        deltas = list(router.generate_stream([{"role": "user", "content": "Stream test"}]))

    combined = agglomerate_stream_deltas(deltas)
    assert combined.content == "Hello stream!"
    assert combined.token_usage is not None
    assert combined.token_usage.input_tokens == 9
    assert combined.token_usage.output_tokens == 3
    assert router.last_routing_metadata is not None
    assert router.last_routing_metadata.selected_model == MODEL_DEEPSEEK_V4_FLASH
    assert router.last_routing_metadata.recommendation_id == "rec_stream_hdr"
    assert len(callback_events) == 1


def test_router_generate_stream_header_only_recommendation_fallback() -> None:
    sse = make_sse_bytes(
        [
            (None, {"choices": [{"delta": {"content": "Only content"}}]}),
            (None, "[DONE]"),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=sse,
            headers={
                "Content-Type": "text/event-stream",
                "X-Recommendation-ID": "rec_only_header",
            },
        )

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="cost",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        deltas = list(router.generate_stream([{"role": "user", "content": "Hi"}]))

    assert agglomerate_stream_deltas(deltas).content == "Only content"
    assert router.last_routing_metadata is not None
    assert router.last_routing_metadata.recommendation_id == "rec_only_header"


def test_router_generate_stream_handles_split_stop_sequence_across_chunks() -> None:
    sse = make_sse_bytes(
        [
            (None, {"choices": [{"delta": {"content": "print(42)\nObserv"}}]}),
            (None, {"choices": [{"delta": {"content": "ation: should not appear"}}]}),
            (None, {"choices": [{"delta": {"content": " trailing"}}]}),
            (None, "[DONE]"),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        deltas = list(
            router.generate_stream(
                [{"role": "user", "content": "Code"}],
                stop_sequences=["Observation:"],
            )
        )

    assert agglomerate_stream_deltas(deltas).content == "print(42)\n"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"{}"),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, content=b"\xff\xfe"),
        httpx.Response(200, json={"model": MODEL_DEEPSEEK_V4_FLASH}),
        httpx.Response(200, json={"message": {"role": "assistant", "content": 123}}),
        httpx.Response(302, headers={"Location": "https://redirect.example"}),
    ],
)
def test_router_generate_rejects_invalid_or_redirect_responses(response: httpx.Response) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return response

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        with pytest.raises(GMIInvalidResponseError) as exc_info:
            router.generate([{"role": "user", "content": "Hi"}])
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize(
    ("sse_body", "expected_exc"),
    [
        (b"", GMIInvalidResponseError),
        (b"data: not-json\n\n", GMIStreamError),
        (b'data: {"error": {"message": "upstream overloaded"}}\n\n', GMIStreamError),
        (b'event: error\ndata: {"message": "stream aborted"}\n\n', GMIStreamError),
    ],
)
def test_router_stream_error_and_empty_handling(
    sse_body: bytes,
    expected_exc: type[Exception],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
        pytest.raises(expected_exc),
    ):
        list(router.generate_stream([{"role": "user", "content": "Hi"}]))


def test_router_stream_mid_stream_transport_error() -> None:
    class FailingByteStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "part 1"}}]}\n\n'
            raise httpx.RemoteProtocolError(f"Broken stream with Bearer {TEST_API_KEY}")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=FailingByteStream(),
            headers={"Content-Type": "text/event-stream"},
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
        with pytest.raises(GMIStreamError) as exc_info:
            list(router.generate_stream([{"role": "user", "content": "Hi"}]))
        assert TEST_API_KEY not in str(exc_info.value)
        assert exc_info.value.__cause__ is None


def test_router_http_status_and_config_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def make_status_handler(code: int) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(code, json={"detail": "problem"})

        return handler

    for code, exc_cls in [(401, GMIAuthError), (429, GMIRateLimitError), (503, GMIAPIError)]:
        with (
            make_mock_client(make_status_handler(code)) as http_client,
            GMIRouterModel(
                mode="balanced",
                api_key=TEST_API_KEY,
                router_base_url=TEST_ROUTER_URL,
                http_client=http_client,
            ) as router,
            pytest.raises(exc_cls),
        ):
            router.generate([{"role": "user", "content": "Hi"}])

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with (
        make_mock_client(timeout_handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        with pytest.raises(GMITransportError):
            router.generate([{"role": "user", "content": "Hi"}])

        with pytest.raises(GMIConfigError):
            router.generate(
                [{"role": "user", "content": "Hi"}],
                response_format={"type": "json_object"},
            )

        with pytest.raises(GMIConfigError):
            router.generate([{"role": "user", "content": [{"type": "image", "image": "fake"}]}])

    monkeypatch.setenv("GMI_API_KEY", TEST_API_KEY)
    with GMIRouterModel(
        mode="quality",
        router_base_url=TEST_ROUTER_URL,
        timeout=300.0,
    ) as original:
        d = original.to_dict()
        assert "api_key" not in d
    restored = GMIRouterModel.from_dict(d)
    try:
        assert restored.mode == "quality"
        assert restored.router_base_url == TEST_ROUTER_URL
        assert restored.timeout == 300.0
    finally:
        restored.close()


@pytest.mark.parametrize(
    "bad_sse",
    [
        b'data: {"choices": [{"delta": {"content": "hello \xff\xfe world"}}]}\n\ndata: [DONE]\n\n',
        b'data: {"choices": [{"delta": {"content": "\xe2\x9c',
    ],
)
def test_router_stream_rejects_invalid_and_truncated_utf8(bad_sse: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=bad_sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
        pytest.raises(GMIStreamError, match="UTF-8"),
    ):
        list(router.generate_stream([{"role": "user", "content": "Hi"}]))


def test_router_stream_handles_split_multibyte_utf8_and_cr_crlf_line_endings() -> None:
    class ChunkedSSEStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            # Split multi-byte UTF-8 checkmark (U+2713 = E2 9C 93) and split CRLF across chunks,
            # plus CR-only framing for the [DONE] sentinel.
            yield b'data: {"choices": [{"delta": {"content": "ok \xe2\x9c'
            yield b'\x93"}}]}\r'
            yield b"\n\r\n"
            yield b"data: [DONE]\r\r"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=ChunkedSSEStream(),
            headers={"Content-Type": "text/event-stream"},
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
        deltas = list(router.generate_stream([{"role": "user", "content": "Hi"}]))

    assert agglomerate_stream_deltas(deltas).content == "ok \u2713"


def test_iter_sse_events_from_bytes_spec_compliance() -> None:
    from smolagents_gmicloud._http import iter_sse_events_from_bytes

    chunks = iter(
        [
            b"\xef\xbb\xbf",  # UTF-8 BOM
            b"data:  two leading spaces\r",
            b"\n\r\n",
            b"event: error\r\r",
            b"data: line1\rdata: line2\r\r",
        ]
    )
    events = list(iter_sse_events_from_bytes(chunks))
    assert events == [
        (None, " two leading spaces"),
        ("error", ""),
        (None, "line1\nline2"),
    ]


@pytest.mark.parametrize(
    "bad_sse",
    [
        b'data: {"choices": [{"delta": {"content": "half"}}]}\n\n',
        b'data: {"choices": [{"delta": {"content": "partial"}, "finish_reason": ""}]}\n\n',
        b"data: [DONE]\n\n",
        b"event: error\n\n",
        b"event: error\ndata: \n\n",
    ],
)
def test_router_stream_rejects_eof_truncation_done_only_and_empty_error_event(
    bad_sse: bytes,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=bad_sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
        pytest.raises(GMIStreamError),
    ):
        list(router.generate_stream([{"role": "user", "content": "Hi"}]))


def test_router_stream_accepts_non_empty_finish_reason_without_done() -> None:
    sse = make_sse_bytes(
        [
            (None, {"choices": [{"delta": {"content": "Complete"}, "finish_reason": "stop"}]}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        deltas = list(router.generate_stream([{"role": "user", "content": "Hi"}]))

    assert agglomerate_stream_deltas(deltas).content == "Complete"


def test_router_stream_null_routing_metadata_does_not_wipe_valid_metadata() -> None:
    sse = make_sse_bytes(
        [
            (
                "routing_metadata",
                {
                    "selected_model": MODEL_DEEPSEEK_V4_PRO,
                    "task_type": "reasoning",
                    "selected_mode": "quality",
                },
            ),
            (
                None,
                {
                    "choices": [{"delta": {"content": "Hello"}}],
                    "routing_metadata": None,
                },
            ),
            (None, "[DONE]"),
        ]
    )

    callback_events: list[GMIRoutingMetadata] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="quality",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            on_routing_metadata=callback_events.append,
            http_client=http_client,
        ) as router,
    ):
        deltas = list(router.generate_stream([{"role": "user", "content": "Hi"}]))

    assert agglomerate_stream_deltas(deltas).content == "Hello"
    assert len(callback_events) == 1
    assert router.last_routing_metadata is not None
    assert router.last_routing_metadata.selected_model == MODEL_DEEPSEEK_V4_PRO
    assert router.last_routing_metadata.task_type == "reasoning"


def test_router_stream_preserves_frame_model_fallback_when_no_metadata_event() -> None:
    sse = make_sse_bytes(
        [
            (
                None,
                {
                    "model": MODEL_DEEPSEEK_V4_FLASH,
                    "choices": [{"delta": {"content": "Fallback model"}}],
                },
            ),
            (None, "[DONE]"),
        ]
    )

    callback_events: list[GMIRoutingMetadata] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            on_routing_metadata=callback_events.append,
            http_client=http_client,
        ) as router,
    ):
        deltas = list(router.generate_stream([{"role": "user", "content": "Hi"}]))

    assert agglomerate_stream_deltas(deltas).content == "Fallback model"
    assert len(callback_events) == 1
    assert router.last_routing_metadata is not None
    assert router.last_routing_metadata.selected_model == MODEL_DEEPSEEK_V4_FLASH


def test_router_stream_propagates_user_callback_and_consumer_exceptions() -> None:
    sse = make_sse_bytes(
        [
            ("routing_metadata", {"selected_model": MODEL_DEEPSEEK_V4_FLASH}),
            (None, {"choices": [{"delta": {"content": "hi"}}]}),
            (None, "[DONE]"),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    def bad_callback(meta: GMIRoutingMetadata) -> None:
        raise ValueError("user callback bug")

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            on_routing_metadata=bad_callback,
            http_client=http_client,
        ) as router,
        pytest.raises(ValueError, match="user callback bug"),
    ):
        list(router.generate_stream([{"role": "user", "content": "Hi"}]))

    with (
        make_mock_client(handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
        pytest.raises(RuntimeError, match="consumer boom"),
    ):
        for delta in router.generate_stream([{"role": "user", "content": "Hi"}]):
            assert delta.content == "hi"
            raise RuntimeError("consumer boom")


def test_router_rejects_tools_unsupported_kwargs_and_non_text_blocks() -> None:
    from smolagents import tool

    @tool
    def add(a: int, b: int) -> int:
        """Add two integers.

        Args:
            a: First integer.
            b: Second integer.
        """
        return a + b

    with pytest.raises(GMIConfigError, match="temperature"):
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            temperature=0.2,
        )

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP call should not be made for invalid router arguments")

    with (
        make_mock_client(fail_if_called) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        with pytest.raises(GMIConfigError, match="tools_to_call_from"):
            router.generate([{"role": "user", "content": "Hi"}], tools_to_call_from=[add])
        with pytest.raises(GMIConfigError, match="tools_to_call_from"):
            list(
                router.generate_stream(
                    [{"role": "user", "content": "Hi"}], tools_to_call_from=[add]
                )
            )
        with pytest.raises(GMIConfigError, match="max_tokens, temperature"):
            router.generate(
                [{"role": "user", "content": "Hi"}],
                temperature=0.1,
                max_tokens=50,
            )
        with pytest.raises(GMIConfigError, match="temperature"):
            list(router.generate_stream([{"role": "user", "content": "Hi"}], temperature=0.1))
        with pytest.raises(GMIConfigError, match="input_image"):
            router.generate(
                [
                    {
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": "https://img.test/a.png"}],
                    }
                ]
            )
