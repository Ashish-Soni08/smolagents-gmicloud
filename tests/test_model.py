"""Unit tests for GMICloudModel (Inference Engine + list_models)."""

from __future__ import annotations

import json
import traceback
from typing import Any

import httpx
import pytest
from smolagents import ChatMessage, MessageRole, Model, OpenAIModel, tool
from smolagents.models import agglomerate_stream_deltas

from smolagents_gmicloud import (
    MODEL_DEEPSEEK_V4_FLASH,
    MODEL_QWEN_3_8_MAX,
    GMIAPIError,
    GMIAuthError,
    GMICloudModel,
    GMIConfigError,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIStreamError,
    GMITransportError,
)
from tests.helpers import (
    TEST_API_KEY,
    TEST_BASE_URL,
    make_chat_completion_payload,
    make_mock_client,
    make_sse_bytes,
)


def test_model_inherits_smolagents_openai_model() -> None:
    with GMICloudModel(api_key=TEST_API_KEY, base_url=TEST_BASE_URL) as model:
        assert isinstance(model, OpenAIModel)
        assert isinstance(model, Model)
        assert model.model_id == MODEL_DEEPSEEK_V4_FLASH


def test_model_generate_sends_headers_and_parses_response() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["org"] = request.headers.get("x-organization-id")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_chat_completion_payload(
                content="GMI Cloud reply",
                model=MODEL_QWEN_3_8_MAX,
                prompt_tokens=15,
                completion_tokens=7,
            ),
        )

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            model_id=MODEL_QWEN_3_8_MAX,
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            organization_id="org_xyz",
            http_client=http_client,
            temperature=0.2,
            max_tokens=128,
        ) as model,
    ):
        msg = model.generate(
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Part 1"},
                {"role": "user", "content": "Part 2"},
            ],
            stop_sequences=["STOP"],
        )

    assert captured["url"] == f"{TEST_BASE_URL}/chat/completions"
    assert captured["auth"] == f"Bearer {TEST_API_KEY}"
    assert captured["org"] == "org_xyz"
    assert captured["body"]["model"] == MODEL_QWEN_3_8_MAX
    assert captured["body"]["stop"] == ["STOP"]
    assert captured["body"]["temperature"] == 0.2
    assert captured["body"]["max_tokens"] == 128

    assert msg.role == MessageRole.ASSISTANT
    assert msg.content == "GMI Cloud reply"
    assert msg.token_usage is not None
    assert msg.token_usage.input_tokens == 15
    assert msg.token_usage.output_tokens == 7


def test_model_generate_parses_tool_calls() -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Add two integers.

        Args:
            a: First integer.
            b: Second integer.
        """
        return a + b

    captured_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=make_chat_completion_payload(
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "add", "arguments": '{"a": 3, "b": 4}'},
                    }
                ],
            ),
        )

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
        ) as model,
    ):
        msg = model.generate(
            [ChatMessage(role=MessageRole.USER, content="Add 3 and 4")],
            tools_to_call_from=[add],
        )

    assert "tools" in captured_body
    assert captured_body["tools"][0]["function"]["name"] == "add"
    assert msg.tool_calls is not None
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "call_1"
    assert msg.tool_calls[0].function.name == "add"
    assert msg.tool_calls[0].function.arguments == '{"a": 3, "b": 4}'


def test_model_generate_stream_yields_text_tool_calls_and_usage() -> None:
    sse = make_sse_bytes(
        [
            (
                None,
                {
                    "id": "chatcmpl-s1",
                    "object": "chat.completion.chunk",
                    "created": 1735600000,
                    "model": MODEL_DEEPSEEK_V4_FLASH,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "Hello "},
                            "finish_reason": None,
                        }
                    ],
                },
            ),
            (
                None,
                {
                    "id": "chatcmpl-s1",
                    "object": "chat.completion.chunk",
                    "created": 1735600000,
                    "model": MODEL_DEEPSEEK_V4_FLASH,
                    "choices": [
                        {"index": 0, "delta": {"content": "world!"}, "finish_reason": "stop"}
                    ],
                },
            ),
            (
                None,
                {
                    "id": "chatcmpl-s1",
                    "object": "chat.completion.chunk",
                    "created": 1735600000,
                    "model": MODEL_DEEPSEEK_V4_FLASH,
                    "choices": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                },
            ),
            (None, "[DONE]"),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
        ) as model,
    ):
        deltas = list(model.generate_stream([{"role": "user", "content": "Say hi"}]))

    combined = agglomerate_stream_deltas(deltas)
    assert combined.content == "Hello world!"
    assert combined.token_usage is not None
    assert combined.token_usage.input_tokens == 10
    assert combined.token_usage.output_tokens == 4


def test_model_generate_stream_maps_transport_error_to_stream_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"Timed out with Bearer {TEST_API_KEY}", request=request)

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
            max_retries=0,
        ) as model,
    ):
        with pytest.raises(GMIStreamError) as exc_info:
            list(model.generate_stream([{"role": "user", "content": "hi"}]))

        assert TEST_API_KEY not in str(exc_info.value)
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize(
    "bad_body",
    [
        {},
        {"choices": []},
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": None}}]},
    ],
)
def test_model_generate_rejects_empty_or_malformed_200(bad_body: dict[str, Any]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=bad_body)

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
            max_retries=0,
        ) as model,
        pytest.raises(GMIInvalidResponseError),
    ):
        model.generate([{"role": "user", "content": "hi"}])


def test_model_generate_rejects_302_redirect() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
            max_retries=0,
        ) as model,
        pytest.raises(GMIInvalidResponseError, match="redirect"),
    ):
        model.generate([{"role": "user", "content": "hi"}])


def test_list_models_parses_catalog_and_headers() -> None:
    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == f"{TEST_BASE_URL}/models"
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": MODEL_DEEPSEEK_V4_FLASH,
                        "object": "model",
                        "created": 1735600000,
                        "owned_by": "deepseek-ai",
                    },
                    {"id": MODEL_QWEN_3_8_MAX, "object": "model", "owned_by": "Qwen"},
                ],
            },
        )

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            organization_id="org_123",
            http_client=http_client,
        ) as model,
    ):
        models = model.list_models()

    assert captured_headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert captured_headers["x-organization-id"] == "org_123"
    assert [m.id for m in models] == [MODEL_DEEPSEEK_V4_FLASH, MODEL_QWEN_3_8_MAX]
    assert models[0].owned_by == "deepseek-ai"
    assert models[0].created == 1735600000


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"{}"),
        httpx.Response(200, content=b"not-valid-json"),
        httpx.Response(200, content=b"\xff\xfe\xfd"),
        httpx.Response(200, json={"object": "list"}),
        httpx.Response(200, json={"data": [{"id": ""}]}),
        httpx.Response(302, headers={"Location": "https://redirect.example"}),
    ],
)
def test_list_models_rejects_malformed_or_redirect_responses(response: httpx.Response) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return response

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
        ) as model,
    ):
        with pytest.raises(GMIInvalidResponseError) as exc_info:
            model.list_models()
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize(
    ("status_code", "expected_cls"),
    [
        (401, GMIAuthError),
        (403, GMIAuthError),
        (429, GMIRateLimitError),
        (502, GMIAPIError),
    ],
)
def test_list_models_maps_http_errors_with_redaction(
    status_code: int,
    expected_cls: type[Exception],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": {"message": f"Rejected key {TEST_API_KEY}"}},
        )

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
        ) as model,
    ):
        with pytest.raises(expected_cls) as exc_info:
            model.list_models()

        tb = "".join(traceback.format_exception(exc_info.value))
        assert TEST_API_KEY not in str(exc_info.value)
        assert TEST_API_KEY not in tb


def test_list_models_maps_transport_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"DNS error for {TEST_API_KEY}", request=request)

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
        ) as model,
    ):
        with pytest.raises(GMITransportError) as exc_info:
            model.list_models()
        assert TEST_API_KEY not in str(exc_info.value)
        assert exc_info.value.__cause__ is None


def test_model_config_validation_and_to_dict_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(GMIConfigError):
        GMICloudModel(model_id="   ", api_key=TEST_API_KEY)
    with pytest.raises(GMIConfigError):
        GMICloudModel(max_retries=-1, api_key=TEST_API_KEY)
    with pytest.raises(GMIConfigError):
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url="https://a.test/v1",
            api_base="https://b.test/v1",
        )
    with pytest.raises(GMIConfigError):
        GMICloudModel(
            api_key=TEST_API_KEY,
            client_kwargs={"default_headers": {"Authorization": "Bearer other"}},
        )

    monkeypatch.setenv("GMI_API_KEY", TEST_API_KEY)
    with GMICloudModel(
        model_id=MODEL_QWEN_3_8_MAX,
        base_url=TEST_BASE_URL,
        organization_id="org_rt",
        timeout=45.0,
        temperature=0.3,
    ) as original:
        d = original.to_dict()
        assert "api_key" not in d
        assert d["model_id"] == MODEL_QWEN_3_8_MAX
        assert d["base_url"] == TEST_BASE_URL
        assert d["organization_id"] == "org_rt"
        assert d["temperature"] == 0.3

    restored = GMICloudModel.from_dict(d)
    try:
        assert restored.model_id == MODEL_QWEN_3_8_MAX
        assert restored.base_url == TEST_BASE_URL
        assert restored.organization_id == "org_rt"
        assert restored.timeout == 45.0
    finally:
        restored.close()


def test_model_rejects_http_client_inside_client_kwargs() -> None:
    with (
        httpx.Client(follow_redirects=False) as custom_hc,
        pytest.raises(GMIConfigError, match="http_client"),
    ):
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            client_kwargs={"http_client": custom_hc},
        )


def test_model_generate_invalid_utf8_200_maps_to_invalid_response_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"\xff\xfe\xfd",
            headers={"Content-Type": "application/json"},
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
        with pytest.raises(GMIInvalidResponseError) as exc_info:
            model.generate([{"role": "user", "content": "hi"}])
        assert exc_info.value.__cause__ is None


@pytest.mark.parametrize("sse_body", [b"", b"data: [DONE]\n\n"])
def test_model_generate_stream_rejects_empty_and_done_only_streams(sse_body: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=sse_body,
            headers={"Content-Type": "text/event-stream"},
        )

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
            max_retries=0,
        ) as model,
        pytest.raises(GMIInvalidResponseError, match="without emitting any events"),
    ):
        list(model.generate_stream([{"role": "user", "content": "hi"}]))


def test_model_generate_stream_propagates_consumer_exception_unmodified() -> None:
    sse = make_sse_bytes(
        [
            (
                None,
                {
                    "id": "chatcmpl-c1",
                    "object": "chat.completion.chunk",
                    "created": 1735600000,
                    "model": MODEL_DEEPSEEK_V4_FLASH,
                    "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
                },
            ),
            (None, "[DONE]"),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
        ) as model,
        pytest.raises(RuntimeError, match="consumer boom"),
    ):
        for delta in model.generate_stream([{"role": "user", "content": "hi"}]):
            assert delta.content == "hello"
            raise RuntimeError("consumer boom")


def test_model_to_dict_preserves_rate_limit_retry_and_default_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GMI_API_KEY", TEST_API_KEY)
    with GMICloudModel(
        model_id=MODEL_QWEN_3_8_MAX,
        base_url=TEST_BASE_URL,
        requests_per_minute=30.0,
        retry=True,
        client_kwargs={"default_headers": {"X-Custom-App": "demo-app"}},
    ) as original:
        d = original.to_dict()
        assert d["requests_per_minute"] == 30.0
        assert d["retry"] is True
        assert d["client_kwargs"] == {"default_headers": {"X-Custom-App": "demo-app"}}

    with GMICloudModel.from_dict(d) as restored:
        assert restored.to_dict()["requests_per_minute"] == 30.0
        assert restored.to_dict()["retry"] is True
        assert restored.to_dict()["client_kwargs"] == {
            "default_headers": {"X-Custom-App": "demo-app"}
        }
