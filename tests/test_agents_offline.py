"""End-to-end offline smolagents ToolCallingAgent and CodeAgent tests."""

from __future__ import annotations

import httpx
from smolagents import CodeAgent, ToolCallingAgent, tool

from smolagents_gmicloud import (
    MODEL_DEEPSEEK_V4_FLASH,
    GMICloudModel,
    GMIRouterModel,
    GMIRoutingMetadata,
)
from tests.helpers import (
    TEST_API_KEY,
    TEST_BASE_URL,
    TEST_ROUTER_URL,
    make_chat_completion_payload,
    make_mock_client,
    make_sse_bytes,
)


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers.

    Args:
        a: First integer.
        b: Second integer.
    """
    return a * b


def test_tool_calling_agent_with_gmi_cloud_model_offline() -> None:
    step = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        step["count"] += 1
        if step["count"] == 1:
            return httpx.Response(
                200,
                json=make_chat_completion_payload(
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_mul_1",
                            "type": "function",
                            "function": {
                                "name": "multiply",
                                "arguments": '{"a": 6, "b": 7}',
                            },
                        }
                    ],
                ),
            )
        return httpx.Response(
            200,
            json=make_chat_completion_payload(
                content=None,
                tool_calls=[
                    {
                        "id": "call_final_1",
                        "type": "function",
                        "function": {
                            "name": "final_answer",
                            "arguments": '{"answer": "42"}',
                        },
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
        agent = ToolCallingAgent(tools=[multiply], model=model, max_steps=3)
        result = agent.run("Multiply 6 by 7.")

    assert result == "42"
    assert step["count"] == 2


def test_tool_calling_agent_streaming_with_gmi_cloud_model_offline() -> None:
    step = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        step["count"] += 1
        if step["count"] == 1:
            sse = make_sse_bytes(
                [
                    (
                        None,
                        {
                            "id": "c1",
                            "object": "chat.completion.chunk",
                            "created": 1735600000,
                            "model": MODEL_DEEPSEEK_V4_FLASH,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_s1",
                                                "type": "function",
                                                "function": {
                                                    "name": "multiply",
                                                    "arguments": '{"a": 9,',
                                                },
                                            }
                                        ],
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        },
                    ),
                    (
                        None,
                        {
                            "id": "c1",
                            "object": "chat.completion.chunk",
                            "created": 1735600000,
                            "model": MODEL_DEEPSEEK_V4_FLASH,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"arguments": ' "b": 9}'},
                                            }
                                        ],
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                        },
                    ),
                    (None, "[DONE]"),
                ]
            )
            return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

        sse = make_sse_bytes(
            [
                (
                    None,
                    {
                        "id": "c2",
                        "object": "chat.completion.chunk",
                        "created": 1735600000,
                        "model": MODEL_DEEPSEEK_V4_FLASH,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_s2",
                                            "type": "function",
                                            "function": {
                                                "name": "final_answer",
                                                "arguments": '{"answer": "81"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                    },
                ),
                (None, "[DONE]"),
            ]
        )
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY,
            base_url=TEST_BASE_URL,
            http_client=http_client,
        ) as model,
    ):
        agent = ToolCallingAgent(tools=[multiply], model=model, max_steps=3, stream_outputs=True)
        result = agent.run("Multiply 9 by 9.")

    assert result == "81"
    assert step["count"] == 2


def test_code_agent_with_gmi_cloud_model_offline() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=make_chat_completion_payload(
                content=(
                    "Thought: Compute the sum of squares.\n"
                    "```python\n"
                    "total = sum(i * i for i in range(1, 6))\n"
                    "final_answer(total)\n"
                    "```"
                )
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
        agent = CodeAgent(tools=[], model=model, max_steps=2)
        result = agent.run("Compute sum of squares from 1 to 5.")

    assert result == 55


def test_code_agent_with_gmi_router_model_non_streaming_and_streaming_offline() -> None:
    recorded_non_stream: list[GMIRoutingMetadata] = []

    def non_stream_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"X-Recommendation-ID": "rec_code_1"},
            json={
                "model": MODEL_DEEPSEEK_V4_FLASH,
                "message": {
                    "role": "assistant",
                    "content": (
                        "Thought: Calculate 6 factorial.\n"
                        "```python\n"
                        "import math\n"
                        "final_answer(math.factorial(6))\n"
                        "```<end_code>\nObservation: ignored"
                    ),
                },
                "routing_metadata": {
                    "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                    "task_type": "code",
                    "selected_mode": "balanced",
                    "fallback_models": [],
                },
            },
        )

    with (
        make_mock_client(non_stream_handler) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            on_routing_metadata=recorded_non_stream.append,
            http_client=http_client,
        ) as router,
    ):
        agent = CodeAgent(tools=[], model=router, max_steps=2)
        result = agent.run("What is 6 factorial?")

    assert result == 720
    assert len(recorded_non_stream) == 1
    assert recorded_non_stream[0].recommendation_id == "rec_code_1"
    assert recorded_non_stream[0].selected_model == MODEL_DEEPSEEK_V4_FLASH

    def stream_handler(request: httpx.Request) -> httpx.Response:
        sse = make_sse_bytes(
            [
                (
                    "routing_metadata",
                    {
                        "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                        "task_type": "code",
                        "selected_mode": "cost",
                        "recommendation_id": "rec_code_stream_2",
                    },
                ),
                (
                    None,
                    {"choices": [{"delta": {"content": "Thought: Add 10 and 25.\n```python\n"}}]},
                ),
                (
                    None,
                    {"choices": [{"delta": {"content": "final_answer(10 + 25)\n```<end_code>"}}]},
                ),
                (None, {"choices": [{"delta": {"content": "\nObservation: should trim"}}]}),
                (None, "[DONE]"),
            ]
        )
        return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})

    with (
        make_mock_client(stream_handler) as http_client,
        GMIRouterModel(
            mode="cost",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        agent = CodeAgent(tools=[], model=router, max_steps=2, stream_outputs=True)
        stream_result = agent.run("Add 10 and 25.")

    assert stream_result == 35
    assert router.last_routing_metadata is not None
    assert router.last_routing_metadata.recommendation_id == "rec_code_stream_2"


def test_tool_calling_agent_with_gmi_router_model_fails_fast_with_config_error() -> None:
    import pytest
    from smolagents.utils import AgentGenerationError

    from smolagents_gmicloud import GMIConfigError

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Router should reject ToolCallingAgent before sending HTTP requests")

    with (
        make_mock_client(fail_if_called) as http_client,
        GMIRouterModel(
            mode="balanced",
            api_key=TEST_API_KEY,
            router_base_url=TEST_ROUTER_URL,
            http_client=http_client,
        ) as router,
    ):
        agent = ToolCallingAgent(tools=[multiply], model=router, max_steps=3)
        with pytest.raises(AgentGenerationError, match="tools_to_call_from") as exc_info:
            agent.run("Multiply 6 by 7.")
        assert isinstance(exc_info.value.__cause__, GMIConfigError)
