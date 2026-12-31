"""Shared mock HTTP transport and payload builders for offline tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

TEST_API_KEY = "gmi_test_secret_token_9876543210"
TEST_BASE_URL = "https://mock.gmi-serving.test/v1"
TEST_ROUTER_URL = "https://mock.gmicloud.test/api/v1/ie/recommendation"


def make_mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """Create an `httpx.Client` backed by an in-process `httpx.MockTransport`."""
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def make_chat_completion_payload(
    *,
    content: str | None = "Hello from GMI Cloud.",
    tool_calls: list[dict[str, Any]] | None = None,
    model: str = "deepseek-ai/DeepSeek-V4-Flash-0731",
    prompt_tokens: int = 12,
    completion_tokens: int = 8,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test-123",
        "object": "chat.completion",
        "created": 1735600000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def make_sse_bytes(events: list[tuple[str | None, str | dict[str, Any]]]) -> bytes:
    """Encode `(event_name, data)` tuples into an SSE byte stream."""
    chunks: list[str] = []
    for event_name, payload in events:
        if event_name is not None:
            chunks.append(f"event: {event_name}\n")
        data_str = payload if isinstance(payload, str) else json.dumps(payload)
        for line in data_str.splitlines() or [""]:
            chunks.append(f"data: {line}\n")
        chunks.append("\n")
    return "".join(chunks).encode("utf-8")
