"""Offline unit tests for the guarded scripts/verify_live.py script."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import verify_live  # noqa: E402

from smolagents_gmicloud import (  # noqa: E402
    MODEL_DEEPSEEK_V4_FLASH,
    GMICloudModel,
    GMIRouterModel,
    RoutingMode,
)
from tests.helpers import (  # noqa: E402
    TEST_API_KEY,
    TEST_BASE_URL,
    TEST_ROUTER_URL,
    make_chat_completion_payload,
    make_mock_client,
)


def test_verify_live_rejects_missing_confirm_flag(capsys: pytest.CaptureFixture[str]) -> None:
    rc = verify_live.main([])
    assert rc == 2
    assert "--confirm-live" in capsys.readouterr().err


def test_verify_live_rejects_abbreviated_c_flag(capsys: pytest.CaptureFixture[str]) -> None:
    rc = verify_live.main(["--c"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err


def test_verify_live_budget_tripwire_rejects_too_small_max_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("No HTTP request should be sent when tripwire blocks upfront")

    with (
        make_mock_client(handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY, base_url=TEST_BASE_URL, http_client=http_client
        ) as model,
        pytest.raises(RuntimeError, match="Budget tripwire"),
    ):
        verify_live.run_live_checks(model=model, max_calls=2)


def _make_router_subclass(handler: Any) -> type[GMIRouterModel]:
    class MockedRouterModel(GMIRouterModel):
        def __init__(self, mode: RoutingMode = "balanced", **kwargs: Any) -> None:
            kwargs.pop("http_client", None)
            super().__init__(
                mode=mode,
                api_key=TEST_API_KEY,
                router_base_url=TEST_ROUTER_URL,
                http_client=make_mock_client(handler),
                **kwargs,
            )

    return MockedRouterModel


def test_verify_live_succeeds_with_valid_responses() -> None:
    def ie_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": MODEL_DEEPSEEK_V4_FLASH}]})
        return httpx.Response(200, json=make_chat_completion_payload(content="PONG"))

    def router_handler(request: httpx.Request) -> httpx.Response:
        req_body = json.loads(request.content.decode("utf-8"))
        mode = req_body["mode"]
        return httpx.Response(
            200,
            json={
                "model": MODEL_DEEPSEEK_V4_FLASH,
                "message": {"role": "assistant", "content": "OK"},
                "routing_metadata": {
                    "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                    "selected_mode": mode,
                    "recommendation_id": f"rec-{mode}",
                },
            },
        )

    with (
        make_mock_client(ie_handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY, base_url=TEST_BASE_URL, http_client=http_client
        ) as model,
    ):
        lines = verify_live.run_live_checks(
            model=model,
            router_factory=_make_router_subclass(router_handler),
        )

    assert len(lines) == 4
    assert all(line.startswith("[PASS]") for line in lines)


def test_verify_live_fails_on_empty_completion_content() -> None:
    def ie_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": MODEL_DEEPSEEK_V4_FLASH}]})
        return httpx.Response(200, json=make_chat_completion_payload(content="   "))

    with (
        make_mock_client(ie_handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY, base_url=TEST_BASE_URL, http_client=http_client
        ) as model,
        pytest.raises(RuntimeError, match="empty content"),
    ):
        verify_live.run_live_checks(model=model)


def test_verify_live_fails_on_mismatched_selected_mode() -> None:
    def ie_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": MODEL_DEEPSEEK_V4_FLASH}]})
        return httpx.Response(200, json=make_chat_completion_payload(content="PONG"))

    def wrong_mode_router(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": MODEL_DEEPSEEK_V4_FLASH,
                "message": {"role": "assistant", "content": "OK"},
                "routing_metadata": {
                    "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                    "selected_mode": "quality",
                },
            },
        )

    with (
        make_mock_client(ie_handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY, base_url=TEST_BASE_URL, http_client=http_client
        ) as model,
        pytest.raises(RuntimeError, match="mode mismatch"),
    ):
        verify_live.run_live_checks(
            model=model,
            router_factory=_make_router_subclass(wrong_mode_router),
        )


def test_verify_live_fails_on_missing_router_selected_model() -> None:
    def ie_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": MODEL_DEEPSEEK_V4_FLASH}]})
        return httpx.Response(200, json=make_chat_completion_payload(content="PONG"))

    def missing_model_router(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "OK"},
                "routing_metadata": {"selected_mode": "cost"},
            },
        )

    with (
        make_mock_client(ie_handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY, base_url=TEST_BASE_URL, http_client=http_client
        ) as model,
        pytest.raises(RuntimeError, match="selected_model"),
    ):
        verify_live.run_live_checks(
            model=model,
            router_factory=_make_router_subclass(missing_model_router),
        )


def test_verify_live_allows_omitted_selected_mode() -> None:
    def ie_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": MODEL_DEEPSEEK_V4_FLASH}]})
        return httpx.Response(200, json=make_chat_completion_payload(content="PONG"))

    def omitted_mode_router(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": MODEL_DEEPSEEK_V4_FLASH,
                "message": {"role": "assistant", "content": "OK"},
                "routing_metadata": {
                    "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                    "recommendation_id": "rec-no-mode",
                },
            },
        )

    with (
        make_mock_client(ie_handler) as http_client,
        GMICloudModel(
            api_key=TEST_API_KEY, base_url=TEST_BASE_URL, http_client=http_client
        ) as model,
    ):
        lines = verify_live.run_live_checks(
            model=model,
            router_factory=_make_router_subclass(omitted_mode_router),
        )

    assert len(lines) == 4
    assert all(line.startswith("[PASS]") for line in lines)
