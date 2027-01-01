"""Native Hugging Face smolagents model for GMI Router (/autoroute)."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Generator, Sequence
from typing import Any

import httpx
from smolagents.models import (
    ChatMessage,
    ChatMessageStreamDelta,
    MessageRole,
    Model,
    remove_content_after_stop_sequences,
)
from smolagents.monitoring import TokenUsage
from smolagents.tools import Tool
from smolagents.utils import RateLimiter

from ._config import (
    DEFAULT_TIMEOUT,
    GMICloudConfig,
    redact_credentials,
    validate_routing_mode,
    validate_timeout,
)
from ._http import (
    HTTP_CLIENT_ERRORS,
    _StopSequenceFilter,
    format_messages_for_autoroute,
    iter_sse_events_from_bytes,
    map_httpx_exception,
    raise_for_gmi_status,
    redact_optional_header,
    send_json_request,
    validate_http_client,
)
from .exceptions import (
    GMIConfigError,
    GMIInvalidResponseError,
    GMIStreamError,
)
from .types import GMIRoutingMetadata, RoutingMode


def _extract_dict_usage(usage: Any) -> TokenUsage | None:
    if not isinstance(usage, dict):
        return None
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if (
        isinstance(prompt_tokens, int)
        and not isinstance(prompt_tokens, bool)
        and isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
    ):
        return TokenUsage(input_tokens=prompt_tokens, output_tokens=completion_tokens)
    return None


def _extract_stream_error_message(error_field: Any) -> str:
    if isinstance(error_field, dict):
        for key in ("message", "detail", "error"):
            val = error_field.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return json.dumps(error_field, default=str)[:512]
    if isinstance(error_field, str) and error_field.strip():
        return error_field.strip()
    return "GMI Router stream reported an error."


def _frame_has_finish_reason(frame: dict[str, Any]) -> bool:
    choices = frame.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            fr = first.get("finish_reason")
            if isinstance(fr, str) and bool(fr.strip()):
                return True
    return False


class GMIRouterModel(Model):
    """Hugging Face `smolagents` model backed by GMI Router (`POST /autoroute`).

    GMI Router automatically selects a model per prompt across `cost`, `balanced`, or
    `quality` routing modes and returns typed `GMIRoutingMetadata` describing the chosen
    model, task type, fallbacks, and recommendation ID.

    Targets text-only `/autoroute` requests. Works directly with `generate()` /
    `generate_stream()` as well as `CodeAgent` (which executes Python code blocks emitted
    in assistant text). Native tool calling (`tools_to_call_from` / `ToolCallingAgent`),
    `response_format`, image blocks, and custom OpenAI generation kwargs are not supported
    by `/autoroute` and raise `GMIConfigError` — use `GMICloudModel` for those workflows.

    Timeout note:
        The client default timeout is `120.0` seconds. GMI Router's server-side window for
        non-streaming requests can be up to 10 minutes; pass a larger `timeout` (for example
        `timeout=600.0`) when running long non-streaming workloads.

    Parameters:
        mode: Routing mode: `"cost"`, `"balanced"` (default), or `"quality"`.
        api_key: GMI Cloud API key. Falls back to `GMI_API_KEY`.
        router_base_url: Base URL for GMI Router. Falls back to `GMI_ROUTER_BASE_URL` or
            `https://console.gmicloud.ai/api/v1/ie/recommendation`.
        organization_id: Optional organization ID sent as `X-Organization-ID`. Falls back
            to `GMI_ORG_ID`.
        timeout: Client HTTP timeout in seconds (default `120.0`).
        on_routing_metadata: Optional callback invoked whenever routing metadata is received.
        http_client: Optional custom `httpx.Client` (must have `follow_redirects=False`).
        custom_role_conversions: Optional mapping of `smolagents` roles to wire roles.
        requests_per_minute: Optional client-side rate limit in requests per minute.
        model_id: Optional display identifier used by `smolagents` logging (defaults to
            `f"gmi-router/{mode}"`).
    """

    def __init__(
        self,
        mode: RoutingMode = "balanced",
        *,
        api_key: str | None = None,
        router_base_url: str | None = None,
        organization_id: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        on_routing_metadata: Callable[[GMIRoutingMetadata], None] | None = None,
        http_client: httpx.Client | None = None,
        custom_role_conversions: dict[str, str] | None = None,
        requests_per_minute: float | None = None,
        model_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise GMIConfigError(
                f"GMIRouterModel (/autoroute) does not support parameter(s): {unsupported}. "
                "Use GMICloudModel when you need custom OpenAI generation parameters."
            )

        validated_mode = validate_routing_mode(mode)
        validated_http_client = validate_http_client(http_client)
        self._config = GMICloudConfig.from_env(
            api_key=api_key,
            router_base_url=router_base_url,
            organization_id=organization_id,
            timeout=timeout,
        )
        self.mode: RoutingMode = validated_mode
        self.router_base_url = self._config.router_base_url
        self.organization_id = self._config.organization_id
        self.timeout = self._config.timeout
        self.custom_role_conversions = dict(custom_role_conversions or {})
        self.last_routing_metadata: GMIRoutingMetadata | None = None
        self._on_routing_metadata = on_routing_metadata
        self._requests_per_minute = requests_per_minute
        self._owns_http_client = validated_http_client is None
        self._http_client: httpx.Client = (
            validated_http_client
            if validated_http_client is not None
            else httpx.Client(timeout=self._config.timeout, follow_redirects=False)
        )
        self.rate_limiter = RateLimiter(requests_per_minute)

        effective_model_id = model_id if model_id is not None else f"gmi-router/{validated_mode}"
        super().__init__(
            model_id=effective_model_id,
            flatten_messages_as_text=True,
        )

    @property
    def supports_stop_parameter(self) -> bool:
        """Return False because `/autoroute` handles stop sequences client-side."""
        return False

    @property
    def autoroute_url(self) -> str:
        """Full URL for the GMI Router `/autoroute` endpoint."""
        return f"{self._config.router_base_url}/autoroute"

    def close(self) -> None:
        """Close the internally owned `httpx.Client` if created by this instance."""
        if self._owns_http_client:
            self._http_client.close()

    def __enter__(self) -> GMIRouterModel:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"GMIRouterModel(mode={self.mode!r}, "
            f"router_base_url={self._config.router_base_url!r}, "
            f"api_key='[REDACTED]')"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize non-secret router configuration to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "model_id": self.model_id,
            "mode": self.mode,
            "router_base_url": self._config.router_base_url,
            "timeout": self._config.timeout,
        }
        if self._config.organization_id is not None:
            data["organization_id"] = self._config.organization_id
        if self.custom_role_conversions:
            data["custom_role_conversions"] = dict(self.custom_role_conversions)
        if self._requests_per_minute is not None:
            data["requests_per_minute"] = self._requests_per_minute
        return data

    @classmethod
    def from_dict(cls, model_dictionary: dict[str, Any]) -> GMIRouterModel:
        """Reconstruct a `GMIRouterModel` from a `to_dict()` payload."""
        return cls(**model_dictionary)

    def _record_routing_metadata(self, metadata: GMIRoutingMetadata) -> None:
        self.last_routing_metadata = metadata
        if self._on_routing_metadata is not None:
            self._on_routing_metadata(metadata)

    def _validate_call_args(
        self,
        *,
        response_format: dict[str, Any] | None,
        tools_to_call_from: list[Tool] | None,
        kwargs: dict[str, Any],
    ) -> tuple[RoutingMode | None, float | None]:
        if response_format is not None:
            raise GMIConfigError("GMIRouterModel does not support response_format.")
        if tools_to_call_from:
            raise GMIConfigError(
                "GMIRouterModel (/autoroute) does not support native tool calling "
                "(tools_to_call_from). Use CodeAgent with GMIRouterModel, or use "
                "GMICloudModel with ToolCallingAgent."
            )

        remaining = dict(kwargs)
        mode_override = remaining.pop("mode", None)
        timeout_override = remaining.pop("timeout", None)
        if remaining:
            unsupported = ", ".join(sorted(remaining))
            raise GMIConfigError(
                f"GMIRouterModel (/autoroute) does not support generation parameter(s): "
                f"{unsupported}. Only 'mode' and 'timeout' are supported."
            )
        return mode_override, timeout_override

    def _build_request(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]],
        *,
        stream: bool,
        mode: RoutingMode | None = None,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], float]:
        effective_mode = validate_routing_mode(mode) if mode is not None else self.mode
        effective_timeout = (
            validate_timeout(timeout, "timeout") if timeout is not None else self._config.timeout
        )
        formatted_messages = format_messages_for_autoroute(
            messages,
            custom_role_conversions=self.custom_role_conversions or None,
        )
        payload: dict[str, Any] = {
            "messages": formatted_messages,
            "mode": effective_mode,
            "stream": stream,
        }
        return payload, effective_timeout

    def generate(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        """Run a non-streaming completion through GMI Router `POST /autoroute`."""
        mode_override, timeout_override = self._validate_call_args(
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            kwargs=kwargs,
        )
        payload, effective_timeout = self._build_request(
            messages,
            stream=False,
            mode=mode_override,
            timeout=timeout_override,
        )
        self.rate_limiter.throttle()
        secrets = self._config.secrets()

        body, response_headers = send_json_request(
            self._http_client,
            "POST",
            self.autoroute_url,
            headers=self._config.auth_headers(),
            timeout=effective_timeout,
            context="POST /autoroute",
            secrets=secrets,
            json_body=payload,
        )

        header_rec_id = redact_optional_header(
            response_headers.get("X-Recommendation-ID"), secrets=secrets
        )
        model_field = body.get("model")
        fallback_model = model_field if isinstance(model_field, str) else None

        raw_routing = body.get("routing_metadata")
        if raw_routing is not None or header_rec_id or fallback_model:
            metadata = GMIRoutingMetadata.from_payload(
                raw_routing,
                header_recommendation_id=header_rec_id,
                fallback_model=fallback_model,
            )
            self._record_routing_metadata(metadata)

        role_str, content = _extract_autoroute_message(body)
        if stop_sequences:
            trimmed = remove_content_after_stop_sequences(content, stop_sequences)
            content = trimmed if trimmed is not None else ""

        try:
            role = MessageRole(role_str)
        except ValueError:
            raise GMIInvalidResponseError(
                f"GMI Router returned an unsupported message role: {role_str!r}."
            ) from None

        token_usage = _extract_dict_usage(body.get("usage"))
        return ChatMessage(
            role=role,
            content=content,
            raw=body,
            token_usage=token_usage,
        )

    def generate_stream(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> Generator[ChatMessageStreamDelta, None, None]:
        """Stream SSE completion deltas from GMI Router `POST /autoroute`."""
        mode_override, timeout_override = self._validate_call_args(
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            kwargs=kwargs,
        )
        payload, effective_timeout = self._build_request(
            messages,
            stream=True,
            mode=mode_override,
            timeout=timeout_override,
        )
        self.rate_limiter.throttle()
        secrets = self._config.secrets()

        stop_filter = _StopSequenceFilter(stop_sequences)
        saw_data_frame = False
        saw_done = False
        saw_finish_reason = False
        recorded_metadata = False
        fallback_model: str | None = None
        header_rec_id: str | None = None

        stream_cm = self._http_client.stream(
            "POST",
            self.autoroute_url,
            json=payload,
            headers={
                **self._config.auth_headers(),
                "Accept": "text/event-stream",
            },
            timeout=effective_timeout,
            follow_redirects=False,
        )
        try:
            response = stream_cm.__enter__()
        except HTTP_CLIENT_ERRORS as exc:
            raise map_httpx_exception(exc, secrets=secrets, is_stream=True) from None

        try:
            raise_for_gmi_status(response, secrets=secrets)
            header_rec_id = redact_optional_header(
                response.headers.get("X-Recommendation-ID"), secrets=secrets
            )
            sse_iter = iter(iter_sse_events_from_bytes(response.iter_bytes()))

            while True:
                try:
                    event_name, data_str = next(sse_iter)
                except StopIteration:
                    break
                except UnicodeDecodeError:
                    raise GMIStreamError(
                        "GMI Router stream returned invalid UTF-8 bytes."
                    ) from None
                except HTTP_CLIENT_ERRORS as exc:
                    raise map_httpx_exception(exc, secrets=secrets, is_stream=True) from None

                stripped_data = data_str.strip()
                if event_name == "error":
                    detail = _parse_error_event_payload(stripped_data, secrets=secrets)
                    raise GMIStreamError(detail)

                if not stripped_data and event_name is None:
                    continue

                if stripped_data == "[DONE]":
                    saw_done = True
                    break

                try:
                    frame = json.loads(stripped_data)
                except json.JSONDecodeError:
                    raise GMIStreamError("GMI Router SSE stream returned invalid JSON.") from None

                if not isinstance(frame, dict):
                    raise GMIStreamError("GMI Router SSE stream frame must be a JSON object.")

                saw_data_frame = True

                if frame.get("error") is not None:
                    err_msg = redact_credentials(
                        _extract_stream_error_message(frame["error"]),
                        secrets=secrets,
                    )
                    raise GMIStreamError(f"GMI Router stream error: {err_msg}")

                frame_model = frame.get("model")
                if fallback_model is None and isinstance(frame_model, str) and frame_model.strip():
                    fallback_model = frame_model.strip()

                if _frame_has_finish_reason(frame):
                    saw_finish_reason = True

                raw_meta = frame.get("routing_metadata")
                if event_name == "routing_metadata" or raw_meta is not None:
                    meta_payload = raw_meta if raw_meta is not None else frame
                    effective_fallback = (
                        frame_model
                        if isinstance(frame_model, str) and frame_model.strip()
                        else fallback_model
                    )
                    metadata = GMIRoutingMetadata.from_payload(
                        meta_payload,
                        header_recommendation_id=header_rec_id,
                        fallback_model=effective_fallback,
                    )
                    self._record_routing_metadata(metadata)
                    recorded_metadata = True
                    if "choices" not in frame and "usage" not in frame:
                        continue

                token_usage = _extract_dict_usage(frame.get("usage"))
                if token_usage is not None:
                    yield ChatMessageStreamDelta(content="", token_usage=token_usage)

                delta_text = _extract_sse_delta_content(frame)
                if delta_text is None:
                    continue

                if not stop_filter.active:
                    yield ChatMessageStreamDelta(content=delta_text)
                    continue

                emit_text, matched_stop = stop_filter.feed(delta_text)
                if matched_stop:
                    if emit_text:
                        yield ChatMessageStreamDelta(content=emit_text)
                    break
                if emit_text:
                    yield ChatMessageStreamDelta(content=emit_text)
        finally:
            with contextlib.suppress(*HTTP_CLIENT_ERRORS):
                stream_cm.__exit__(None, None, None)

        if not saw_data_frame:
            if saw_done:
                raise GMIStreamError(
                    "GMI Router stream terminated with [DONE] without emitting any data frames."
                )
            raise GMIInvalidResponseError(
                "GMI Router stream closed without emitting any SSE frames."
            )

        if not stop_filter.stopped and not saw_done and not saw_finish_reason:
            raise GMIStreamError("GMI Router stream ended unexpectedly before completion.")

        if not recorded_metadata and (header_rec_id or fallback_model):
            self._record_routing_metadata(
                GMIRoutingMetadata.from_payload(
                    None,
                    header_recommendation_id=header_rec_id,
                    fallback_model=fallback_model,
                )
            )

        tail = stop_filter.flush()
        if tail:
            yield ChatMessageStreamDelta(content=tail)


def _extract_autoroute_message(body: dict[str, Any]) -> tuple[str, str]:
    message = body.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if not isinstance(content, str):
            raise GMIInvalidResponseError(
                "POST /autoroute response 'message.content' must be a string."
            )
        role = message.get("role", "assistant")
        if not isinstance(role, str) or not role:
            raise GMIInvalidResponseError(
                "POST /autoroute response 'message.role' must be a non-empty string."
            )
        return role, content

    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice_msg = choices[0].get("message")
        if isinstance(choice_msg, dict) and isinstance(choice_msg.get("content"), str):
            role = choice_msg.get("role", "assistant")
            if not isinstance(role, str) or not role:
                raise GMIInvalidResponseError(
                    "POST /autoroute choice 'message.role' must be a non-empty string."
                )
            return role, choice_msg["content"]

    raise GMIInvalidResponseError(
        "POST /autoroute response is missing a valid 'message' object with string 'content'."
    )


def _extract_sse_delta_content(frame: dict[str, Any]) -> str | None:
    choices = frame.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            delta = first.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str):
                    return content
    delta = frame.get("delta")
    if isinstance(delta, dict):
        delta_content = delta.get("content")
        if isinstance(delta_content, str):
            return delta_content
    return None


def _parse_error_event_payload(data_str: str, *, secrets: Sequence[str | None]) -> str:
    if not data_str:
        return "GMI Router stream emitted an error event."
    try:
        parsed = json.loads(data_str)
    except json.JSONDecodeError:
        return f"GMI Router stream error: {redact_credentials(data_str[:512], secrets=secrets)}"

    if isinstance(parsed, dict):
        detail = _extract_stream_error_message(parsed.get("error", parsed))
    else:
        detail = str(parsed)
    return f"GMI Router stream error: {redact_credentials(detail, secrets=secrets)}"


__all__ = ["GMIRouterModel"]
