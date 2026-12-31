"""Native Hugging Face smolagents model for GMI Router (/autoroute)."""

from __future__ import annotations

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
    decode_json_response,
    format_messages_for_autoroute,
    iter_sse_events,
    map_httpx_exception,
    raise_for_gmi_status,
    strip_secret_kwargs,
)
from .exceptions import (
    GMICloudError,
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


class GMIRouterModel(Model):
    """Hugging Face `smolagents` model backed by GMI Router (`POST /autoroute`).

    GMI Router automatically selects a model per prompt across `cost`, `balanced`, or
    `quality` routing modes and returns typed `GMIRoutingMetadata` describing the chosen
    model, task type, fallbacks, and recommendation ID.

    Works directly with `generate()` / `generate_stream()` as well as `CodeAgent` (which
    executes Python code blocks emitted in assistant text).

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
        http_client: Optional custom `httpx.Client` (useful for pooling, proxies, or testing).
        custom_role_conversions: Optional mapping of `smolagents` roles to wire roles.
        requests_per_minute: Optional client-side rate limit in requests per minute.
        model_id: Optional display identifier used by `smolagents` logging (defaults to
            `f"gmi-router/{mode}"`).
        **kwargs: Additional non-secret metadata stored on the model.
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
        validated_mode = validate_routing_mode(mode)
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
        self._owns_http_client = http_client is None
        self._http_client: httpx.Client = (
            http_client
            if http_client is not None
            else httpx.Client(timeout=self._config.timeout, follow_redirects=False)
        )
        self.rate_limiter = RateLimiter(requests_per_minute)

        effective_model_id = model_id if model_id is not None else f"gmi-router/{validated_mode}"
        super().__init__(
            model_id=effective_model_id,
            flatten_messages_as_text=True,
            **strip_secret_kwargs(kwargs),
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
            **strip_secret_kwargs(self.kwargs),
            "model_id": self.model_id,
            "mode": self.mode,
            "router_base_url": self._config.router_base_url,
            "timeout": self._config.timeout,
        }
        if self._config.organization_id is not None:
            data["organization_id"] = self._config.organization_id
        if self.custom_role_conversions:
            data["custom_role_conversions"] = dict(self.custom_role_conversions)
        return data

    @classmethod
    def from_dict(cls, model_dictionary: dict[str, Any]) -> GMIRouterModel:
        """Reconstruct a `GMIRouterModel` from a `to_dict()` payload."""
        return cls(**model_dictionary)

    def _record_routing_metadata(self, metadata: GMIRoutingMetadata) -> None:
        self.last_routing_metadata = metadata
        if self._on_routing_metadata is not None:
            self._on_routing_metadata(metadata)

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
        del tools_to_call_from
        if response_format is not None:
            raise GMIConfigError("GMIRouterModel does not support response_format.")

        mode_override = kwargs.pop("mode", None)
        timeout_override = kwargs.pop("timeout", None)
        payload, effective_timeout = self._build_request(
            messages,
            stream=False,
            mode=mode_override,
            timeout=timeout_override,
        )
        self.rate_limiter.throttle()
        secrets = (self._config.api_key,)

        try:
            response = self._http_client.post(
                self.autoroute_url,
                json=payload,
                headers=self._config.auth_headers(),
                timeout=effective_timeout,
                follow_redirects=False,
            )
        except GMICloudError:
            raise
        except Exception as exc:
            raise map_httpx_exception(exc, secrets=secrets, is_stream=False) from None

        raise_for_gmi_status(response, secrets=secrets)
        body = decode_json_response(response, context="POST /autoroute", secrets=secrets)

        header_rec_id = response.headers.get("X-Recommendation-ID")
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
        del tools_to_call_from
        if response_format is not None:
            raise GMIConfigError("GMIRouterModel does not support response_format.")

        mode_override = kwargs.pop("mode", None)
        timeout_override = kwargs.pop("timeout", None)
        payload, effective_timeout = self._build_request(
            messages,
            stream=True,
            mode=mode_override,
            timeout=timeout_override,
        )
        self.rate_limiter.throttle()
        secrets = (self._config.api_key,)

        active_stops = [s for s in (stop_sequences or []) if s]
        max_stop_len = max((len(s) for s in active_stops), default=0)
        pending_text = ""
        stopped = False
        saw_any_frame = False
        recorded_metadata = False

        try:
            with self._http_client.stream(
                "POST",
                self.autoroute_url,
                json=payload,
                headers={
                    **self._config.auth_headers(),
                    "Accept": "text/event-stream",
                },
                timeout=effective_timeout,
                follow_redirects=False,
            ) as response:
                raise_for_gmi_status(response, secrets=secrets)
                header_rec_id = response.headers.get("X-Recommendation-ID")

                for event_name, data_str in iter_sse_events(response.iter_lines()):
                    stripped_data = data_str.strip()
                    if not stripped_data and event_name is None:
                        continue

                    if stripped_data == "[DONE]":
                        saw_any_frame = True
                        break

                    if event_name == "error":
                        detail = _parse_error_event_payload(stripped_data, secrets=secrets)
                        raise GMIStreamError(detail)

                    try:
                        frame = json.loads(stripped_data)
                    except json.JSONDecodeError:
                        raise GMIStreamError(
                            "GMI Router SSE stream returned invalid JSON."
                        ) from None

                    if not isinstance(frame, dict):
                        raise GMIStreamError("GMI Router SSE stream frame must be a JSON object.")

                    saw_any_frame = True

                    if frame.get("error") is not None:
                        err_msg = redact_credentials(
                            _extract_stream_error_message(frame["error"]),
                            secrets=secrets,
                        )
                        raise GMIStreamError(f"GMI Router stream error: {err_msg}")

                    if event_name == "routing_metadata" or "routing_metadata" in frame:
                        meta_payload = frame.get("routing_metadata", frame)
                        frame_model = frame.get("model")
                        metadata = GMIRoutingMetadata.from_payload(
                            meta_payload,
                            header_recommendation_id=header_rec_id,
                            fallback_model=frame_model if isinstance(frame_model, str) else None,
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

                    if not active_stops:
                        yield ChatMessageStreamDelta(content=delta_text)
                        continue

                    pending_text += delta_text
                    earliest_idx = -1
                    for stop_seq in active_stops:
                        idx = pending_text.find(stop_seq)
                        if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                            earliest_idx = idx
                    if earliest_idx != -1:
                        prefix = pending_text[:earliest_idx]
                        pending_text = ""
                        stopped = True
                        if prefix:
                            yield ChatMessageStreamDelta(content=prefix)
                        break

                    safe_len = len(pending_text) - (max_stop_len - 1)
                    if safe_len > 0:
                        emit_text = pending_text[:safe_len]
                        pending_text = pending_text[safe_len:]
                        yield ChatMessageStreamDelta(content=emit_text)

                if header_rec_id and not recorded_metadata:
                    self._record_routing_metadata(
                        GMIRoutingMetadata.from_payload(
                            None,
                            header_recommendation_id=header_rec_id,
                        )
                    )
                    recorded_metadata = True
        except GMICloudError:
            raise
        except UnicodeDecodeError:
            raise GMIStreamError("GMI Router stream returned invalid UTF-8 bytes.") from None
        except Exception as exc:
            raise map_httpx_exception(exc, secrets=secrets, is_stream=True) from None

        if not saw_any_frame:
            raise GMIInvalidResponseError(
                "GMI Router stream closed without emitting any SSE frames."
            )

        if pending_text and not stopped:
            yield ChatMessageStreamDelta(content=pending_text)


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


def _parse_error_event_payload(data_str: str, *, secrets: tuple[str, ...]) -> str:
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
