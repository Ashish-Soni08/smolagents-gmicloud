"""Native Hugging Face smolagents model for GMI Cloud Inference Engine."""

from __future__ import annotations

import json
from collections.abc import Generator, Sequence
from typing import Any

import httpx
import openai
from smolagents.models import (
    ApiModel,
    ChatMessage,
    ChatMessageStreamDelta,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    ChatMessageToolCallStreamDelta,
    MessageRole,
    OpenAIModel,
    remove_content_after_stop_sequences,
)
from smolagents.monitoring import TokenUsage
from smolagents.tools import Tool

from ._config import (
    DEFAULT_TIMEOUT,
    GMICloudConfig,
    redact_credentials,
    validate_header_value,
    validate_timeout,
)
from ._http import (
    OPENAI_TRANSPORT_ERRORS,
    _StopSequenceFilter,
    map_openai_exception,
    normalize_messages_for_smolagents,
    send_json_request,
    strip_secret_kwargs,
    validate_http_client,
)
from .exceptions import GMICloudError, GMIConfigError, GMIInvalidResponseError, GMIStreamError
from .types import DEFAULT_MODEL_ID, GMIModelInfo


def _validate_model_id(model_id: str) -> str:
    if not isinstance(model_id, str) or not model_id.strip():
        raise GMIConfigError("model_id must be a non-empty string.")
    if model_id != model_id.strip():
        raise GMIConfigError("model_id must not contain leading or trailing whitespace.")
    return model_id


def _validate_max_retries(max_retries: int) -> int:
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise GMIConfigError("max_retries must be a non-negative integer.")
    return max_retries


def _extract_token_usage(usage: Any) -> TokenUsage | None:
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    if (
        isinstance(prompt_tokens, int)
        and not isinstance(prompt_tokens, bool)
        and isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
    ):
        return TokenUsage(input_tokens=prompt_tokens, output_tokens=completion_tokens)
    return None


def _coerce_message_role(role: Any) -> MessageRole:
    if isinstance(role, MessageRole):
        return role
    if isinstance(role, str):
        try:
            return MessageRole(role)
        except ValueError:
            raise GMIInvalidResponseError(
                f"GMI Cloud returned an unsupported message role: {role!r}."
            ) from None
    raise GMIInvalidResponseError("GMI Cloud response message is missing a valid 'role'.")


def _extract_tool_calls(raw_tool_calls: Any) -> list[ChatMessageToolCall] | None:
    if not raw_tool_calls:
        return None

    result: list[ChatMessageToolCall] = []
    for tool_call in raw_tool_calls:
        if isinstance(tool_call, ChatMessageToolCall):
            result.append(tool_call)
            continue

        tc_id = getattr(tool_call, "id", None)
        tc_type = getattr(tool_call, "type", None) or "function"
        tc_func = getattr(tool_call, "function", None)
        if tc_func is None and isinstance(tool_call, dict):
            tc_id = tool_call.get("id")
            tc_type = tool_call.get("type") or "function"
            tc_func = tool_call.get("function")

        if tc_func is None:
            raise GMIInvalidResponseError("GMI Cloud tool_calls entry is missing 'function'.")

        if isinstance(tc_func, dict):
            name = tc_func.get("name")
            arguments = tc_func.get("arguments", "")
        else:
            name = getattr(tc_func, "name", None)
            arguments = getattr(tc_func, "arguments", "")

        if not isinstance(name, str) or not name:
            raise GMIInvalidResponseError(
                "GMI Cloud tool_calls entry is missing a valid function 'name'."
            )

        result.append(
            ChatMessageToolCall(
                id=str(tc_id or ""),
                type=str(tc_type),
                function=ChatMessageToolCallFunction(
                    name=name,
                    arguments=arguments if arguments is not None else "",
                ),
            )
        )
    return result


class GMICloudModel(OpenAIModel):
    """Hugging Face `smolagents` model for the GMI Cloud Inference Engine.

    Connects to GMI Cloud's OpenAI-compatible endpoint (`https://api.gmi-serving.com/v1`)
    using `GMI_API_KEY` and optional `X-Organization-ID` (`GMI_ORG_ID`). Compatible with
    both `ToolCallingAgent` and `CodeAgent`, as well as direct `generate()` and
    `generate_stream()` calls.

    Parameters:
        model_id: GMI Cloud model identifier (defaults to `deepseek-ai/DeepSeek-V4-Flash-0731`).
        api_key: GMI Cloud API key. Falls back to the `GMI_API_KEY` environment variable.
        base_url: Inference Engine base URL. Falls back to `GMI_BASE_URL` or
            `https://api.gmi-serving.com/v1`.
        api_base: Alias for `base_url` matching `smolagents.OpenAIModel`.
        organization_id: Optional organization ID sent as `X-Organization-ID`. Falls back
            to `GMI_ORG_ID`.
        timeout: Request timeout in seconds (default `120.0`).
        max_retries: Maximum retries performed by the underlying OpenAI HTTP client (default `2`).
        client: Optional pre-configured `openai.OpenAI` client instance.
        http_client: Optional `httpx.Client` (must have `follow_redirects=False`) shared by
            inference requests and `list_models()`.
        client_kwargs: Additional non-secret keyword arguments passed to `openai.OpenAI`
            (do not pass `http_client` here; use the top-level `http_client` parameter).
        custom_role_conversions: Optional role conversion map passed to `smolagents`.
        flatten_messages_as_text: Whether to flatten structured messages to plain text.
        requests_per_minute: Optional client-side rate limit in requests per minute.
        retry: Whether to enable `smolagents.ApiModel` rate-limit retrying (default `False`).
        **kwargs: Default completion parameters forwarded to `/chat/completions`
            (for example `temperature` or `max_tokens`).
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        api_base: str | None = None,
        organization_id: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = 2,
        client: openai.OpenAI | None = None,
        http_client: httpx.Client | None = None,
        client_kwargs: dict[str, Any] | None = None,
        custom_role_conversions: dict[str, str] | None = None,
        flatten_messages_as_text: bool = False,
        requests_per_minute: float | None = None,
        retry: bool = False,
        **kwargs: Any,
    ) -> None:
        validated_model_id = _validate_model_id(model_id)
        validated_retries = _validate_max_retries(max_retries)
        validated_http_client = validate_http_client(http_client)

        if (
            base_url is not None
            and api_base is not None
            and base_url.rstrip("/") != api_base.rstrip("/")
        ):
            raise GMIConfigError(
                "Pass either base_url or api_base, not conflicting values for both."
            )
        resolved_base_url = base_url if base_url is not None else api_base

        extra_client_kwargs = dict(client_kwargs or {})
        if "http_client" in extra_client_kwargs:
            raise GMIConfigError(
                "Pass http_client directly to GMICloudModel(..., http_client=...) "
                "instead of inside client_kwargs."
            )

        self._config = GMICloudConfig.from_env(
            api_key=api_key,
            base_url=resolved_base_url,
            organization_id=organization_id,
            timeout=timeout,
        )
        self._max_retries = validated_retries
        self._requests_per_minute = requests_per_minute
        self._retry = retry
        self._owns_http_client = validated_http_client is None and client is None
        self._http_client: httpx.Client | None = (
            validated_http_client
            if validated_http_client is not None
            else (
                httpx.Client(timeout=self._config.timeout, follow_redirects=False)
                if client is None
                else None
            )
        )

        raw_default_headers = extra_client_kwargs.pop("default_headers", None)
        validated_extra_headers: dict[str, str] = {}
        if raw_default_headers is not None:
            if not isinstance(raw_default_headers, dict):
                raise GMIConfigError("client_kwargs['default_headers'] must be a dictionary.")
            for header_name, header_val in raw_default_headers.items():
                if not isinstance(header_name, str) or not header_name.strip():
                    raise GMIConfigError(
                        "Header names in default_headers must be non-empty strings."
                    )
                if header_name.lower() == "authorization":
                    raise GMIConfigError(
                        "Pass api_key instead of setting Authorization in default_headers."
                    )
                validate_header_value(header_name, "header name")
                validate_header_value(header_val, f"default_headers[{header_name!r}]")
                validated_extra_headers[header_name] = header_val

        self._extra_headers = validated_extra_headers
        self._extra_client_kwargs = strip_secret_kwargs(extra_client_kwargs)

        # Keep sanitized metadata attributes without ever storing api_key in public attributes.
        self.api_base = self._config.base_url
        self.base_url = self._config.base_url
        self.organization_id = self._config.organization_id
        self.timeout = self._config.timeout
        self.client_kwargs = {
            **self._extra_client_kwargs,
            "base_url": self._config.base_url,
            "timeout": self._config.timeout,
            "max_retries": self._max_retries,
        }

        safe_kwargs = strip_secret_kwargs(kwargs)
        ApiModel.__init__(
            self,
            model_id=validated_model_id,
            custom_role_conversions=custom_role_conversions,
            client=client,
            requests_per_minute=requests_per_minute,
            retry=retry,
            flatten_messages_as_text=flatten_messages_as_text,
            **safe_kwargs,
        )

    def create_client(self) -> openai.OpenAI:
        """Create the underlying `openai.OpenAI` client configured for GMI Cloud."""
        headers = {**self._extra_headers, **self._config.extra_headers()}
        kwargs: dict[str, Any] = {
            **self._extra_client_kwargs,
            "api_key": self._config.api_key,
            "base_url": self._config.base_url,
            "timeout": self._config.timeout,
            "max_retries": self._max_retries,
        }
        if headers:
            kwargs["default_headers"] = headers
        if self._http_client is not None:
            kwargs["http_client"] = self._http_client
        return openai.OpenAI(**kwargs)

    def close(self) -> None:
        """Close the internally owned HTTP client, if one was created by this instance."""
        if self._owns_http_client and self._http_client is not None:
            self._http_client.close()

    def __enter__(self) -> GMICloudModel:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"GMICloudModel(model_id={self.model_id!r}, "
            f"base_url={self._config.base_url!r}, "
            f"api_key='[REDACTED]')"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize non-secret model configuration to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            **strip_secret_kwargs(self.kwargs),
            "model_id": self.model_id,
            "base_url": self._config.base_url,
            "timeout": self._config.timeout,
            "max_retries": self._max_retries,
            "flatten_messages_as_text": self.flatten_messages_as_text,
        }
        if self._config.organization_id is not None:
            data["organization_id"] = self._config.organization_id
        if self.custom_role_conversions:
            data["custom_role_conversions"] = dict(self.custom_role_conversions)
        if self._requests_per_minute is not None:
            data["requests_per_minute"] = self._requests_per_minute
        if self._retry:
            data["retry"] = self._retry
        safe_headers = strip_secret_kwargs(self._extra_headers)
        if safe_headers:
            data["client_kwargs"] = {"default_headers": safe_headers}
        return data

    @classmethod
    def from_dict(cls, model_dictionary: dict[str, Any]) -> GMICloudModel:
        """Reconstruct a `GMICloudModel` from a `to_dict()` payload."""
        return cls(**model_dictionary)

    def _build_completion_kwargs(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]],
        *,
        stop_sequences: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        normalized = normalize_messages_for_smolagents(messages)
        prepared: dict[str, Any] = self._prepare_completion_kwargs(
            messages=normalized,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            model=self.model_id,
            custom_role_conversions=self.custom_role_conversions,
            convert_images_to_image_urls=True,
            **kwargs,
        )
        return prepared

    def generate(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        """Generate a single completion from GMI Cloud Inference Engine."""
        completion_kwargs = self._build_completion_kwargs(
            messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            **kwargs,
        )
        self._apply_rate_limit()
        secrets = self._config.secrets()

        try:
            response = self.retryer(self.client.chat.completions.create, **completion_kwargs)
        except GMICloudError:
            raise
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise GMIInvalidResponseError(
                "GMI Cloud chat completion returned invalid JSON or UTF-8."
            ) from None
        except OPENAI_TRANSPORT_ERRORS as exc:
            raise map_openai_exception(exc, secrets=secrets, is_stream=False) from None

        choices = getattr(response, "choices", None)
        if not isinstance(choices, list) or not choices:
            raise GMIInvalidResponseError(
                f"GMI Cloud returned no choices for model {self.model_id!r}."
            )

        message = getattr(choices[0], "message", None)
        if message is None:
            raise GMIInvalidResponseError("GMI Cloud choice is missing 'message'.")

        role = _coerce_message_role(getattr(message, "role", None))
        content = getattr(message, "content", None)
        if content is not None and not isinstance(content, str):
            raise GMIInvalidResponseError(
                "GMI Cloud response message 'content' must be a string or null."
            )

        tool_calls = _extract_tool_calls(getattr(message, "tool_calls", None))
        if content is None and not tool_calls:
            raise GMIInvalidResponseError(
                "GMI Cloud returned an empty completion with neither content nor tool calls."
            )

        if stop_sequences is not None and not self.supports_stop_parameter:
            content = remove_content_after_stop_sequences(content, stop_sequences)

        token_usage = _extract_token_usage(getattr(response, "usage", None))
        return ChatMessage(
            role=role,
            content=content,
            tool_calls=tool_calls,
            raw=response,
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
        """Stream completion deltas from GMI Cloud Inference Engine."""
        completion_kwargs = self._build_completion_kwargs(
            messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            **kwargs,
        )
        completion_kwargs.pop("stream", None)
        completion_kwargs.setdefault("stream_options", {"include_usage": True})

        self._apply_rate_limit()
        secrets = self._config.secrets()

        try:
            stream = self.retryer(
                self.client.chat.completions.create,
                **completion_kwargs,
                stream=True,
            )
        except GMICloudError:
            raise
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise GMIInvalidResponseError(
                "GMI Cloud stream returned invalid JSON or UTF-8."
            ) from None
        except OPENAI_TRANSPORT_ERRORS as exc:
            raise map_openai_exception(exc, secrets=secrets, is_stream=True) from None

        active_stops = (
            stop_sequences
            if stop_sequences is not None and not self.supports_stop_parameter
            else []
        )
        stop_filter = _StopSequenceFilter(active_stops)
        saw_any_event = False
        stream_iter = iter(stream)

        try:
            while True:
                try:
                    event = next(stream_iter)
                except StopIteration:
                    break
                except GMICloudError:
                    raise
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise GMIStreamError(
                        "GMI Cloud stream emitted invalid JSON or UTF-8."
                    ) from None
                except OPENAI_TRANSPORT_ERRORS as exc:
                    raise map_openai_exception(exc, secrets=secrets, is_stream=True) from None

                saw_any_event = True
                token_usage = _extract_token_usage(getattr(event, "usage", None))
                if token_usage is not None:
                    yield ChatMessageStreamDelta(content="", token_usage=token_usage)

                choices = getattr(event, "choices", None)
                if not choices:
                    continue

                choice = choices[0]
                delta = getattr(choice, "delta", None)
                if delta is None:
                    if not getattr(choice, "finish_reason", None):
                        raise GMIInvalidResponseError("GMI Cloud stream event is missing 'delta'.")
                    continue

                tool_call_deltas = _extract_tool_call_stream_deltas(
                    getattr(delta, "tool_calls", None)
                )
                chunk_content = getattr(delta, "content", None)

                if stop_filter.active and isinstance(chunk_content, str):
                    emit_text, matched_stop = stop_filter.feed(chunk_content)
                    if matched_stop:
                        if emit_text or tool_call_deltas:
                            yield ChatMessageStreamDelta(
                                content=emit_text or None,
                                tool_calls=tool_call_deltas,
                            )
                        break
                    if emit_text or tool_call_deltas:
                        yield ChatMessageStreamDelta(
                            content=emit_text or None,
                            tool_calls=tool_call_deltas,
                        )
                elif chunk_content is not None or tool_call_deltas is not None:
                    yield ChatMessageStreamDelta(
                        content=chunk_content,
                        tool_calls=tool_call_deltas,
                    )
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()

        if not saw_any_event:
            raise GMIInvalidResponseError("GMI Cloud stream closed without emitting any events.")

        tail = stop_filter.flush()
        if tail:
            yield ChatMessageStreamDelta(content=tail)

    def list_models(self, *, timeout: float | None = None) -> list[GMIModelInfo]:
        """Fetch available models from `GET {base_url}/models`.

        Raises `GMIInvalidResponseError` if the endpoint returns invalid UTF-8,
        invalid JSON, an empty JSON object, or a payload missing a valid `data` list.
        """
        effective_timeout = (
            validate_timeout(timeout, "timeout") if timeout is not None else self._config.timeout
        )
        url = f"{self._config.base_url}/models"
        headers = {**self._extra_headers, **self._config.auth_headers()}
        secrets = self._config.secrets()

        if self._http_client is not None:
            payload, _ = send_json_request(
                self._http_client,
                "GET",
                url,
                headers=headers,
                timeout=effective_timeout,
                context="GET /models",
                secrets=secrets,
            )
        else:
            with httpx.Client(timeout=effective_timeout, follow_redirects=False) as temp_client:
                payload, _ = send_json_request(
                    temp_client,
                    "GET",
                    url,
                    headers=headers,
                    timeout=effective_timeout,
                    context="GET /models",
                    secrets=secrets,
                )

        data = payload.get("data")
        if not isinstance(data, list):
            raise GMIInvalidResponseError(
                redact_credentials(
                    "GET /models response is missing a 'data' list.",
                    secrets=secrets,
                )
            )

        return [GMIModelInfo.from_dict(item) for item in data]


def _extract_tool_call_stream_deltas(
    raw_tc_deltas: Any,
) -> list[ChatMessageToolCallStreamDelta] | None:
    if not raw_tc_deltas:
        return None
    tool_call_deltas: list[ChatMessageToolCallStreamDelta] = []
    for tc_delta in raw_tc_deltas:
        fn = getattr(tc_delta, "function", None)
        fn_obj = (
            ChatMessageToolCallFunction(
                name=getattr(fn, "name", None) or "",
                arguments=getattr(fn, "arguments", None) or "",
            )
            if fn is not None
            else None
        )
        tool_call_deltas.append(
            ChatMessageToolCallStreamDelta(
                index=getattr(tc_delta, "index", None),
                id=getattr(tc_delta, "id", None),
                type=getattr(tc_delta, "type", None),
                function=fn_obj,
            )
        )
    return tool_call_deltas


__all__ = ["GMICloudModel"]
