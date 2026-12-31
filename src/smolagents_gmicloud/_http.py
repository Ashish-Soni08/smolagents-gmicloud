"""Shared HTTP safety, error mapping, response decoding, and message normalization helpers."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from copy import deepcopy
from typing import Any, Protocol

import httpx
import openai
from smolagents.models import ChatMessage, MessageRole, tool_role_conversions

from ._config import redact_credentials
from .exceptions import (
    GMIAPIError,
    GMIAuthError,
    GMICloudError,
    GMIConfigError,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIStreamError,
    GMITransportError,
)

MAX_ERROR_BODY_BYTES = 65_536

_SECRET_KWARG_NAMES = frozenset({"api_key", "token", "authorization", "x-api-key"})


class _ReadableHTTPResponse(Protocol):
    @property
    def is_stream_consumed(self) -> bool: ...

    @property
    def content(self) -> bytes: ...

    def iter_bytes(self) -> Iterator[bytes]: ...


def read_capped_error_body(
    response: _ReadableHTTPResponse,
    *,
    secrets: Sequence[str | None] = (),
    max_bytes: int = MAX_ERROR_BODY_BYTES,
) -> str:
    """Read at most `max_bytes` from an HTTP error response and redact secrets."""
    chunks: list[bytes] = []
    remaining = max_bytes

    try:
        if response.is_stream_consumed:
            raw_bytes = response.content[:max_bytes]
        else:
            for chunk in response.iter_bytes():
                if not chunk:
                    continue
                if len(chunk) >= remaining:
                    chunks.append(chunk[:remaining])
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw_bytes = b"".join(chunks)
    except Exception:
        raw_bytes = b""

    decoded = raw_bytes.decode("utf-8", errors="replace")
    return redact_credentials(decoded, secrets=secrets)


def extract_error_message(body_text: str, status_code: int) -> str:
    """Extract a concise human-readable message from an API error body."""
    stripped = body_text.strip()
    if not stripped:
        return f"HTTP {status_code}"

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped[:512]

    if isinstance(parsed, dict):
        error_field = parsed.get("error")
        if isinstance(error_field, dict):
            msg = error_field.get("message")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()
        elif isinstance(error_field, str) and error_field.strip():
            return error_field.strip()

        for key in ("message", "detail"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    return stripped[:512]


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def raise_for_gmi_status(
    response: httpx.Response,
    *,
    secrets: Sequence[str | None] = (),
) -> None:
    """Raise a typed, credential-redacted `GMICloudError` for non-2xx responses."""
    status = response.status_code
    if 200 <= status < 300:
        return

    request_id = response.headers.get("X-Request-ID") or response.headers.get("X-Recommendation-ID")
    if 300 <= status < 400:
        raise GMIInvalidResponseError(
            f"Unexpected HTTP redirect (HTTP {status}) from GMI Cloud endpoint."
        )

    body = read_capped_error_body(response, secrets=secrets)
    message = redact_credentials(extract_error_message(body, status), secrets=secrets)

    if status in (401, 403):
        raise GMIAuthError(
            message,
            status_code=status,
            response_body=body or None,
            request_id=request_id,
        )
    if status == 429:
        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        raise GMIRateLimitError(
            message,
            status_code=status,
            response_body=body or None,
            request_id=request_id,
            retry_after=retry_after,
        )
    raise GMIAPIError(
        message,
        status_code=status,
        response_body=body or None,
        request_id=request_id,
    )


def decode_json_response(
    response: httpx.Response,
    *,
    context: str,
    secrets: Sequence[str | None] = (),
) -> dict[str, Any]:
    """Strictly decode a UTF-8 non-empty JSON object response."""
    try:
        raw_text = response.content.decode("utf-8")
    except UnicodeDecodeError:
        raise GMIInvalidResponseError(f"{context} returned invalid UTF-8 bytes.") from None

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        raise GMIInvalidResponseError(f"{context} returned invalid JSON.") from None

    if not isinstance(parsed, dict) or not parsed:
        raise GMIInvalidResponseError(f"{context} returned an empty or non-object JSON payload.")

    return parsed


def map_openai_exception(
    exc: Exception,
    *,
    secrets: Sequence[str | None] = (),
    is_stream: bool = False,
) -> GMICloudError:
    """Convert an `openai` or `httpx` exception into a redacted `GMICloudError`."""
    if isinstance(exc, GMICloudError):
        return exc

    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        response = exc.response
        request_id: str | None = None
        body = ""
        retry_after: float | None = None
        if response is not None:
            request_id = response.headers.get("X-Request-ID") or response.headers.get(
                "X-Recommendation-ID"
            )
            body = read_capped_error_body(response, secrets=secrets)
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        raw_msg = extract_error_message(body, status) if body else str(exc)
        message = redact_credentials(raw_msg, secrets=secrets)
        if status in (401, 403):
            return GMIAuthError(
                message,
                status_code=status,
                response_body=body or None,
                request_id=request_id,
            )
        if status == 429:
            return GMIRateLimitError(
                message,
                status_code=status,
                response_body=body or None,
                request_id=request_id,
                retry_after=retry_after,
            )
        if 300 <= status < 400:
            return GMIInvalidResponseError(
                f"Unexpected HTTP redirect (HTTP {status}) from GMI Cloud endpoint."
            )
        return GMIAPIError(
            message,
            status_code=status,
            response_body=body or None,
            request_id=request_id,
        )

    redacted_detail = redact_credentials(str(exc), secrets=secrets) or type(exc).__name__

    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError, httpx.HTTPError)):
        if is_stream:
            return GMIStreamError(f"GMI Cloud stream transport error: {redacted_detail}")
        return GMITransportError(f"GMI Cloud transport error: {redacted_detail}")

    if isinstance(exc, openai.APIError):
        if is_stream:
            return GMIStreamError(f"GMI Cloud stream API error: {redacted_detail}")
        return GMITransportError(f"GMI Cloud API client error: {redacted_detail}")

    if is_stream:
        return GMIStreamError(f"GMI Cloud stream error: {redacted_detail}")
    return GMITransportError(f"Unexpected GMI Cloud client error: {redacted_detail}")


def map_httpx_exception(
    exc: Exception,
    *,
    secrets: Sequence[str | None] = (),
    is_stream: bool = False,
) -> GMICloudError:
    """Convert an `httpx` or I/O exception into a redacted `GMICloudError`."""
    if isinstance(exc, GMICloudError):
        return exc

    redacted_detail = redact_credentials(str(exc), secrets=secrets) or type(exc).__name__
    if is_stream:
        return GMIStreamError(f"GMI Router stream error: {redacted_detail}")
    return GMITransportError(f"GMI Cloud transport error: {redacted_detail}")


def iter_sse_events(lines: Iterator[str]) -> Iterator[tuple[str | None, str]]:
    """Parse SSE lines into `(event_name, data_payload)` tuples per the SSE spec."""
    event_name: str | None = None
    data_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            if data_lines or event_name is not None:
                yield (event_name, "\n".join(data_lines))
                event_name = None
                data_lines = []
            continue

        if line.startswith(":"):
            continue

        field_name, sep, value = line.partition(":")
        if sep:
            if value.startswith(" "):
                value = value[1:]
        else:
            value = ""

        if field_name == "event":
            event_name = value
        elif field_name == "data":
            data_lines.append(value)

    if data_lines or event_name is not None:
        yield (event_name, "\n".join(data_lines))


def normalize_messages_for_smolagents(
    messages: Sequence[ChatMessage | dict[str, Any]],
) -> list[ChatMessage | dict[str, Any]]:
    """Normalize plain-string content to text blocks before `get_clean_message_list`.

    `smolagents.models.get_clean_message_list` expects `list[dict]` content whenever merging
    consecutive messages of the same role or when `flatten_messages_as_text=True`. Normalizing
    `str` content up front ensures both direct dict calls and agent calls work reliably.
    """
    normalized: list[ChatMessage | dict[str, Any]] = []
    for item in messages:
        if isinstance(item, ChatMessage):
            msg_copy = deepcopy(item)
            if isinstance(msg_copy.content, str):
                msg_copy.content = [{"type": "text", "text": msg_copy.content}]
            elif msg_copy.content is None:
                msg_copy.content = [{"type": "text", "text": ""}]
            normalized.append(msg_copy)
        elif isinstance(item, dict):
            dict_copy = deepcopy(item)
            content = dict_copy.get("content")
            if isinstance(content, str):
                dict_copy["content"] = [{"type": "text", "text": content}]
            elif content is None:
                dict_copy["content"] = [{"type": "text", "text": ""}]
            normalized.append(dict_copy)
        else:
            raise GMIConfigError(f"Unsupported message type: {type(item).__name__}.")
    return normalized


def format_messages_for_autoroute(
    messages: Sequence[ChatMessage | dict[str, Any]],
    *,
    custom_role_conversions: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Convert `smolagents` `ChatMessage` or dict messages into `/autoroute` text messages."""
    if not messages:
        raise GMIConfigError("messages must not be empty.")

    role_map: dict[str, str] = {
        k.value if isinstance(k, MessageRole) else str(k): (
            v.value if isinstance(v, MessageRole) else str(v)
        )
        for k, v in (custom_role_conversions or tool_role_conversions).items()
    }
    valid_roles = set(MessageRole.roles())

    formatted: list[dict[str, str]] = []
    for item in messages:
        if isinstance(item, dict):
            raw_role = item.get("role")
            raw_content = item.get("content")
            raw_tool_calls = item.get("tool_calls")
        elif isinstance(item, ChatMessage):
            raw_role = item.role
            raw_content = item.content
            raw_tool_calls = item.tool_calls
        else:
            raise GMIConfigError(f"Unsupported message type: {type(item).__name__}.")

        role_str = raw_role.value if isinstance(raw_role, MessageRole) else str(raw_role)
        if role_str not in valid_roles:
            allowed = ", ".join(sorted(valid_roles))
            raise GMIConfigError(
                f"Unsupported message role {role_str!r}. Expected one of: {allowed}."
            )

        mapped_role = role_map.get(role_str, role_str)
        text = _extract_text_content(raw_content, raw_tool_calls)

        if formatted and formatted[-1]["role"] == mapped_role:
            if formatted[-1]["content"] and text:
                formatted[-1]["content"] = f"{formatted[-1]['content']}\n{text}"
            elif text:
                formatted[-1]["content"] = text
        else:
            formatted.append({"role": mapped_role, "content": text})

    return formatted


def _extract_text_content(content: Any, tool_calls: Any) -> str:
    parts: list[str] = []
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for element in content:
            if isinstance(element, dict):
                if isinstance(element.get("text"), str):
                    parts.append(element["text"])
                elif element.get("type") in ("image", "image_url"):
                    raise GMIConfigError(
                        "GMIRouterModel only supports text messages; "
                        "image inputs are not supported by /autoroute."
                    )
            elif isinstance(element, str):
                parts.append(element)
    elif content is not None:
        parts.append(str(content))

    if not parts and tool_calls:
        serialized_calls: list[str] = []
        for tc in tool_calls:
            if hasattr(tc, "function"):
                serialized_calls.append(
                    json.dumps(
                        {"tool": tc.function.name, "arguments": tc.function.arguments},
                        default=str,
                    )
                )
            elif isinstance(tc, dict):
                serialized_calls.append(json.dumps(tc, default=str))
        if serialized_calls:
            parts.append("\n".join(serialized_calls))

    return "\n".join(parts)


def strip_secret_kwargs(data: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of `data` excluding any credential-like keys."""
    return {k: v for k, v in data.items() if k.lower() not in _SECRET_KWARG_NAMES}


__all__ = [
    "MAX_ERROR_BODY_BYTES",
    "decode_json_response",
    "extract_error_message",
    "format_messages_for_autoroute",
    "iter_sse_events",
    "map_httpx_exception",
    "map_openai_exception",
    "normalize_messages_for_smolagents",
    "raise_for_gmi_status",
    "read_capped_error_body",
    "strip_secret_kwargs",
]
