"""Shared HTTP safety, error mapping, response decoding, and message normalization helpers."""

from __future__ import annotations

import codecs
import importlib
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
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
_SSE_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")


def _load_http_error_types() -> tuple[type[Exception], ...]:
    error_types: list[type[Exception]] = [httpx.HTTPError]
    try:
        httpx2_mod = importlib.import_module("httpx2")
    except ImportError:
        httpx2_mod = None
    if httpx2_mod is not None:
        httpx2_error = getattr(httpx2_mod, "HTTPError", None)
        if isinstance(httpx2_error, type) and issubclass(httpx2_error, Exception):
            error_types.append(httpx2_error)
    return tuple(error_types)


HTTP_CLIENT_ERRORS: tuple[type[Exception], ...] = _load_http_error_types()
OPENAI_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (openai.APIError, *HTTP_CLIENT_ERRORS)
_BODY_READ_ERRORS: tuple[type[Exception], ...] = (*HTTP_CLIENT_ERRORS, OSError)


class _ReadableHTTPResponse(Protocol):
    @property
    def is_stream_consumed(self) -> bool: ...

    @property
    def content(self) -> bytes: ...

    def iter_bytes(self) -> Iterator[bytes]: ...


def validate_http_client(http_client: httpx.Client | None) -> httpx.Client | None:
    """Validate that a caller-supplied `httpx.Client` disables automatic redirects."""
    if http_client is None:
        return None
    if not isinstance(http_client, httpx.Client):
        raise GMIConfigError("http_client must be an httpx.Client instance.")
    if getattr(http_client, "follow_redirects", False):
        raise GMIConfigError(
            "http_client must have follow_redirects=False to prevent leaking "
            "credentials or organization headers across redirects."
        )
    return http_client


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
    except _BODY_READ_ERRORS:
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
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def redact_optional_header(
    value: str | None,
    *,
    secrets: Sequence[str | None] = (),
) -> str | None:
    """Strip and redact an optional response header value."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return redact_credentials(stripped, secrets=secrets)


def _build_status_error(
    status: int,
    *,
    response: _ReadableHTTPResponse | None = None,
    headers: Mapping[str, str] | None = None,
    fallback_message: str | None = None,
    secrets: Sequence[str | None] = (),
) -> GMICloudError:
    """Build a typed, credential-redacted `GMICloudError` for a non-2xx HTTP status."""
    if 300 <= status < 400:
        return GMIInvalidResponseError(
            f"Unexpected HTTP redirect (HTTP {status}) from GMI Cloud endpoint."
        )

    raw_request_id: str | None = None
    retry_after_header: str | None = None
    if headers is not None:
        raw_request_id = headers.get("X-Request-ID") or headers.get("X-Recommendation-ID")
        retry_after_header = headers.get("Retry-After")

    request_id = redact_optional_header(raw_request_id, secrets=secrets)
    body = read_capped_error_body(response, secrets=secrets) if response is not None else ""
    raw_msg = (
        extract_error_message(body, status) if body else (fallback_message or f"HTTP {status}")
    )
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
            retry_after=_parse_retry_after(retry_after_header),
        )
    return GMIAPIError(
        message,
        status_code=status,
        response_body=body or None,
        request_id=request_id,
    )


def raise_for_gmi_status(
    response: httpx.Response,
    *,
    secrets: Sequence[str | None] = (),
) -> None:
    """Raise a typed, credential-redacted `GMICloudError` for non-2xx responses."""
    if 200 <= response.status_code < 300:
        return
    raise _build_status_error(
        response.status_code,
        response=response,
        headers=response.headers,
        secrets=secrets,
    )


def decode_json_response(
    response: httpx.Response,
    *,
    context: str,
    secrets: Sequence[str | None] = (),
) -> dict[str, Any]:
    """Strictly decode a UTF-8 non-empty JSON object response."""
    del secrets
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


def send_json_request(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    context: str,
    secrets: Sequence[str | None] = (),
    json_body: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], httpx.Headers]:
    """Send a JSON HTTP request with bounded 64 KiB error reads and strict decoding."""
    request_kwargs: dict[str, Any] = {
        "headers": headers,
        "timeout": timeout,
        "follow_redirects": False,
    }
    if json_body is not None:
        request_kwargs["json"] = json_body

    try:
        with client.stream(method, url, **request_kwargs) as response:
            if not (200 <= response.status_code < 300):
                raise_for_gmi_status(response, secrets=secrets)
            response.read()
            response_headers = httpx.Headers(response.headers)
            payload = decode_json_response(response, context=context, secrets=secrets)
            return payload, response_headers
    except GMICloudError:
        raise
    except HTTP_CLIENT_ERRORS as exc:
        raise map_httpx_exception(exc, secrets=secrets, is_stream=False) from None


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
        response = exc.response
        return _build_status_error(
            exc.status_code,
            response=response,
            headers=response.headers if response is not None else None,
            fallback_message=str(exc),
            secrets=secrets,
        )

    redacted_detail = redact_credentials(str(exc), secrets=secrets) or type(exc).__name__

    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError, *HTTP_CLIENT_ERRORS)):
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


def _iter_utf8_lines(chunks: Iterator[bytes]) -> Iterator[str]:
    """Incrementally decode UTF-8 byte chunks strictly and split on CRLF, LF, or CR."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = ""
    pending_cr = False
    seen_any = False

    def _drain(text: str, *, flush_trailing_cr: bool = False) -> Iterator[str]:
        nonlocal buffer, pending_cr, seen_any
        if not text:
            return
        if not seen_any:
            seen_any = True
            if text.startswith("\ufeff"):
                text = text[1:]
        if pending_cr:
            pending_cr = False
            if text.startswith("\n"):
                text = text[1:]
        if not text:
            return
        combined = buffer + text
        if not flush_trailing_cr and combined.endswith("\r"):
            pending_cr = True
            combined = combined[:-1]
            # The trailing CR already terminated the final segment in `combined`.
            yield from _SSE_LINE_SPLIT_RE.split(combined)
            buffer = ""
            return
        parts = _SSE_LINE_SPLIT_RE.split(combined)
        buffer = parts.pop()
        yield from parts

    for chunk in chunks:
        if not chunk:
            continue
        yield from _drain(decoder.decode(chunk, final=False))

    tail = decoder.decode(b"", final=True)
    if tail:
        yield from _drain(tail, flush_trailing_cr=True)
    if buffer:
        yield buffer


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


def iter_sse_events_from_bytes(chunks: Iterator[bytes]) -> Iterator[tuple[str | None, str]]:
    """Strictly decode UTF-8 byte chunks and parse WHATWG SSE events."""
    yield from iter_sse_events(_iter_utf8_lines(chunks))


class _StopSequenceFilter:
    """Incremental sliding-window stop-sequence filter for streaming text deltas."""

    def __init__(self, stop_sequences: Sequence[str] | None) -> None:
        self._stops: tuple[str, ...] = tuple(s for s in (stop_sequences or ()) if s)
        self._max_len: int = max((len(s) for s in self._stops), default=0)
        self._pending: str = ""
        self.stopped: bool = False

    @property
    def active(self) -> bool:
        return bool(self._stops)

    def feed(self, text: str) -> tuple[str, bool]:
        """Feed a new text chunk and return `(safe_text_to_emit, matched_stop)`."""
        if not self._stops:
            return text, False
        if self.stopped:
            return "", True

        self._pending += text
        earliest_idx = -1
        for stop_seq in self._stops:
            idx = self._pending.find(stop_seq)
            if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                earliest_idx = idx

        if earliest_idx != -1:
            prefix = self._pending[:earliest_idx]
            self._pending = ""
            self.stopped = True
            return prefix, True

        safe_len = len(self._pending) - (self._max_len - 1)
        if safe_len > 0:
            emit_text = self._pending[:safe_len]
            self._pending = self._pending[safe_len:]
            return emit_text, False
        return "", False

    def flush(self) -> str:
        """Return any buffered trailing text when the stream ends without hitting a stop."""
        if self.stopped or not self._pending:
            return ""
        remaining = self._pending
        self._pending = ""
        return remaining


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
                block_type = element.get("type")
                if block_type is None or block_type == "text":
                    text_val = element.get("text")
                    if isinstance(text_val, str):
                        parts.append(text_val)
                    else:
                        raise GMIConfigError(
                            "GMIRouterModel text content blocks must include a string 'text' field."
                        )
                else:
                    raise GMIConfigError(
                        "GMIRouterModel only supports text messages; "
                        f"content block type {block_type!r} is not supported by /autoroute."
                    )
            elif isinstance(element, str):
                parts.append(element)
            else:
                raise GMIConfigError(
                    "GMIRouterModel only supports text content blocks; "
                    f"got {type(element).__name__}."
                )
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
    "HTTP_CLIENT_ERRORS",
    "MAX_ERROR_BODY_BYTES",
    "OPENAI_TRANSPORT_ERRORS",
    "_StopSequenceFilter",
    "decode_json_response",
    "extract_error_message",
    "format_messages_for_autoroute",
    "iter_sse_events",
    "iter_sse_events_from_bytes",
    "map_httpx_exception",
    "map_openai_exception",
    "normalize_messages_for_smolagents",
    "raise_for_gmi_status",
    "read_capped_error_body",
    "redact_optional_header",
    "send_json_request",
    "strip_secret_kwargs",
    "validate_http_client",
]
