"""Exception hierarchy for smolagents-gmicloud."""

from __future__ import annotations


class GMICloudError(Exception):
    """Base exception for all errors raised by smolagents-gmicloud."""


class GMIConfigError(GMICloudError):
    """Raised when configuration, credentials, URLs, or arguments are invalid."""


class GMIAPIError(GMICloudError):
    """Raised when a GMI Cloud HTTP endpoint returns an error status code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        response_body: str | None = None,
        request_id: str | None = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.response_body = response_body
        self.request_id = request_id
        detail = f"GMI Cloud API error (HTTP {status_code}): {message}"
        if request_id:
            detail = f"{detail} [request_id={request_id}]"
        super().__init__(detail)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(status_code={self.status_code!r}, "
            f"message={self.message!r}, request_id={self.request_id!r})"
        )


class GMIAuthError(GMIAPIError):
    """Raised when GMI Cloud rejects authentication or authorization (HTTP 401/403)."""


class GMIRateLimitError(GMIAPIError):
    """Raised when GMI Cloud rejects a request due to rate limiting (HTTP 429)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 429,
        response_body: str | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        self.retry_after = retry_after
        super().__init__(
            message,
            status_code=status_code,
            response_body=response_body,
            request_id=request_id,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(status_code={self.status_code!r}, "
            f"message={self.message!r}, retry_after={self.retry_after!r}, "
            f"request_id={self.request_id!r})"
        )


class GMITransportError(GMICloudError):
    """Raised when a network, TLS, DNS, connection, or timeout error occurs."""


class GMIInvalidResponseError(GMICloudError):
    """Raised when GMI Cloud returns malformed JSON, unexpected redirects, or missing fields."""


class GMIStreamError(GMICloudError):
    """Raised when a streaming response fails, disconnects, or emits an error frame."""


__all__ = [
    "GMIAPIError",
    "GMIAuthError",
    "GMICloudError",
    "GMIConfigError",
    "GMIInvalidResponseError",
    "GMIRateLimitError",
    "GMIStreamError",
    "GMITransportError",
]
