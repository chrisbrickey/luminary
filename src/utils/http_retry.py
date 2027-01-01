"""HTTP transport that retries rate limits and server errors."""

import time
from collections.abc import Callable

import httpx

RATE_LIMITED = 429
DEFAULT_MAX_RETRIES = 5
DEFAULT_MAX_WAIT_SECONDS = 30.0


def _is_retryable(status_code: int) -> bool:
    return status_code == RATE_LIMITED or status_code >= 500


class RetryingTransport(httpx.BaseTransport):
    """Retry 429 and 5xx responses with bounded waits; other responses pass through."""

    def __init__(
        self,
        wrapped: httpx.BaseTransport | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_wait: float = DEFAULT_MAX_WAIT_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._wrapped = wrapped or httpx.HTTPTransport()
        self._max_retries = max_retries
        self._max_wait = max_wait
        self._sleep = sleep

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        for attempt in range(self._max_retries):
            response = self._wrapped.handle_request(request)
            if not _is_retryable(response.status_code):
                return response
            wait = self._wait_seconds(response, attempt)
            response.close()
            self._sleep(wait)
        return self._wrapped.handle_request(request)

    def close(self) -> None:
        self._wrapped.close()

    def _wait_seconds(self, response: httpx.Response, attempt: int) -> float:
        # Honor a numeric Retry-After; otherwise back off 1s, 2s, 4s, ...
        try:
            wait = float(response.headers["Retry-After"])
        except (KeyError, ValueError):
            wait = float(2**attempt)
        return min(max(wait, 0.0), self._max_wait)
