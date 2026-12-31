"""Tests for the HTTP transport that retries rate limits and server errors."""

import httpx
import pytest

from src.utils.http_retry import RetryingTransport

SAMPLE_URL = "https://example.com/v1/items"
OK = 200
BAD_REQUEST = 400
RATE_LIMITED = 429
SERVER_ERROR = 503
MAX_RETRIES = 3
MAX_WAIT = 10.0


class FakeServer:
    """Answers with the given status codes in order and records each request."""

    def __init__(self, statuses: list[int], headers: dict[str, str] | None = None) -> None:
        self.pending = list(statuses)
        self.headers = headers or {}
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status = self.pending.pop(0) if len(self.pending) > 1 else self.pending[0]
        return httpx.Response(status, headers=self.headers if status != OK else {})


def _send(server: FakeServer, waits: list[float]) -> httpx.Response:
    transport = RetryingTransport(
        wrapped=httpx.MockTransport(server.handle),
        max_retries=MAX_RETRIES,
        max_wait=MAX_WAIT,
        sleep=waits.append,
    )
    with httpx.Client(transport=transport) as client:
        return client.post(SAMPLE_URL, json={"sample": "sample-text"})


@pytest.mark.parametrize("status", [RATE_LIMITED, SERVER_ERROR])
def test_retryable_status_is_retried_until_success(status: int) -> None:
    server = FakeServer([status, status, OK])

    response = _send(server, waits=[])

    assert response.status_code == OK
    assert len(server.requests) == 3


def test_retried_request_keeps_its_body() -> None:
    server = FakeServer([RATE_LIMITED, OK])

    _send(server, waits=[])

    assert server.requests[0].content == server.requests[1].content


def test_client_error_is_not_retried() -> None:
    server = FakeServer([BAD_REQUEST, OK])

    response = _send(server, waits=[])

    assert response.status_code == BAD_REQUEST
    assert len(server.requests) == 1


def test_gives_up_after_max_retries_and_returns_last_response() -> None:
    server = FakeServer([RATE_LIMITED])

    response = _send(server, waits=[])

    assert response.status_code == RATE_LIMITED
    assert len(server.requests) == MAX_RETRIES + 1


def test_waits_for_retry_after_seconds() -> None:
    server = FakeServer([RATE_LIMITED, OK], headers={"Retry-After": "2"})
    waits: list[float] = []

    _send(server, waits)

    assert waits == [2.0]


def test_retry_after_is_capped_at_max_wait() -> None:
    server = FakeServer([RATE_LIMITED, OK], headers={"Retry-After": "120"})
    waits: list[float] = []

    _send(server, waits)

    assert waits == [MAX_WAIT]


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "not-a-number"}])
def test_without_usable_retry_after_waits_back_off_exponentially(headers: dict[str, str]) -> None:
    server = FakeServer([RATE_LIMITED], headers=headers)
    waits: list[float] = []

    _send(server, waits)

    assert waits == [1.0, 2.0, 4.0]
