"""Tests for opencode_profiles.discovery.

All HTTP is mocked with ``httpx.MockTransport``; an autouse fixture makes any
real network request fail. No test touches the network or the real config.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from types import SimpleNamespace

import httpx
import pytest

from opencode_profiles import discovery
from opencode_profiles.discovery import (
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    PROTOCOL_CHAT_COMPLETIONS,
    PROTOCOL_RESPONSES,
    STATUS_401_UNAUTHORIZED_CLIENT,
    STATUS_402_PAYMENT_REQUIRED,
    STATUS_503_NO_CHANNEL,
    STATUS_EMPTY_STREAM,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_TIMEOUT,
    DiscoveryError,
    InvalidBaseURLError,
    ModelDiscoveryError,
    build_headers,
    candidate_model_urls,
    discover_models,
    mask_secret,
    normalize_base_url,
    probe_chat_completions,
    probe_model,
    probe_profile,
    probe_responses,
    redact_text,
    run_opencode_reload,
)
from opencode_profiles.models import ModelConfig, Profile, ProviderConfig

SECRET = "sk-test-placeholder-1234"
MASKED = "sk-t...1234"
BASE = "https://api.river.ai/v1"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch):
    def forbidden(self, request):
        raise AssertionError(f"real network access attempted: {request.method} {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ChunkStream(httpx.SyncByteStream):
    """Scripted response body. Chunks are bytes, or (delay, bytes) with a clock."""

    def __init__(self, chunks, *, clock=None, error=None, error_after=None):
        self.chunks = list(chunks)
        self.clock = clock
        self.error = error
        self.error_after = error_after
        self.yielded = 0

    def __iter__(self):
        for item in self.chunks:
            if self.clock is not None:
                delay, data = item
                self.clock.advance(delay)
            else:
                data = item
            self.yielded += 1
            yield data
            if self.error is not None and self.error_after is not None and self.yielded >= self.error_after:
                raise self.error
        if self.error is not None and self.error_after is None:
            raise self.error


def sse(*events, done: bool = False) -> bytes:
    parts = []
    for event in events:
        if isinstance(event, bytes):
            data = event
        elif isinstance(event, str):
            data = event.encode()
        else:
            data = json.dumps(event).encode()
        parts.append(b"data: " + data + b"\n\n")
    if done:
        parts.append(b"data: [DONE]\n\n")
    return b"".join(parts)


def sse_response(*events, done: bool = False) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=ChunkStream([sse(*events, done=done)]),
    )


def stream_response(chunks, **kwargs) -> httpx.Response:
    headers = kwargs.pop("headers", {"content-type": "text/event-stream"})
    return httpx.Response(200, headers=headers, stream=ChunkStream(chunks, **kwargs))


def make_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def recording_handler(responder):
    requests: list[httpx.Request] = []
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        with lock:
            requests.append(request)
        return responder(request)

    return handler, requests


def chat_role() -> dict:
    return {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}}]}


def chat_content(text: str = "OK") -> dict:
    return {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": text}}]}


def responses_created() -> dict:
    return {"type": "response.created", "response": {"id": "r1", "status": "in_progress", "output": []}}


def responses_delta(text: str = "OK") -> dict:
    return {"type": "response.output_text.delta", "delta": text}


def responses_completed(text: str | None = None) -> dict:
    output = []
    if text:
        output = [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
    return {"type": "response.completed", "response": {"id": "r1", "status": "completed", "output": output}}


def make_provider(provider_id: str = "acme", *, api_key: str = SECRET, headers=None, models=("m1",)):
    return ProviderConfig(
        name="Acme AI",
        package=PACKAGE_OPENAI_COMPATIBLE,
        base_url=BASE,
        api_key=api_key,
        headers={"X-Title": provider_id} if headers is None else headers,
        models={mid: ModelConfig(name=mid) for mid in models},
    )


# ---------------------------------------------------------------------------
# URL normalization and candidates
# ---------------------------------------------------------------------------


class TestBaseUrls:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("https://api.river.ai", "https://api.river.ai"),
            ("https://api.river.ai/", "https://api.river.ai"),
            ("  https://api.river.ai/v1///  ", "https://api.river.ai/v1"),
            ("HTTPS://api.river.ai/v1", "https://api.river.ai/v1"),
            ("http://localhost:11434/api/v1/", "http://localhost:11434/api/v1"),
        ],
    )
    def test_normalize_base_url(self, raw, expected):
        assert normalize_base_url(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "api.river.ai",
            "ftp://api.river.ai",
            "https://",
            "https://api.river.ai/v1?key=1",
            "https://api.river.ai/v1#frag",
            "https://api.river.ai/v 1",
        ],
    )
    def test_normalize_base_url_rejects_bad_input(self, raw):
        with pytest.raises(InvalidBaseURLError):
            normalize_base_url(raw)

    def test_invalid_base_url_is_a_value_error_and_discovery_error(self):
        with pytest.raises(ValueError):
            normalize_base_url("nope")
        with pytest.raises(DiscoveryError):
            normalize_base_url("nope")
        with pytest.raises(InvalidBaseURLError):
            normalize_base_url(123)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (
                "https://api.river.ai",
                [
                    "https://api.river.ai/models",
                    "https://api.river.ai/v1/models",
                    "https://api.river.ai/api/v1/models",
                ],
            ),
            ("https://api.river.ai/", ["https://api.river.ai/models", "https://api.river.ai/v1/models", "https://api.river.ai/api/v1/models"]),
            ("https://api.river.ai/v1", ["https://api.river.ai/v1/models"]),
            ("https://api.river.ai/v1/", ["https://api.river.ai/v1/models"]),
            ("https://top-tools-ai.com/api/v1", ["https://top-tools-ai.com/api/v1/models"]),
            ("https://top-tools-ai.com/api/v1/", ["https://top-tools-ai.com/api/v1/models"]),
            ("https://top-tools-ai.com/api", ["https://top-tools-ai.com/api/models", "https://top-tools-ai.com/api/v1/models"]),
            (
                "https://gateway.test/openai",
                [
                    "https://gateway.test/openai/models",
                    "https://gateway.test/openai/v1/models",
                    "https://gateway.test/openai/api/v1/models",
                ],
            ),
        ],
    )
    def test_candidate_model_urls_never_duplicate_v1(self, raw, expected):
        assert candidate_model_urls(raw) == expected


# ---------------------------------------------------------------------------
# Secret masking and headers
# ---------------------------------------------------------------------------


class TestSecretsAndHeaders:
    @pytest.mark.parametrize(
        ("secret", "expected"),
        [
            (SECRET, MASKED),
            ("abcdefghijkl", "abcd...ijkl"),  # exactly 12 chars
            ("abcdefghijk", "***"),  # 11 chars: too short to reveal ends
            ("short", "***"),
            ("", "***"),
            (None, "***"),
        ],
    )
    def test_mask_secret(self, secret, expected):
        assert mask_secret(secret) == expected

    def test_redact_text(self):
        assert redact_text(f"failed with {SECRET}", SECRET) == f"failed with {MASKED}"
        assert redact_text("nothing secret here", SECRET) == "nothing secret here"
        assert redact_text(f"key {SECRET}", "") == f"key {SECRET}"

    def test_build_headers_defaults(self):
        headers = build_headers(SECRET)
        assert headers == {"Accept": "application/json", "Authorization": f"Bearer {SECRET}"}

    def test_build_headers_custom_and_override(self):
        headers = build_headers(
            SECRET,
            {"User-Agent": "opencode-profiles", "authorization": "Token abc"},
            accept="text/event-stream",
        )
        assert headers["Accept"] == "text/event-stream"
        assert headers["User-Agent"] == "opencode-profiles"
        assert [k for k in headers if k.lower() == "authorization"] == ["authorization"]
        assert headers["authorization"] == "Token abc"

    def test_build_headers_without_api_key(self):
        assert build_headers("") == {"Accept": "application/json"}
        assert build_headers(None) == {"Accept": "application/json"}


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------


OPENAI_LIST = {"object": "list", "data": [{"id": "zeta"}, {"id": "alpha"}, {"id": "zeta"}]}


class TestDiscoverModels:
    def test_falls_through_404_to_v1_and_resolves_base_url(self):
        def responder(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json=OPENAI_LIST)
            return httpx.Response(404, text="not found")

        handler, requests = recording_handler(responder)
        with make_client(handler) as client:
            result = discover_models(
                "https://api.river.ai",
                SECRET,
                headers={"User-Agent": "opencode/2.5.1"},
                timeout=7.5,
                client=client,
            )

        assert result.base_url == "https://api.river.ai/v1"
        assert result.models_url == "https://api.river.ai/v1/models"
        assert result.models == ["alpha", "zeta"]
        assert result.status_code == 200
        assert [a.outcome for a in result.attempts] == ["not_found", "ok"]
        assert [str(r.url) for r in requests] == [
            "https://api.river.ai/models",
            "https://api.river.ai/v1/models",
        ]
        first = requests[0]
        assert first.method == "GET"
        assert first.headers["authorization"] == f"Bearer {SECRET}"
        assert first.headers["accept"] == "application/json"
        assert first.headers["user-agent"] == "opencode/2.5.1"
        assert first.headers.get_list("authorization") == [f"Bearer {SECRET}"]

    def test_plain_list_on_api_v1_route_tried_first(self):
        def responder(request):
            assert str(request.url) == "https://top-tools-ai.com/api/v1/models"
            return httpx.Response(200, json=["z-model", "a-model", "z-model", {"id": "m3"}])

        handler, requests = recording_handler(responder)
        with make_client(handler) as client:
            result = discover_models("https://top-tools-ai.com/api/v1/", SECRET, client=client)

        assert result.base_url == "https://top-tools-ai.com/api/v1"
        assert result.models == ["a-model", "m3", "z-model"]
        assert len(requests) == 1
        assert [a.outcome for a in result.attempts] == ["ok"]

    def test_base_with_v1_does_not_duplicate_v1(self):
        def responder(request):
            assert str(request.url) == "https://api.river.ai/v1/models"
            return httpx.Response(200, json={"data": [{"id": "m1"}]})

        handler, requests = recording_handler(responder)
        with make_client(handler) as client:
            result = discover_models("https://api.river.ai/v1", SECRET, client=client)

        assert result.base_url == "https://api.river.ai/v1"
        assert result.models == ["m1"]
        assert len(requests) == 1

    def test_models_key_fallback_and_empty_list(self):
        with make_client(lambda request: httpx.Response(200, json={"models": [{"id": "x"}, "y"]})) as client:
            result = discover_models(BASE, SECRET, client=client)
        assert result.models == ["x", "y"]

        with make_client(lambda request: httpx.Response(200, json={"data": []})) as client:
            empty = discover_models(BASE, SECRET, client=client)
        assert empty.models == []
        assert empty.attempts[-1].outcome == "ok"

    def test_skips_invalid_json_and_unexpected_shape(self):
        def responder(request):
            if request.url.path == "/models":
                return httpx.Response(200, text="<html>not an API</html>")
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"unexpected": True})
            return httpx.Response(200, json={"data": [{"id": "m1"}]})

        handler, requests = recording_handler(responder)
        with make_client(handler) as client:
            result = discover_models("https://top-tools-ai.com", SECRET, client=client)

        assert [a.outcome for a in result.attempts] == ["invalid_json", "invalid_shape", "ok"]
        assert result.models_url == "https://top-tools-ai.com/api/v1/models"
        assert result.base_url == "https://top-tools-ai.com/api/v1"
        assert len(requests) == 3

    def test_all_404_reports_every_candidate(self):
        with make_client(lambda request: httpx.Response(404, text="no route")) as client:
            with pytest.raises(ModelDiscoveryError) as excinfo:
                discover_models("https://api.river.ai", SECRET, client=client)

        err = excinfo.value
        message = str(err)
        assert "HTTP 404" in message
        assert "https://api.river.ai/models" in message
        assert "https://api.river.ai/v1/models" in message
        assert "https://api.river.ai/api/v1/models" in message
        assert err.status_code == 404
        assert [a.outcome for a in err.attempts] == ["not_found", "not_found", "not_found"]
        assert SECRET not in message

    @pytest.mark.parametrize(
        ("status", "fragment"),
        [(401, "authentication failed"), (402, "payment required"), (403, "access forbidden")],
    )
    def test_auth_and_payment_errors_stop_immediately_with_masked_key(self, status, fragment):
        def responder(request):
            return httpx.Response(status, text=f"Rejected API key {SECRET} for this endpoint")

        handler, requests = recording_handler(responder)
        with make_client(handler) as client:
            with pytest.raises(ModelDiscoveryError) as excinfo:
                discover_models("https://api.river.ai", SECRET, client=client)

        err = excinfo.value
        message = str(err)
        assert fragment in message
        assert f"HTTP {status}" in message
        assert MASKED in message
        assert SECRET not in message
        assert err.status_code == status
        assert len(err.attempts) == 1
        assert len(requests) == 1  # did not try further candidates

    def test_timeout_reports_clear_error(self):
        def responder(request):
            raise httpx.ReadTimeout("timed out", request=request)

        handler, requests = recording_handler(responder)
        with make_client(handler) as client:
            with pytest.raises(ModelDiscoveryError) as excinfo:
                discover_models("https://api.river.ai", SECRET, timeout=4.5, client=client)

        message = str(excinfo.value)
        assert "timed out after 4.5s" in message
        assert "https://api.river.ai/models" in message
        assert excinfo.value.status_code is None
        assert [a.outcome for a in excinfo.value.attempts] == ["timeout"]
        assert len(requests) == 1

    def test_invalid_json_everywhere_reports_clear_error(self):
        with make_client(lambda request: httpx.Response(200, text="<html>nope</html>")) as client:
            with pytest.raises(ModelDiscoveryError) as excinfo:
                discover_models("https://top-tools-ai.com", SECRET, client=client)

        message = str(excinfo.value)
        assert "invalid JSON" in message
        assert "https://top-tools-ai.com/models" in message
        assert "https://top-tools-ai.com/v1/models" in message
        assert "https://top-tools-ai.com/api/v1/models" in message
        assert [a.outcome for a in excinfo.value.attempts] == ["invalid_json"] * 3
        assert excinfo.value.status_code == 200

    def test_unexpected_shape_everywhere_reports_clear_error(self):
        with make_client(lambda request: httpx.Response(200, json=[1, 2, 3])) as client:
            with pytest.raises(ModelDiscoveryError, match="unexpected JSON shape") as excinfo:
                discover_models(BASE, SECRET, client=client)
        assert [a.outcome for a in excinfo.value.attempts] == ["invalid_shape"]

    def test_other_http_failure_falls_through_to_next_candidate(self):
        def responder(request):
            if request.url.path == "/models":
                return httpx.Response(500, text="upstream boom")
            return httpx.Response(200, json={"data": [{"id": "m1"}]})

        handler, requests = recording_handler(responder)
        with make_client(handler) as client:
            result = discover_models("https://api.river.ai", SECRET, client=client)
        assert [a.outcome for a in result.attempts] == ["http_error", "ok"]
        assert result.models_url == "https://api.river.ai/v1/models"
        assert len(requests) == 2

    def test_connection_error_reports_clear_error(self):
        def responder(request):
            raise httpx.ConnectError(f"connection refused for {SECRET}", request=request)

        with make_client(responder) as client:
            with pytest.raises(ModelDiscoveryError) as excinfo:
                discover_models(BASE, SECRET, client=client)
        message = str(excinfo.value)
        assert "could not reach" in message
        assert "ConnectError" in message
        assert MASKED in message
        assert SECRET not in message
        assert [a.outcome for a in excinfo.value.attempts] == ["request_error"]

    def test_custom_headers_override_authorization_without_duplicates(self):
        handler, requests = recording_handler(
            lambda request: httpx.Response(200, json={"data": [{"id": "m1"}]})
        )
        with make_client(handler) as client:
            discover_models(
                BASE, SECRET, headers={"authorization": "Token custom", "X-Title": "demo"}, client=client
            )
        headers = requests[0].headers
        assert headers.get_list("authorization") == ["Token custom"]
        assert headers["x-title"] == "demo"

    def test_empty_api_key_sends_no_authorization_header(self):
        handler, requests = recording_handler(
            lambda request: httpx.Response(200, json={"data": [{"id": "m1"}]})
        )
        with make_client(handler) as client:
            discover_models(BASE, "", client=client)
        assert "authorization" not in requests[0].headers

    def test_invalid_arguments(self):
        with pytest.raises(InvalidBaseURLError):
            discover_models("not-a-url", SECRET)
        with pytest.raises(ValueError):
            discover_models(BASE, SECRET, timeout=0)
        with pytest.raises(TypeError):
            discover_models(BASE, None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Chat completions probe
# ---------------------------------------------------------------------------


class TestProbeChatCompletions:
    def test_ok_measures_ttft_at_first_content_delta_and_stops_reading(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(discovery, "_now", clock)
        chunks = [
            (0.05, sse(chat_role())),
            (0.07, sse(chat_content("OK"))),
            (0.50, sse(chat_content(" more"))),
            (0.50, sse(done=True)),
        ]
        streams = []

        def responder(request):
            stream = ChunkStream(chunks, clock=clock)
            streams.append(stream)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        with make_client(responder) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client, provider_id="river")

        assert result.status == STATUS_OK
        assert result.ok is True
        assert result.status_code == 200
        assert result.ttft_ms == 120.0
        assert result.latency_ms == 120.0
        assert result.error is None
        assert result.package == PACKAGE_OPENAI_COMPATIBLE
        assert result.protocol == PROTOCOL_CHAT_COMPLETIONS
        assert result.endpoint == f"{BASE}/chat/completions"
        assert result.provider_id == "river"
        assert result.model_id == MODEL
        assert result.model_ref == f"river/{MODEL}"
        # role chunk + first content delta only; the rest of the stream is never read
        assert streams[0].yielded == 2

    def test_request_shape(self):
        handler, requests = recording_handler(
            lambda request: sse_response(chat_content("OK"), done=True)
        )
        with make_client(handler) as client:
            probe_chat_completions(
                BASE,
                SECRET,
                MODEL,
                headers={"User-Agent": "opencode/2.5.1", "X-Title": "demo"},
                client=client,
            )

        request = requests[0]
        assert request.method == "POST"
        assert str(request.url) == f"{BASE}/chat/completions"
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        assert request.headers["accept"] == "text/event-stream"
        assert request.headers["user-agent"] == "opencode/2.5.1"
        assert request.headers["x-title"] == "demo"
        assert request.headers["content-type"] == "application/json"
        assert json.loads(request.content) == {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Reply OK"}],
            "stream": True,
        }

    def test_reasoning_delta_counts_as_token(self):
        response = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=ChunkStream([sse({"choices": [{"delta": {"reasoning_content": "thinking"}}]})]),
        )
        with make_client(lambda request: response) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_OK
        assert result.ttft_ms is not None

    def test_role_only_then_done_is_empty_stream(self):
        with make_client(lambda request: sse_response(chat_role(), done=True)) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)

        assert result.status == STATUS_EMPTY_STREAM
        assert result.ok is False
        assert result.status_code == 200
        assert result.ttft_ms is None
        assert "without any content" in result.error
        assert result.latency_ms is not None and result.latency_ms >= 0

    def test_empty_200_body_is_empty_stream(self):
        with make_client(lambda request: httpx.Response(200, content=b"")) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_EMPTY_STREAM
        assert result.ok is False
        assert result.ttft_ms is None

    def test_non_streaming_json_body_fallback(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(discovery, "_now", clock)
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "OK"}}]}).encode()
        chunks = [(0.30, body)]
        response = httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=ChunkStream(chunks, clock=clock),
        )
        with make_client(lambda request: response) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_OK
        assert result.ttft_ms == 300.0
        assert result.latency_ms == 300.0

    def test_non_streaming_json_without_content_is_empty_stream(self):
        with make_client(lambda request: httpx.Response(200, json={"choices": []})) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_EMPTY_STREAM
        assert result.error == "response contained no content"

    def test_invalid_json_body_is_error(self):
        with make_client(lambda request: httpx.Response(200, text="<html>oops</html>")) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_ERROR
        assert result.ok is False
        assert result.status_code == 200
        assert "invalid JSON in response body" in result.error
        assert "<html>oops</html>" in result.error

    def test_invalid_json_in_event_stream_is_error(self):
        response = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=ChunkStream([b"data: {broken\n\n", sse(done=True)]),
        )
        with make_client(lambda request: response) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_ERROR
        assert result.status_code == 200
        assert "invalid JSON in event stream" in result.error
        assert result.ttft_ms is None

    @pytest.mark.parametrize(
        ("status", "expected", "fragment"),
        [
            (401, STATUS_401_UNAUTHORIZED_CLIENT, "authentication failed"),
            (402, STATUS_402_PAYMENT_REQUIRED, "payment required"),
            (503, STATUS_503_NO_CHANNEL, "no channel"),
            (403, STATUS_ERROR, "access forbidden"),
            (404, STATUS_ERROR, "request failed"),
            (429, STATUS_ERROR, "request failed"),
            (500, STATUS_ERROR, "request failed"),
        ],
    )
    def test_http_failures_are_classified_and_redacted(self, status, expected, fragment):
        def responder(request):
            return httpx.Response(status, text=f"upstream says no for key {SECRET}")

        for probe in (probe_chat_completions, probe_responses):
            with make_client(responder) as client:
                result = probe(BASE, SECRET, MODEL, client=client, provider_id="p")
            assert result.status == expected
            assert result.ok is False
            assert result.status_code == status
            assert result.ttft_ms is None
            assert fragment in result.error
            assert f"HTTP {status}" in result.error
            assert MASKED in result.error
            assert SECRET not in result.error
            assert result.latency_ms is not None and result.latency_ms >= 0

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ({"error": {"message": "Unauthorized client", "code": 401}}, STATUS_401_UNAUTHORIZED_CLIENT),
            ({"error": {"message": "Payment required", "code": "402"}}, STATUS_402_PAYMENT_REQUIRED),
            ({"error": {"message": "no channel available"}}, STATUS_503_NO_CHANNEL),
            ({"error": {"message": "No channel available for this model", "code": 503}}, STATUS_503_NO_CHANNEL),
            ({"error": {"message": "Insufficient balance", "code": "insufficient_balance"}}, STATUS_402_PAYMENT_REQUIRED),
            ({"error": {"message": "something broke"}}, STATUS_ERROR),
        ],
    )
    def test_sse_error_events_are_classified(self, payload, expected):
        for probe in (probe_chat_completions, probe_responses):
            with make_client(lambda request: sse_response(payload, done=True)) as client:
                result = probe(BASE, SECRET, MODEL, client=client)
            assert result.status == expected
            assert result.ok is False
            assert result.status_code == 200
            assert result.ttft_ms is None
            assert result.error.startswith("stream error:")

    def test_stream_error_redacts_api_key(self):
        payload = {"error": {"message": f"Invalid API key {SECRET}", "code": 401}}
        with make_client(lambda request: sse_response(payload, done=True)) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_401_UNAUTHORIZED_CLIENT
        assert MASKED in result.error
        assert SECRET not in result.error

    def test_transport_timeout(self):
        def responder(request):
            raise httpx.ReadTimeout("timed out", request=request)

        with make_client(responder) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, timeout=5, client=client)

        assert result.status == STATUS_TIMEOUT
        assert result.ok is False
        assert result.status_code is None
        assert result.ttft_ms is None
        assert "timed out after 5s" in result.error
        assert result.latency_ms is not None

    def test_mid_stream_timeout(self):
        error = httpx.ReadTimeout("read timed out", request=httpx.Request("POST", BASE))
        response = stream_response([sse(chat_role())], error=error, error_after=1)
        with make_client(lambda request: response) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, timeout=5, client=client)
        assert result.status == STATUS_TIMEOUT
        assert result.status_code is None
        assert "timed out after 5s" in result.error

    def test_wall_clock_deadline_when_server_keeps_sending_non_tokens(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(discovery, "_now", clock)
        chunks = [(1.0, sse(chat_role())), (6.0, b": keep-alive\n\n")]
        response = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=ChunkStream(chunks, clock=clock),
        )
        with make_client(lambda request: response) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, timeout=5, client=client)
        assert result.status == STATUS_TIMEOUT
        assert result.ok is False
        assert result.status_code == 200
        assert result.ttft_ms is None
        assert "waiting for the first token" in result.error
        assert result.latency_ms == 7000.0

    def test_transport_error_is_error_and_redacted(self):
        def responder(request):
            raise httpx.ConnectError(f"refused for {SECRET}", request=request)

        with make_client(responder) as client:
            result = probe_chat_completions(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_ERROR
        assert result.status_code is None
        assert "request failed" in result.error
        assert "ConnectError" in result.error
        assert MASKED in result.error
        assert SECRET not in result.error

    def test_invalid_arguments(self):
        with make_client(lambda request: httpx.Response(500)) as client:
            with pytest.raises(ValueError):
                probe_chat_completions(BASE, SECRET, "  ", client=client)
            with pytest.raises(ValueError):
                probe_chat_completions(BASE, SECRET, MODEL, timeout=0, client=client)
            with pytest.raises(InvalidBaseURLError):
                probe_chat_completions("ftp://x", SECRET, MODEL, client=client)
            with pytest.raises(TypeError):
                probe_chat_completions(BASE, None, MODEL, client=client)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Responses probe
# ---------------------------------------------------------------------------


class TestProbeResponses:
    def test_ok_measures_ttft_at_output_text_delta_and_stops_reading(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(discovery, "_now", clock)
        chunks = [
            (0.04, sse(responses_created())),
            (0.08, sse(responses_delta("OK"))),
            (0.50, sse(responses_delta("!"))),
            (0.50, sse(responses_completed())),
        ]
        streams = []

        def responder(request):
            stream = ChunkStream(chunks, clock=clock)
            streams.append(stream)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        with make_client(responder) as client:
            result = probe_responses(BASE, SECRET, MODEL, client=client, provider_id="river")

        assert result.status == STATUS_OK
        assert result.ok is True
        assert result.status_code == 200
        assert result.ttft_ms == 120.0
        assert result.latency_ms == 120.0
        assert result.error is None
        assert result.package == PACKAGE_OPENAI_RESPONSES
        assert result.protocol == PROTOCOL_RESPONSES
        assert result.endpoint == f"{BASE}/responses"
        assert result.provider_id == "river"
        assert result.model_id == MODEL
        assert streams[0].yielded == 2

    def test_request_shape(self):
        handler, requests = recording_handler(
            lambda request: sse_response(
                responses_created(), responses_delta("OK"), responses_completed("OK")
            )
        )
        with make_client(handler) as client:
            result = probe_responses(
                BASE, SECRET, MODEL, headers={"User-Agent": "opencode/2.5.1"}, client=client
            )

        request = requests[0]
        assert request.method == "POST"
        assert str(request.url) == f"{BASE}/responses"
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        assert request.headers["accept"] == "text/event-stream"
        assert request.headers["user-agent"] == "opencode/2.5.1"
        assert json.loads(request.content) == {"model": MODEL, "input": "Reply OK", "stream": True}
        assert result.status == STATUS_OK

    def test_lifecycle_events_without_text_are_empty_stream(self):
        response = sse_response(
            responses_created(),
            {"type": "response.in_progress", "response": {"id": "r1"}},
            {"type": "response.output_item.added", "item": {"type": "message"}},
            {"type": "response.content_part.added", "part": {"type": "output_text", "text": ""}},
            {"type": "response.output_text.delta", "delta": ""},
            responses_completed(),
            done=True,
        )
        with make_client(lambda request: response) as client:
            result = probe_responses(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_EMPTY_STREAM
        assert result.ok is False
        assert result.status_code == 200
        assert result.ttft_ms is None
        assert "without any content tokens" in result.error

    def test_completed_event_with_text_but_no_deltas_counts_as_ok(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(discovery, "_now", clock)
        chunks = [
            (0.05, sse(responses_created())),
            (0.20, sse(responses_completed("OK"))),
            (0.50, sse(responses_delta("late"))),
        ]
        streams = []

        def responder(request):
            stream = ChunkStream(chunks, clock=clock)
            streams.append(stream)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        with make_client(responder) as client:
            result = probe_responses(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_OK
        assert result.ttft_ms == 250.0
        assert streams[0].yielded == 2

    def test_non_streaming_json_body_fallback(self):
        payload = {
            "id": "resp_1",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}],
        }
        with make_client(lambda request: httpx.Response(200, json=payload)) as client:
            result = probe_responses(BASE, SECRET, MODEL, client=client)
        assert result.status == STATUS_OK
        assert result.status_code == 200
        assert result.ttft_ms is not None and result.ttft_ms >= 0

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            (
                {"type": "response.failed", "response": {"error": {"code": 503, "message": "No channel"}}},
                STATUS_503_NO_CHANNEL,
            ),
            (
                {"type": "response.failed", "response": {"error": {"code": "402", "message": "Payment required"}}},
                STATUS_402_PAYMENT_REQUIRED,
            ),
            (
                {"type": "response.failed", "response": {"error": {"message": "Unauthorized client"}}},
                STATUS_401_UNAUTHORIZED_CLIENT,
            ),
            (
                {"type": "response.failed", "response": {"error": {"message": "model exploded"}}},
                STATUS_ERROR,
            ),
        ],
    )
    def test_failed_response_events_are_classified(self, payload, expected):
        with make_client(lambda request: sse_response(responses_created(), payload, done=True)) as client:
            result = probe_responses(BASE, SECRET, MODEL, client=client)
        assert result.status == expected
        assert result.ok is False
        assert result.status_code == 200
        assert result.error.startswith("stream error:")


# ---------------------------------------------------------------------------
# probe_model: compare protocols and recommend a package
# ---------------------------------------------------------------------------


def _two_protocol_responder(clock: FakeClock, *, chat_steps, responses_steps):
    def responder(request):
        if request.url.path.endswith("/chat/completions"):
            stream = ChunkStream([(t, sse(ev)) for t, ev in chat_steps], clock=clock)
        else:
            stream = ChunkStream([(t, sse(ev)) for t, ev in responses_steps], clock=clock)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    return responder


class TestProbeModel:
    def test_recommends_faster_protocol_when_both_work(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(discovery, "_now", clock)
        responder = _two_protocol_responder(
            clock,
            chat_steps=[(0.05, chat_role()), (0.20, chat_content("OK"))],
            responses_steps=[(0.02, responses_created()), (0.06, responses_delta("OK"))],
        )
        with make_client(responder) as client:
            report = probe_model(BASE, SECRET, MODEL, client=client, provider_id="river", parallel=False)

        assert list(report.results) == [PROTOCOL_CHAT_COMPLETIONS, PROTOCOL_RESPONSES]
        assert report.chat_completions.status == STATUS_OK
        assert report.responses.status == STATUS_OK
        assert report.chat_completions.ttft_ms == 250.0
        assert report.responses.ttft_ms == 80.0
        assert report.ok is True
        assert report.recommended is report.responses
        assert report.recommended_package == PACKAGE_OPENAI_RESPONSES
        assert report.provider_id == "river"
        assert report.model_id == MODEL

    def test_tie_prefers_chat_completions(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(discovery, "_now", clock)
        responder = _two_protocol_responder(
            clock,
            chat_steps=[(0.25, chat_content("OK"))],
            responses_steps=[(0.25, responses_delta("OK"))],
        )
        with make_client(responder) as client:
            report = probe_model(BASE, SECRET, MODEL, client=client, parallel=False)
        assert report.chat_completions.ttft_ms == report.responses.ttft_ms == 250.0
        assert report.recommended_package == PACKAGE_OPENAI_COMPATIBLE

    def test_recommends_only_working_protocol(self):
        def responder(request):
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(503, text="no channel available")
            return sse_response(responses_created(), responses_delta("OK"), done=True)

        with make_client(responder) as client:
            report = probe_model(BASE, SECRET, MODEL, client=client, parallel=False)
        assert report.chat_completions.status == STATUS_503_NO_CHANNEL
        assert report.responses.status == STATUS_OK
        assert report.ok is True
        assert report.recommended is report.responses
        assert report.recommended_package == PACKAGE_OPENAI_RESPONSES

    def test_no_recommendation_when_nothing_works(self):
        def responder(request):
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(401, text="unauthorized")
            return sse_response(chat_role(), done=True)  # responses stream with no text

        with make_client(responder) as client:
            report = probe_model(BASE, SECRET, MODEL, client=client, parallel=False)
        assert report.chat_completions.status == STATUS_401_UNAUTHORIZED_CLIENT
        assert report.responses.status == STATUS_EMPTY_STREAM
        assert report.ok is False
        assert report.recommended is None
        assert report.recommended_package is None

    def test_parallel_by_default_probes_both_protocols(self):
        handler, requests = recording_handler(
            lambda request: sse_response(chat_content("OK"), responses_delta("OK"), done=True)
        )
        with make_client(handler) as client:
            report = probe_model(BASE, SECRET, MODEL, client=client)
        assert len(requests) == 2
        assert {r.url.path for r in requests} == {"/v1/chat/completions", "/v1/responses"}
        assert set(report.results) == {PROTOCOL_CHAT_COMPLETIONS, PROTOCOL_RESPONSES}
        assert report.chat_completions.status == STATUS_OK
        assert report.responses.status == STATUS_OK
        # Real timings decide between two working protocols; either is valid.
        assert report.recommended_package in (PACKAGE_OPENAI_COMPATIBLE, PACKAGE_OPENAI_RESPONSES)

    def test_discover_then_probe_end_to_end(self):
        def responder(request):
            if request.method == "GET":
                if request.url.path == "/v1/models":
                    return httpx.Response(200, json={"data": [{"id": MODEL}]})
                return httpx.Response(404, text="not found")
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(503, text="no channel available")
            return sse_response(responses_created(), responses_delta("OK"), done=True)

        handler, requests = recording_handler(responder)
        with make_client(handler) as client:
            discovered = discover_models("https://api.river.ai", SECRET, client=client)
            assert discovered.base_url == "https://api.river.ai/v1"
            assert discovered.models == [MODEL]

            report = probe_model(
                discovered.base_url, SECRET, discovered.models[0], client=client, provider_id="river", parallel=False
            )

        assert report.ok is True
        assert report.recommended_package == PACKAGE_OPENAI_RESPONSES
        assert report.chat_completions.endpoint == "https://api.river.ai/v1/chat/completions"
        assert report.responses.endpoint == "https://api.river.ai/v1/responses"
        assert [str(r.url) for r in requests] == [
            "https://api.river.ai/models",
            "https://api.river.ai/v1/models",
            "https://api.river.ai/v1/chat/completions",
            "https://api.river.ai/v1/responses",
        ]

    def test_invalid_arguments(self):
        with make_client(lambda request: httpx.Response(500)) as client:
            with pytest.raises(ValueError):
                probe_model(BASE, SECRET, "", client=client)
            with pytest.raises(ValueError):
                probe_model(BASE, SECRET, MODEL, timeout=-1, client=client)
            with pytest.raises(InvalidBaseURLError):
                probe_model("not-a-url", SECRET, MODEL, client=client)


# ---------------------------------------------------------------------------
# probe_profile
# ---------------------------------------------------------------------------


def _profile_provider_responder(request):
    if request.url.path.endswith("/chat/completions"):
        return sse_response(chat_content("OK"), done=True)
    body = json.loads(request.content)
    return httpx.Response(503, text=f"no channel for {body['model']}")


class TestProbeProfile:
    def test_probes_every_model_in_profile_order(self):
        acme = make_provider("acme", models=("m1", "m2"))
        beta = make_provider("beta", api_key="sk-test-placeholder-5678", models=("m3",))
        profile = Profile(name="Test", model="acme/m1", providers={"acme": acme, "beta": beta})

        handler, requests = recording_handler(_profile_provider_responder)
        with make_client(handler) as client:
            reports = probe_profile(profile, client=client, parallel=False)

        assert [(r.provider_id, r.model_id) for r in reports] == [
            ("acme", "m1"),
            ("acme", "m2"),
            ("beta", "m3"),
        ]
        for report in reports:
            assert report.ok is True
            assert report.recommended_package == PACKAGE_OPENAI_COMPATIBLE
            assert report.chat_completions.status == STATUS_OK
            assert report.responses.status == STATUS_503_NO_CHANNEL
        assert len(requests) == 6
        by_model = {(json.loads(r.content)["model"], r.url.path): r for r in requests}
        m1_chat = by_model[("m1", "/v1/chat/completions")]
        assert m1_chat.headers["authorization"] == f"Bearer {SECRET}"
        assert m1_chat.headers["x-title"] == "acme"
        m3_chat = by_model[("m3", "/v1/chat/completions")]
        assert m3_chat.headers["authorization"] == "Bearer sk-test-placeholder-5678"
        assert m3_chat.headers["x-title"] == "beta"

    def test_parallel_mode_preserves_report_order(self):
        acme = make_provider("acme", models=("m1", "m2"))
        beta = make_provider("beta", api_key="sk-test-placeholder-5678", models=("m3",))
        profile = Profile(name="Test", model="acme/m1", providers={"acme": acme, "beta": beta})

        handler, requests = recording_handler(_profile_provider_responder)
        with make_client(handler) as client:
            reports = probe_profile(profile, client=client)  # parallel by default
        assert [(r.provider_id, r.model_id) for r in reports] == [
            ("acme", "m1"),
            ("acme", "m2"),
            ("beta", "m3"),
        ]
        assert len(requests) == 6
        assert all(r.ok for r in reports)

    def test_empty_profile_returns_no_reports_without_requests(self):
        provider = make_provider(models=())
        profile = Profile(name="Empty", model="acme/m1", providers={"acme": provider})
        handler, requests = recording_handler(_profile_provider_responder)
        with make_client(handler) as client:
            assert probe_profile(profile, client=client) == []
        assert requests == []

    def test_invalid_max_workers(self):
        provider = make_provider(models=("m1", "m2"))
        profile = Profile(name="Test", model="acme/m1", providers={"acme": provider})
        handler, requests = recording_handler(_profile_provider_responder)
        with make_client(handler) as client:
            with pytest.raises(ValueError):
                probe_profile(profile, client=client, max_workers=0)
        assert requests == []

    def test_errors_are_redacted(self):
        provider = make_provider(api_key=SECRET, models=("m1",))

        def responder(request):
            key = request.headers["authorization"].removeprefix("Bearer ")
            return httpx.Response(401, text=f"invalid API key: {key}")

        profile = Profile(name="Test", model="acme/m1", providers={"acme": provider})
        with make_client(responder) as client:
            reports = probe_profile(profile, client=client, parallel=False)
        assert len(reports) == 1
        errors = [r.error for r in reports[0].results.values()]
        assert all(result.status == STATUS_401_UNAUTHORIZED_CLIENT for result in reports[0].results.values())
        assert all(MASKED in error and SECRET not in error for error in errors)


# ---------------------------------------------------------------------------
# run_opencode_reload
# ---------------------------------------------------------------------------


class TestRunOpencodeReload:
    def test_success(self, monkeypatch):
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            return SimpleNamespace(returncode=0, stdout="reloaded\n", stderr="")

        monkeypatch.setattr(discovery.subprocess, "run", fake_run)
        result = run_opencode_reload()

        assert result.ok is True
        assert result.command == ("opencode", "reload")
        assert result.exit_code == 0
        assert result.stdout == "reloaded\n"
        assert result.stderr == ""
        assert result.timed_out is False
        assert result.error is None
        command, kwargs = calls[0]
        assert command == ["opencode", "reload"]
        assert kwargs == {
            "capture_output": True,
            "text": True,
            "timeout": 30.0,
            "check": False,
            "cwd": None,
            "env": None,
            "shell": False,
        }

    def test_nonzero_exit_is_returned_not_raised(self, monkeypatch):
        monkeypatch.setattr(
            discovery.subprocess,
            "run",
            lambda command, **kwargs: SimpleNamespace(returncode=2, stdout="out", stderr="boom\n"),
        )
        result = run_opencode_reload()
        assert result.ok is False
        assert result.exit_code == 2
        assert result.stdout == "out"
        assert result.stderr == "boom\n"
        assert result.timed_out is False
        assert result.error is None

    def test_custom_executable_cwd_timeout_env(self, monkeypatch, tmp_path):
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            return SimpleNamespace(returncode=0, stdout="", stderr=None)

        monkeypatch.setattr(discovery.subprocess, "run", fake_run)
        env = {"PATH": "/usr/bin"}
        result = run_opencode_reload(
            executable="/opt/bin/opencode", cwd=tmp_path, timeout=5, env=env
        )

        assert result.ok is True
        assert result.stdout == ""
        assert result.stderr == ""
        assert result.command == ("/opt/bin/opencode", "reload")
        command, kwargs = calls[0]
        assert command == ["/opt/bin/opencode", "reload"]
        assert kwargs["cwd"] == str(tmp_path)
        assert kwargs["timeout"] == 5.0
        assert kwargs["env"] == env
        assert kwargs["env"] is not env
        assert kwargs["shell"] is False
        assert kwargs["check"] is False

    def test_missing_executable(self, monkeypatch):
        def fake_run(command, **kwargs):
            raise FileNotFoundError(2, "No such file or directory", command[0])

        monkeypatch.setattr(discovery.subprocess, "run", fake_run)
        result = run_opencode_reload()
        assert result.ok is False
        assert result.exit_code == 127
        assert result.timed_out is False
        assert "not found" in result.error
        assert result.stderr == result.error
        assert result.stdout == ""

    def test_timeout_returns_partial_output(self, monkeypatch):
        def fake_run(command, **kwargs):
            raise subprocess.TimeoutExpired(
                cmd=command, timeout=kwargs["timeout"], output=b"partial out", stderr=b"partial err"
            )

        monkeypatch.setattr(discovery.subprocess, "run", fake_run)
        result = run_opencode_reload(timeout=5)
        assert result.ok is False
        assert result.exit_code == 124
        assert result.timed_out is True
        assert result.stdout == "partial out"
        assert "partial err" in result.stderr
        assert "timed out after 5s" in result.error
        assert "timed out after 5s" in result.stderr

    def test_permission_error(self, monkeypatch):
        def fake_run(command, **kwargs):
            raise PermissionError("denied")

        monkeypatch.setattr(discovery.subprocess, "run", fake_run)
        result = run_opencode_reload()
        assert result.ok is False
        assert result.exit_code == 126
        assert "could not run" in result.error

    def test_invalid_timeout_does_not_run_command(self, monkeypatch):
        def fake_run(command, **kwargs):
            raise AssertionError("subprocess.run must not be called")

        monkeypatch.setattr(discovery.subprocess, "run", fake_run)
        with pytest.raises(ValueError):
            run_opencode_reload(timeout=0)


# ---------------------------------------------------------------------------
# Logging safety
# ---------------------------------------------------------------------------


def test_logs_never_contain_full_api_key(caplog):
    caplog.set_level(logging.DEBUG, logger="opencode_profiles.discovery")
    other_secret = "sk-test-placeholder-9999"

    def responder(request):
        if request.method == "GET":
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "m1"}]})
            return httpx.Response(404, text="nope")
        if request.url.path.endswith("/chat/completions"):
            key = request.headers["authorization"].removeprefix("Bearer ")
            return httpx.Response(401, text=f"bad key {key}")
        return sse_response(responses_created(), responses_delta("OK"), done=True)

    with make_client(responder) as client:
        discovered = discover_models("https://api.river.ai", SECRET, client=client)
        report = probe_model(discovered.base_url, SECRET, "m1", client=client, parallel=False)
        failed = probe_chat_completions(discovered.base_url, other_secret, "m1", client=client)

    assert discovered.models == ["m1"]
    assert report.recommended_package == PACKAGE_OPENAI_RESPONSES
    assert failed.status == STATUS_401_UNAUTHORIZED_CLIENT
    assert "sk-t...9999" in failed.error and other_secret not in failed.error
    chat_error = report.chat_completions.error
    assert MASKED in chat_error and SECRET not in chat_error

    text = caplog.text
    assert SECRET not in text
    assert other_secret not in text
    assert MASKED in text
    assert "sk-t...9999" in text
    messages = [record.getMessage() for record in caplog.records]
    assert any("discovering models" in message for message in messages)
    assert any("probing" in message for message in messages)
