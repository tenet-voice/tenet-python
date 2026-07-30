import httpx
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
import json

from tenet.core import (
    TenetTransport,
    wrap,
    set_session_id,
    clear_session_id,
    set_session_tags,
    clear_session_tags,
)

PROXY_URL = "https://inference.trytenet.ai"


class FakeTransport(httpx.BaseTransport):
    def __init__(self, response_status=200, response_json=None):
        self.last_request = None
        self._status = response_status
        self._json = response_json or {"choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]}

    def handle_request(self, request):
        self.last_request = request
        body = json.dumps(self._json).encode()
        return httpx.Response(self._status, content=body, headers={"content-type": "application/json"})


def make_client(transport=None):
    """Create a minimal httpx-backed openai-like client for testing."""
    t = transport or FakeTransport()
    client = httpx.Client(transport=t, base_url="https://api.openai.com")
    return client, t


def test_rewrites_url():
    inner = FakeTransport()
    transport = TenetTransport(inner=inner, tenet_key="sk-tnt-xxx", original_base_url="https://api.openai.com")

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions", json={"model": "gpt-4o"})
    transport.handle_request(request)

    assert inner.last_request.url.host == "inference.trytenet.ai"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenet_key", ""),
        ("original_base_url", "not-a-url"),
        ("proxy_url", "ftp://inference.trytenet.ai"),
        ("timeout", 0),
    ],
)
def test_rejects_invalid_transport_configuration(field, value):
    kwargs = {
        "inner": FakeTransport(),
        "tenet_key": "sk-tnt-xxx",
        "original_base_url": "https://api.openai.com",
        "proxy_url": PROXY_URL,
        "timeout": 5.0,
    }
    kwargs[field] = value

    with pytest.raises(ValueError):
        TenetTransport(**kwargs)


def test_injects_tenet_key():
    inner = FakeTransport()
    transport = TenetTransport(inner=inner, tenet_key="sk-tnt-xxx", original_base_url="https://api.openai.com")

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions",
                            headers={"Authorization": "Bearer sk_xxx"},
                            json={"model": "gpt-4o"})
    transport.handle_request(request)

    assert inner.last_request.headers["X-Tenet-Key"] == "sk-tnt-xxx"


def test_preserves_auth():
    inner = FakeTransport()
    transport = TenetTransport(inner=inner, tenet_key="sk-tnt-xxx", original_base_url="https://api.openai.com")

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions",
                            headers={"Authorization": "Bearer sk_provider"},
                            json={"model": "gpt-4o"})
    transport.handle_request(request)

    assert inner.last_request.headers["Authorization"] == "Bearer sk_provider"


def test_injects_provider_url():
    inner = FakeTransport()
    # In real usage, the OpenAI client's base_url is swapped to proxy + original path,
    # so requests arrive with the original path structure (e.g. /openai/v1/chat/completions)
    transport = TenetTransport(inner=inner, tenet_key="sk-tnt-xxx", original_base_url="https://api.groq.com/openai")

    request = httpx.Request("POST", f"{PROXY_URL}/openai/v1/chat/completions", json={"model": "gpt-4o"})
    transport.handle_request(request)

    assert inner.last_request.headers["X-Provider-URL"] == "https://api.groq.com/openai/v1/chat/completions"


def test_injects_session_id():
    inner = FakeTransport()
    transport = TenetTransport(inner=inner, tenet_key="sk-tnt-xxx", original_base_url="https://api.openai.com")
    transport.session_id = "participant_123"

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions", json={"model": "gpt-4o"})
    transport.handle_request(request)

    assert inner.last_request.headers["X-Tenet-Session-Id"] == "participant_123"


def test_injects_session_tags():
    inner = FakeTransport()
    transport = TenetTransport(inner=inner, tenet_key="sk-tnt-xxx", original_base_url="https://api.openai.com")
    transport.session_tags = ["beta", "internal"]

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions", json={"model": "gpt-4o"})
    transport.handle_request(request)

    assert inner.last_request.headers["X-Tenet-Session-Tags"] == "beta,internal"


def test_no_session_id_when_unset():
    inner = FakeTransport()
    transport = TenetTransport(inner=inner, tenet_key="sk-tnt-xxx", original_base_url="https://api.openai.com")

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions", json={"model": "gpt-4o"})
    transport.handle_request(request)

    assert "X-Tenet-Session-Id" not in inner.last_request.headers


def test_failover_on_5xx():
    failing = FakeTransport(response_status=502)
    fallback = FakeTransport(response_status=200)
    transport = TenetTransport(inner=failing, tenet_key="sk-tnt-xxx",
                                original_base_url="https://api.openai.com",
                                failover=True, fallback_transport=fallback)

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions",
                            headers={"Authorization": "Bearer sk_xxx"},
                            json={"model": "gpt-4o"})
    resp = transport.handle_request(request)

    assert resp.status_code == 200
    assert fallback.last_request is not None
    assert fallback.last_request.url.host == "api.openai.com"


def test_no_failover_on_4xx():
    failing = FakeTransport(response_status=401)
    fallback = FakeTransport(response_status=200)
    transport = TenetTransport(inner=failing, tenet_key="sk-tnt-xxx",
                                original_base_url="https://api.openai.com",
                                failover=True, fallback_transport=fallback)

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions",
                            headers={"Authorization": "Bearer sk_xxx"},
                            json={"model": "gpt-4o"})
    resp = transport.handle_request(request)

    assert resp.status_code == 401
    assert fallback.last_request is None


def test_failover_disabled():
    failing = FakeTransport(response_status=502)
    transport = TenetTransport(inner=failing, tenet_key="sk-tnt-xxx",
                                original_base_url="https://api.openai.com",
                                failover=False)

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions",
                            headers={"Authorization": "Bearer sk_xxx"},
                            json={"model": "gpt-4o"})
    resp = transport.handle_request(request)

    assert resp.status_code == 502


def test_preserves_body():
    inner = FakeTransport()
    transport = TenetTransport(inner=inner, tenet_key="sk-tnt-xxx", original_base_url="https://api.openai.com")

    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}], "stream": True}
    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions", json=body)
    transport.handle_request(request)

    forwarded_body = json.loads(inner.last_request.content)
    assert forwarded_body["model"] == "gpt-4o"
    assert forwarded_body["messages"] == [{"role": "user", "content": "Hello"}]
    assert forwarded_body["stream"] is True


def test_applies_connect_timeout_to_proxy_request():
    """wrap(timeout=...) must actually reach the transport.

    It was accepted and stored but never applied, so the documented 5s
    connect timeout did nothing and a hung proxy could stall a call
    indefinitely instead of failing over.
    """
    inner = FakeTransport()
    transport = TenetTransport(
        inner=inner, tenet_key="sk-tnt-xxx",
        original_base_url="https://api.openai.com", timeout=2.5,
    )

    request = httpx.Request("POST", f"{PROXY_URL}/v1/chat/completions", json={"model": "gpt-4o"})
    transport.handle_request(request)

    assert inner.last_request.extensions["timeout"]["connect"] == 2.5


def test_connect_timeout_does_not_cap_read():
    """Streaming generations outlive the connect timeout; only connect is bounded."""
    inner = FakeTransport()
    transport = TenetTransport(
        inner=inner, tenet_key="sk-tnt-xxx",
        original_base_url="https://api.openai.com", timeout=2.5,
    )

    request = httpx.Request(
        "POST", f"{PROXY_URL}/v1/chat/completions", json={"model": "gpt-4o"},
        extensions={"timeout": {"connect": 60.0, "read": 120.0, "write": 60.0, "pool": 60.0}},
    )
    transport.handle_request(request)

    assert inner.last_request.extensions["timeout"]["read"] == 120.0


def test_telemetry_bounds_read_not_just_connect():
    """Telemetry is fire-and-forget on a daemon thread with nobody reading the
    result — a connect-only timeout still leaks a thread per failover if the
    server accepts the connection and then stalls. Bound the whole exchange.
    """
    inner = FakeTransport()
    transport = TenetTransport(
        inner=inner, tenet_key="sk-tnt-xxx",
        original_base_url="https://api.openai.com", timeout=2.5,
    )

    transport._send_telemetry("boom")

    timeout = inner.last_request.extensions["timeout"]
    assert timeout["connect"] == 2.5
    assert timeout["read"] == 2.5
    assert timeout["write"] == 2.5
    assert timeout["pool"] == 2.5
