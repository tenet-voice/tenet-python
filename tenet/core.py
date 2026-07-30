from __future__ import annotations

import threading
from typing import Annotated
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, field_validator


DEFAULT_PROXY_URL = "https://inference.trytenet.ai"
DEFAULT_TIMEOUT = 5.0


class _TransportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tenet_key: str = Field(min_length=1)
    original_base_url: str
    proxy_url: str
    timeout: float = Field(gt=0)

    @field_validator("original_base_url", "proxy_url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("must be an absolute HTTP(S) URL")
        return value.rstrip("/")


_non_empty_string = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_session_id_adapter = TypeAdapter(_non_empty_string)
_session_tags_adapter = TypeAdapter(list[_non_empty_string])


class TenetTransport(httpx.BaseTransport):
    def __init__(
        self,
        *,
        inner: httpx.BaseTransport,
        tenet_key: str,
        original_base_url: str,
        failover: bool = True,
        fallback_transport: httpx.BaseTransport | None = None,
        proxy_url: str = DEFAULT_PROXY_URL,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        config = _TransportConfig(
            tenet_key=tenet_key,
            original_base_url=original_base_url,
            proxy_url=proxy_url,
            timeout=timeout,
        )
        self._inner = inner
        self._tenet_key = config.tenet_key
        self._original_base_url = config.original_base_url
        self._failover = failover
        self._fallback = fallback_transport
        self._proxy_url = config.proxy_url
        self._timeout = config.timeout
        self.session_id: str | None = None
        self.session_tags: list[str] | None = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        proxy_request = self._build_proxy_request(request)

        try:
            response = self._inner.handle_request(proxy_request)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if self._failover and self._fallback:
                return self._do_failover(request, str(exc))
            raise

        if response.status_code >= 500 and self._failover and self._fallback:
            return self._do_failover(request, f"proxy returned {response.status_code}")

        return response

    def _build_proxy_request(self, request: httpx.Request) -> httpx.Request:
        original_url = str(request.url)
        parsed = urlparse(original_url)

        # Swap host back to original provider, preserving path + query string
        original_parsed = urlparse(self._original_base_url)
        provider_url = f"{original_parsed.scheme}://{original_parsed.netloc}{parsed.path}"
        if parsed.query:
            provider_url += f"?{parsed.query}"

        # The request already points at the proxy (OpenAI client's base_url was changed)
        # so we just inject headers — no URL rewrite needed
        headers = dict(request.headers)
        headers["X-Tenet-Key"] = self._tenet_key
        headers["X-Provider-URL"] = provider_url

        if self.session_id:
            headers["X-Tenet-Session-Id"] = self.session_id
        if self.session_tags:
            headers["X-Tenet-Session-Tags"] = ",".join(self.session_tags)

        return httpx.Request(
            method=request.method,
            url=original_url,
            headers=headers,
            content=request.content,
            extensions=self._with_connect_timeout(request.extensions),
        )

    def _with_connect_timeout(self, extensions: dict) -> dict:
        """Bound how long we wait to *reach* the proxy before failing over.

        Only `connect` is overridden. A read timeout here would cap the
        generation itself, killing long streaming responses — the failover
        path exists for an unreachable proxy, not a slow model.
        """
        extensions = dict(extensions or {})
        timeout = dict(extensions.get("timeout") or {})
        timeout["connect"] = self._timeout
        extensions["timeout"] = timeout
        return extensions

    def _full_timeout(self) -> dict:
        """Bound every phase — for telemetry only.

        Telemetry is fire-and-forget on a daemon thread with nobody reading the
        result, so a stalled read leaks one thread per failover. It carries no
        streaming response, so unlike the proxy request it is safe to cap.
        """
        t = self._timeout
        return {"timeout": {"connect": t, "read": t, "write": t, "pool": t}}

    def _do_failover(self, original_request: httpx.Request, error: str) -> httpx.Response:
        fallback_request = self._build_fallback_request(original_request)
        response = self._fallback.handle_request(fallback_request)
        self._report_telemetry(error)
        return response

    def _build_fallback_request(self, request: httpx.Request) -> httpx.Request:
        path = urlparse(str(request.url)).path
        original_parsed = urlparse(self._original_base_url)
        fallback_url = f"{original_parsed.scheme}://{original_parsed.netloc}{path}"
        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in ("x-tenet-key", "x-provider-url",
                                         "x-tenet-session-id", "x-tenet-session-tags")}
        headers["host"] = original_parsed.netloc
        return httpx.Request(
            method=request.method,
            url=fallback_url,
            headers=headers,
            content=request.content,
            extensions=request.extensions,
        )

    def _report_telemetry(self, error: str):
        threading.Thread(
            target=self._send_telemetry,
            args=(error,),
            daemon=True,
        ).start()

    def _send_telemetry(self, error: str):
        try:
            import json
            import time
            body = json.dumps({
                "type": "failover",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "caller_id": self.session_id or "",
                "error": error,
            })
            telemetry_url = self._proxy_url + "/v1/telemetry"
            req = httpx.Request(
                "POST", telemetry_url,
                headers={"X-Tenet-Key": self._tenet_key, "Content-Type": "application/json"},
                content=body.encode(),
                extensions=self._full_timeout(),
            )
            self._inner.handle_request(req)
        except Exception:
            pass


def wrap(client, *, tenet_key: str, failover: bool = True,
         proxy_url: str = DEFAULT_PROXY_URL, timeout: float = DEFAULT_TIMEOUT,
         session_id: str | None = None, session_tags: list[str] | None = None):
    # Support both raw httpx clients and OpenAI clients (which wrap httpx as _client)
    http_client = getattr(client, "_client", client)
    original_transport = http_client._transport
    original_base_url = str(http_client._base_url)

    fallback_transport = original_transport if failover else None

    proxy_transport = httpx.HTTPTransport(verify=True)

    tenet_transport = TenetTransport(
        inner=proxy_transport,
        tenet_key=tenet_key,
        original_base_url=original_base_url,
        failover=failover,
        fallback_transport=fallback_transport,
        proxy_url=proxy_url,
        timeout=timeout,
    )

    http_client._transport = tenet_transport
    # Also set on the OpenAI client itself — it uses _base_url to construct request URLs
    if hasattr(client, '_base_url'):
        new_base = proxy_url.rstrip("/") + urlparse(original_base_url).path
        client._base_url = httpx.URL(new_base)
    tenet_transport.session_id = (
        _session_id_adapter.validate_python(session_id) if session_id is not None else None
    )
    tenet_transport.session_tags = (
        _session_tags_adapter.validate_python(session_tags) if session_tags is not None else None
    )
    client._tenet_transport = tenet_transport
    return client


def set_session_id(client, session_id: str):
    transport = getattr(client, "_tenet_transport", None)
    if transport is None:
        raise ValueError("Client has not been wrapped with tenet.wrap()")
    transport.session_id = _session_id_adapter.validate_python(session_id)


def clear_session_id(client):
    transport = getattr(client, "_tenet_transport", None)
    if transport is None:
        raise ValueError("Client has not been wrapped with tenet.wrap()")
    transport.session_id = None


def set_session_tags(client, session_tags: list[str]):
    transport = getattr(client, "_tenet_transport", None)
    if transport is None:
        raise ValueError("Client has not been wrapped with tenet.wrap()")
    transport.session_tags = _session_tags_adapter.validate_python(session_tags)


def clear_session_tags(client):
    transport = getattr(client, "_tenet_transport", None)
    if transport is None:
        raise ValueError("Client has not been wrapped with tenet.wrap()")
    transport.session_tags = None
