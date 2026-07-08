from __future__ import annotations

from tenet.core import set_session_id


class TenetLLM:
    def __init__(self, *, tenet_key: str, llm, failover: bool = True,
                 proxy_url: str = "https://inference.trytenet.ai"):
        self._tenet_key = tenet_key
        self._inner_llm = llm
        self._failover = failover
        self._proxy_url = proxy_url
        self._session_id: str | None = None
        self._room_name: str | None = None
        self._room_sid: str | None = None
        self._wrapped = False

    def _ensure_wrapped(self):
        if not self._wrapped:
            from tenet.core import wrap
            http_client = getattr(self._inner_llm, "_client", None)
            if http_client is not None:
                wrap(http_client, tenet_key=self._tenet_key,
                     failover=self._failover, proxy_url=self._proxy_url)
            self._wrapped = True

    def set_participant(self, participant):
        self._session_id = participant.identity
        self._update_session_id()

    def set_room(self, room):
        self._room_name = room.name
        self._room_sid = room.sid

    def _update_session_id(self):
        http_client = getattr(self._inner_llm, "_client", None)
        if http_client and self._session_id:
            try:
                set_session_id(http_client, self._session_id)
            except ValueError:
                pass

    def chat(self, **kwargs):
        self._ensure_wrapped()
        return self._inner_llm.chat(**kwargs)

    def __getattr__(self, name):
        return getattr(self._inner_llm, name)
