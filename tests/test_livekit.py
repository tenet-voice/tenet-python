from unittest.mock import MagicMock, AsyncMock, patch
import pytest

from tenet.livekit import TenetLLM


def test_tenet_llm_stores_config():
    inner_llm = MagicMock()
    llm = TenetLLM(tenet_key="sk-tnt-xxx", llm=inner_llm)

    assert llm._tenet_key == "sk-tnt-xxx"
    assert llm._inner_llm is inner_llm


def test_tenet_llm_delegates_chat():
    inner_llm = MagicMock()
    inner_llm._client = None
    inner_llm.chat = MagicMock(return_value="response")
    llm = TenetLLM(tenet_key="sk-tnt-xxx", llm=inner_llm)

    result = llm.chat(chat_ctx="ctx")
    inner_llm.chat.assert_called_once_with(chat_ctx="ctx")


def test_tenet_llm_sets_session_id():
    inner_llm = MagicMock()
    llm = TenetLLM(tenet_key="sk-tnt-xxx", llm=inner_llm)

    participant = MagicMock()
    participant.identity = "caller_456"
    llm.set_participant(participant)

    assert llm._session_id == "caller_456"


def test_tenet_llm_sets_room_metadata():
    inner_llm = MagicMock()
    llm = TenetLLM(tenet_key="sk-tnt-xxx", llm=inner_llm)

    room = MagicMock()
    room.name = "test-room"
    room.sid = "RM_abc123"
    llm.set_room(room)

    assert llm._room_name == "test-room"
    assert llm._room_sid == "RM_abc123"
