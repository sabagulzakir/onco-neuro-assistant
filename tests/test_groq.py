import json

import httpx
import pytest

from src.config import Settings
from src.groq_client import GroqClient
from src.llm import GeminiMedicalClient, LLMConfigurationError, LLMServiceError, create_llm_client


class Backup:
    def stream_answer(self, *_):
        yield "from gemini"

    def generate_answer(self, *_):
        return "from gemini"

    def translate_query_to_english(self, *_):
        return "gemini translation"

    def generate_json(self, *_):
        return {"ok": True}

    def to_urdu_script(self, *_):
        return "from gemini"


def fake_stream(monkeypatch, status=200, pieces=(), finish="stop", broken=False):
    sent = []

    class Reply:
        status_code, is_success = status, status == 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def iter_lines(self):
            for piece in pieces:
                yield "data: " + json.dumps({"choices": [{"delta": {"content": piece}}]})
            if broken:
                raise httpx.ReadTimeout("slow")
            yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]})
            yield "data: [DONE]"

    monkeypatch.setattr("src.groq_client.httpx.stream", lambda *a, **kw: sent.append(kw["json"]) or Reply())
    return sent


def test_groq_answers_and_its_brackets_become_source_tags(monkeypatch):
    sent = fake_stream(monkeypatch, pieces=["Tremor ", "【Source 1】"])
    client = GroqClient("k", backup=Backup())
    assert "".join(client.stream_answer("q", "ctx")) == "Tremor [Source 1]"
    assert client.generate_answer("q", "ctx") == "Tremor [Source 1]"
    assert client.translate_query_to_english("q", "urdu") == "Tremor [Source 1]"
    assert [s["model"] for s in sent] == ["openai/gpt-oss-120b"] * 2 + ["openai/gpt-oss-20b"]


@pytest.mark.parametrize("case", [{"status": 429}, {"status": 401}, {"pieces": []}, {"broken": True}])
def test_gemini_takes_over_when_groq_cannot_answer(monkeypatch, case):
    fake_stream(monkeypatch, **case)
    client = GroqClient("k", backup=Backup())
    assert list(client.stream_answer("q", "ctx")) == ["from gemini"]
    assert client.generate_answer("q", "ctx") == "from gemini"
    assert client.translate_query_to_english("q", "urdu") == "gemini translation"
    with pytest.raises(LLMServiceError):
        list(GroqClient("k").stream_answer("q", "ctx"))


def test_a_half_finished_answer_is_an_error_not_a_mix(monkeypatch):
    fake_stream(monkeypatch, pieces=["Half"], broken=True)
    with pytest.raises(LLMServiceError):
        list(GroqClient("k", backup=Backup()).stream_answer("q", "ctx"))
    fake_stream(monkeypatch, pieces=["Half"], finish="length")
    assert GroqClient("k", backup=Backup()).generate_answer("q", "ctx") == "from gemini"


def test_client_selection_and_gemini_only_features():
    client = create_llm_client(Settings(groq_api_key="g", gemini_api_key="x", llm_provider="auto"))
    assert isinstance(client, GroqClient) and isinstance(client.backup, GeminiMedicalClient)
    assert hasattr(client, "transcribe_audio") and hasattr(client, "generate_json")
    alone = create_llm_client(Settings(groq_api_key="g", gemini_api_key="", llm_provider="auto"))
    assert not hasattr(alone, "transcribe_audio")
    with pytest.raises(LLMConfigurationError):
        alone.generate_json("s", [{"text": "report"}], {})
    assert isinstance(create_llm_client(Settings(groq_api_key="g", gemini_api_key="x", llm_provider="gemini")), GeminiMedicalClient)


SCHEMA = {"type": "OBJECT", "properties": {"names": {"type": "ARRAY", "items": {"type": "STRING"}}}, "required": ["names"]}


def fake_post(monkeypatch, content='{"names": ["a"]}', status=200):
    sent = []

    def post(*_, **kw):
        sent.append(kw["json"])
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr("src.groq_client.httpx.post", post)
    return sent


def test_json_replies_use_a_strict_schema(monkeypatch):
    sent = fake_post(monkeypatch)
    assert GroqClient("key").generate_json("s", "p", SCHEMA) == {"names": ["a"]}
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert schema["properties"]["names"] == {"type": "array", "items": {"type": "string"}}


@pytest.mark.parametrize("reply", [{"status": 429}, {"content": "not json"}, {"content": "{}"}, {"content": "[]"}])
def test_json_falls_back_to_gemini(monkeypatch, reply):
    fake_post(monkeypatch, **reply)
    assert GroqClient("key", backup=Backup()).generate_json("s", "p", SCHEMA) == {"ok": True}
    with pytest.raises(LLMServiceError):
        GroqClient("key").generate_json("s", "p", SCHEMA)


def test_files_never_go_to_groq(monkeypatch):
    sent = fake_post(monkeypatch)
    assert GroqClient("key", backup=Backup()).generate_json("s", [{"text": "report"}], SCHEMA) == {"ok": True}
    assert not sent
