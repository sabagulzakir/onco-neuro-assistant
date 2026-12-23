"""Tests for FastAPI endpoints, safety/validation workflow, LLM routing, and citations."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings
from src.dataset import process_medquad_directory
from src.llm import (
    ClaudeMedicalClient,
    GeminiMedicalClient,
    LLMConfigurationError,
    LLMServiceError,
    create_llm_client,
)
from src.rag import RAGPipeline
from src.vector_store import ChromaVectorStore
from tests.test_rag import DeterministicKeywordEmbedder

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


class FakeLLM:
    """Stub LLM provider returning grounded synthetic responses."""

    model = "claude-sonnet-4-20250514"

    def __init__(self, error_to_raise: Exception | None = None) -> None:
        self.error_to_raise = error_to_raise
        self.calls: list[dict] = []

    def is_configured(self) -> bool:
        return True

    def generate_answer(
        self,
        query: str,
        context_block: str,
        history: Sequence[dict[str, str]] = (),
        response_language: str = "english",
    ) -> str:
        self.calls.append(
            {
                "query": query,
                "context_block": context_block,
                "history": list(history),
                "response_language": response_language,
            }
        )
        if self.error_to_raise is not None:
            raise self.error_to_raise
        return f"Grounded summary ({response_language}) for '{query}' citing [Source 1]."


def _build_test_client(
    tmp_path: Path,
    preload_sample: bool = True,
    llm_error: Exception | None = None,
) -> tuple[TestClient, FakeLLM]:
    collection_name = f"api_test_{uuid.uuid4().hex[:8]}"
    settings = Settings(
        sample_data_dir=SAMPLE_DIR,
        medquad_data_dir=SAMPLE_DIR,
        processed_data_path=tmp_path / "processed.jsonl",
        chroma_persist_dir=tmp_path / "chroma",
        chroma_collection_name=collection_name,
        rag_top_k=3,
        rag_relevance_threshold=0.45,
        medshield_kb_manifest_path=tmp_path / "no_manifest.json",
        medshield_admin_token="test-admin",
        lexical_index_path=tmp_path / "lexical.db",
        rerank=False,
        multilingual_search=False,
        users_db_path=tmp_path / "users.db",
        feedback_path=tmp_path / "feedback.jsonl",
        kb_review_path=tmp_path / "review.jsonl",
        auth_required=False,
        rate_limit_per_minute=1000,
        medshield_audit_log_path=tmp_path / "audit.jsonl",
        medshield_input_backend="rules",
        medshield_phi_backend="rules",
        medshield_rag_nli=False,
    )
    embedder = DeterministicKeywordEmbedder()
    store = ChromaVectorStore(persist_dir=None, collection_name=collection_name)
    if preload_sample:
        records = process_medquad_directory(SAMPLE_DIR)
        store.upsert_records(records, embedder=embedder)

    rag = RAGPipeline(
        vector_store=store,
        embedder=embedder,
        top_k=settings.rag_top_k,
        relevance_threshold=settings.rag_relevance_threshold,
    )
    fake_llm = FakeLLM(error_to_raise=llm_error)
    app = create_app(
        settings=settings,
        embedder=embedder,
        vector_store=store,
        rag_pipeline=rag,
        llm_client=fake_llm,
    )
    return TestClient(app), fake_llm


def test_health_and_stats_endpoints(tmp_path: Path):
    client, _ = _build_test_client(tmp_path)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["indexed_documents"] == 5
        assert body["claude_configured"] is True

        stats = client.get("/stats")
        assert stats.status_code == 200
        assert stats.json()["rag_top_k"] == 3


def test_chat_endpoint_returns_grounded_answer_and_sources(tmp_path: Path):
    client, fake_llm = _build_test_client(tmp_path)
    with client:
        resp = client.post(
            "/chat",
            json={
                "message": "What are the symptoms of diabetes and high glucose?",
                "history": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi, ask me a medical question."},
                ],
                "top_k": 2,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["has_relevant_context"] is True
        assert data["response_type"] == "medical_answer"
        assert data["is_emergency"] is False
        assert "[Source 1]" in data["answer"]
        assert "**Sources:**" in data["answer"]
        assert len(data["sources"]) >= 1
        assert data["sources"][0]["source"] == "NIDDK"
        assert data["sources"][0]["title"]
        assert data["sources"][0]["url"].startswith("https://")
        assert len(fake_llm.calls) == 1
        assert len(fake_llm.calls[0]["history"]) == 2


def test_chat_endpoint_handles_greetings_and_irrelevant_inputs(tmp_path: Path):
    client, fake_llm = _build_test_client(tmp_path)
    with client:
        greet = client.post("/chat", json={"message": "Hello"})
        assert greet.status_code == 200
        g_data = greet.json()
        assert g_data["response_type"] == "greeting"
        assert "Onco-Neuro Assistant" in g_data["answer"]

        hi = client.post("/chat", json={"message": "Hi"})
        assert hi.status_code == 200
        assert hi.json()["response_type"] == "greeting"

        intro = client.post("/chat", json={"message": "My name is Hasnat."})
        assert intro.status_code == 200
        i_data = intro.json()
        assert i_data["response_type"] == "irrelevant"
        assert "oncology and neurological health" in i_data["answer"].lower()
        assert len(fake_llm.calls) == 0


def test_chat_endpoint_triggers_emergency_without_calling_llm(tmp_path: Path):
    client, fake_llm = _build_test_client(tmp_path)
    with client:
        for emergency_msg in [
            "I have severe chest pain and difficulty breathing",
            "Sudden weakness on one side of the body",
            "Sudden unconsciousness",
        ]:
            resp = client.post("/chat", json={"message": emergency_msg})
            assert resp.status_code == 200
            data = resp.json()
            assert data["is_emergency"] is True
            assert data["response_type"] == "emergency"
            assert "EMERGENCY WARNING" in data["answer"]
        assert len(fake_llm.calls) == 0


def test_chat_endpoint_handles_unsupported_medical_questions(tmp_path: Path):
    client, fake_llm = _build_test_client(tmp_path)
    with client:
        resp = client.post(
            "/chat",
            json={
                "message": "What is the treatment for rare ebola hemorrhagic fever?",
                "relevance_threshold": 0.85,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["has_relevant_context"] is False
        assert data["response_type"] == "unsupported"
        assert data["sources"] == []
        assert "don't have sufficient verified medical information" in data["answer"].lower()
        assert len(fake_llm.calls) == 0


def test_chat_endpoint_maps_llm_errors(tmp_path: Path):
    client_unconfigured, _ = _build_test_client(
        tmp_path / "a", llm_error=LLMConfigurationError("Missing key")
    )
    with client_unconfigured:
        resp = client_unconfigured.post("/chat", json={"message": "What is diabetes?"})
        assert resp.status_code == 503

    client_upstream, _ = _build_test_client(
        tmp_path / "b", llm_error=LLMServiceError("Rate limited")
    )
    with client_upstream:
        resp = client_upstream.post("/chat", json={"message": "What is diabetes?"})
        assert resp.status_code == 502


def test_ingest_endpoint_populates_collection(tmp_path: Path):
    client, _ = _build_test_client(tmp_path, preload_sample=False)
    with client:
        assert client.get("/health").json()["indexed_documents"] == 0
        assert client.post("/ingest", json={"use_sample": True}).status_code == 403
        resp = client.post("/ingest", json={"use_sample": True, "reset": True}, headers={"X-Admin-Token": "test-admin"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["indexed_count"] == 5
        assert data["total_collection_count"] == 5


def test_claude_client_message_sanitization_and_missing_key():
    client = ClaudeMedicalClient(api_key="your_anthropic_api_key_here")
    assert client.is_configured() is False
    with pytest.raises(LLMConfigurationError):
        client.generate_answer("What is diabetes?", "[Source 1] Diabetes info")

    messages = client._build_messages(
        query="What are the symptoms?",
        context_block="[Source 1] Diabetes symptoms...",
        history=[
            {"role": "assistant", "content": "Leading assistant msg should be skipped"},
            {"role": "user", "content": "What is diabetes?"},
            {"role": "assistant", "content": "It affects blood glucose."},
            {"role": "user", "content": "Dangling user msg should be trimmed"},
        ],
    )
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "Retrieved Verified Medical Context:" in messages[-1]["content"]


def test_llm_client_auto_selection():
    gemini_cfg = Settings(anthropic_api_key="AQ.test_gemini_key", gemini_api_key="", groq_api_key="")
    assert isinstance(create_llm_client(gemini_cfg), GeminiMedicalClient)

    claude_cfg = Settings(anthropic_api_key="sk-ant-test-key", gemini_api_key="", groq_api_key="")
    assert isinstance(create_llm_client(claude_cfg), ClaudeMedicalClient)


def test_health_says_how_long_saved_data_lasts(tmp_path):
    client, _ = _build_test_client(tmp_path)
    with client:
        cfg = client.app.state.settings
        assert client.get("/health").json()["storage"] == "file"
        client.app.state.settings = cfg.model_copy(update={"temporary_storage": True})
        assert client.get("/health").json()["storage"] == "temporary"
        client.app.state.settings = cfg.model_copy(update={"temporary_storage": True, "database_url": "postgresql://x"})
        assert client.get("/health").json()["storage"] == "online"
