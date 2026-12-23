"""Centralized application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings for dataset processing, RAG, API, and UI."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM API Configuration (Anthropic Claude + optional Google Gemini)
    llm_provider: str = Field(default="auto", description="auto | groq | anthropic | gemini")
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    claude_model: str = Field(default="claude-sonnet-4-20250514")
    claude_max_tokens: int = Field(default=1024, ge=64, le=8192)
    claude_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_model: str = Field(default="gemini-3-flash-preview")
    groq_api_key: str = Field(default="", description="Groq answers chat first when set; Gemini is the backup")
    groq_model: str = Field(default="openai/gpt-oss-120b")
    groq_translate_model: str = Field(default="openai/gpt-oss-20b")

    # Paths
    medquad_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw" / "MedQuAD")
    sample_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "sample")
    processed_data_path: Path = Field(
        default=PROJECT_ROOT / "data" / "processed" / "medquad_qa.jsonl"
    )
    chroma_persist_dir: Path = Field(default=PROJECT_ROOT / "data" / "chroma_db")
    chroma_collection_name: str = Field(default="medquad_qa")

    # Embedding model (BAAI BGE)
    embedding_model_name: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_batch_size: int = Field(default=64, ge=1, le=512)
    embedding_device: str = Field(default="cpu")
    embedding_backend: str = Field(
        default="sentence-transformers",
        description="sentence-transformers (torch) | onnx (lightweight, no torch)",
    )

    # RAG settings
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_relevance_threshold: float = Field(
        default=0.64, ge=0.0, le=1.0, description="Off-topic questions score up to 0.63, medical ones from 0.68"
    )
    rag_max_history_turns: int = Field(default=6, ge=0, le=20)

    # Search upgrades
    hybrid_search: bool = Field(default=True, description="Add BM25 keyword search to vector search")
    lexical_index_path: Path = Field(default=PROJECT_ROOT / "data" / "lexical.db")
    rerank: bool = Field(
        default=True, description="Reorder results with a cross-encoder. Adds about 0.8 s; keyword search helps only with it"
    )
    multilingual_search: bool = Field(
        default=True, description="Search Urdu script directly when its translation fails and the index exists"
    )
    multilingual_threshold: float = Field(default=0.805, ge=0.0, le=1.0, description="E5 scores run higher than BGE")
    multilingual_index_dir: Path = Field(default=PROJECT_ROOT / "data" / "chroma_multilingual")

    # MedShield AI firewall
    medshield_enabled: bool = Field(default=True)
    medshield_input_backend: str = Field(
        default="auto", description="auto (hybrid if the trained model exists, else rules) | rules | model | hybrid"
    )
    medshield_input_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="None = use the threshold saved with the trained model"
    )
    medshield_input_model_path: str = Field(default=str(PROJECT_ROOT / "models" / "medshield_input"))
    medshield_multilingual_path: str = Field(default=str(PROJECT_ROOT / "models" / "medshield_multilingual"))
    medshield_phi_backend: str = Field(default="auto", description="auto | rules | hybrid (regex + NER model)")
    medshield_phi_model_path: str = Field(default=str(PROJECT_ROOT / "models" / "medshield_phi"))
    medshield_rag_nli: bool = Field(default=False, description="NLI contradiction check (adds CPU latency)")
    medshield_nli_model: str = Field(default="cross-encoder/nli-MiniLM2-L6-H768")
    medshield_nli_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    medshield_kb_manifest_path: Path = Field(default=PROJECT_ROOT / "data" / "medshield" / "kb_manifest.json")
    medshield_audit_log_path: Optional[Path] = Field(
        default=PROJECT_ROOT / "data" / "medshield_logs" / "audit.jsonl"
    )
    medshield_admin_token: str = Field(
        default="", description="Required to see individual (PHI-masked) prompts on the dashboard"
    )

    # Accounts, limits and stored files
    auth_required: bool = Field(default=False, description="Ask people to log in before using the assistant")
    allow_signup: bool = Field(default=True)
    users_db_path: Path = Field(default=PROJECT_ROOT / "data" / "private" / "users.db")
    temporary_storage: bool = False  # set on a server that loses its files at a restart
    database_url: str = Field(
        default="", description="Postgres address (Neon, Supabase). Empty: accounts and saved data stay in files on this computer"
    )
    answer_cache_days: float = Field(default=7, ge=0, description="Remember answers to repeated questions; 0 = off")
    rate_limit_per_minute: int = Field(default=30, ge=0, description="AI requests per person; 0 = no limit")
    rate_limit_per_day: int = Field(default=500, ge=0)
    feedback_path: Path = Field(default=PROJECT_ROOT / "data" / "private" / "feedback.jsonl")
    kb_review_path: Path = Field(default=PROJECT_ROOT / "data" / "private" / "kb_review.jsonl")

    # WhatsApp Cloud API (off until all four are set)
    whatsapp_token: str = Field(default="")
    whatsapp_phone_id: str = Field(default="")
    whatsapp_verify_token: str = Field(default="")
    whatsapp_app_secret: str = Field(default="")

    # Server & client settings
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    backend_url: str = Field(default="http://127.0.0.1:8000")
    log_level: str = Field(default="INFO")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
