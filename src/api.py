"""FastAPI backend exposing Onco-Neuro RAG chat, ingestion, stats, and health endpoints."""

from __future__ import annotations

import base64
import binascii
import hashlib
import inspect
import json
import logging
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from src.chats import GUEST, ChatIds, ChatStore, SaveChatRequest
from src.config import Settings, get_settings
from src.diary import DiaryEntry, DiaryStore
from src.dataset import process_medquad_directory, save_records_jsonl
from src.embeddings import EmbeddingProvider, create_embedder
from src.feedback import feedback_summary, save_feedback
from src.grounding import unsupported_numbers
from src.interview import InterviewRequest, InterviewResponse, run_interview
from src.kb_gate import KnowledgeGate, save_held, waiting_documents
from src.answer_cache import AnswerCache, answer_key
from src.database import Database, DatabaseDown
from src.family import FamilyStore, NewMember, NewRecord, RecordStore
from src.language import fallback_medical_keywords_to_english, is_only_detail_request, prepare_retrieval_query
from src.medshield import (
    FirewallReport,
    InputGuard,
    MedShield,
    PHIGuard,
    RAGGuard,
    create_firewall,
    summarize_audit,
)
from src.llm import (
    MEDICAL_DISCLAIMER,
    SYSTEM_PROMPT,
    LLMConfigurationError,
    LLMProvider,
    LLMServiceError,
    _build_user_prompt,
    create_llm_client,
)
from src.rag import RAGPipeline, RAGResult, RetrievedSource, build_rag_pipeline
from src.report_reader import ReportError, ReportResponse, explain_report
from src.medicines import MedicineInfo, MedicineServiceError, medicine_info
from src.safety import (
    UNSUPPORTED_MEDICAL_MESSAGES,
    WHICH_TOPIC_MESSAGES,
    TOO_SHORT,
    SafetyOutcome,
    contains_medical_signal,
    detect_emergency,
    is_harmless_phrase,
    is_topic,
    lacks_topic,
    validate_and_screen_input,
)
from src.security import AuthError, RateLimiter, UserStore, is_admin
from src.streaming import masked_stream
from src.vector_store import ChromaVectorStore
from src.voice import SpeechError, clean_for_speech, synthesize
from src.whatsapp import WhatsAppBot, valid_signature

logger = logging.getLogger(__name__)


class HistoryMessage(BaseModel):
    """Single conversational turn from the client."""

    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """Request payload for the /chat endpoint."""

    message: str = Field(..., min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    relevance_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    qtype_filter: Optional[str] = Field(default=None, max_length=64)
    language: Optional[str] = Field(default="auto", max_length=32)


class SourceResponse(BaseModel):
    """Serialized retrieved medical source returned alongside an answer."""

    record_id: str
    title: str = ""
    question: str
    answer: str
    snippet: str = ""
    focus: str
    source: str
    url: str
    qtype: str
    semantic_group: str
    similarity_score: float


class ChatResponse(BaseModel):
    """Response payload for /chat."""

    answer: str
    sources: list[SourceResponse]
    has_relevant_context: bool
    top_score: float
    model: str
    disclaimer: str = MEDICAL_DISCLAIMER
    detected_language: str = "english"
    response_type: str = "medical_answer"
    is_emergency: bool = False
    emergency_category: Optional[str] = None
    firewall: Optional[dict] = None
    follow_up_topic: str = ""
    follow_ups: list[str] = Field(default_factory=list)  # kinds of question the sources can also answer about the topic
    unsupported_numbers: list[str] = Field(default_factory=list)  # numbers in the answer that no source contains


class FirewallScanRequest(BaseModel):
    """Text to run through the MedShield input and PHI guards."""

    text: str = Field(..., min_length=1, max_length=8000)


class FirewallScanResponse(BaseModel):
    """MedShield verdict for one piece of text."""

    input: dict
    phi_masked_text: str
    phi_findings: list[dict]


class TranscribeRequest(BaseModel):
    """A short voice recording, base64 encoded."""

    audio_base64: str = Field(..., min_length=1, max_length=14_000_000)  # about 5 minutes of 16 kHz WAV
    mime_type: str = Field(default="audio/wav", pattern=r"^audio/[\w.+-]+$")
    language: str = Field(default="auto", max_length=32)


class TranscribeResponse(BaseModel):
    """Text heard in a recording (empty when there was no clear speech)."""

    text: str


class SpeakRequest(BaseModel):
    """Text to read aloud."""

    text: str = Field(..., min_length=1, max_length=12_000)
    language: str = Field(default="english", pattern="^(english|urdu|roman_urdu)$")


class IngestRequest(BaseModel):
    """Request payload to trigger dataset ingestion."""

    input_dir: Optional[str] = None
    use_sample: bool = False
    max_records: Optional[int] = Field(default=None, ge=1)
    reset: bool = False


class IngestResponse(BaseModel):
    """Response payload after dataset ingestion."""

    indexed_count: int
    total_collection_count: int
    source_dir: str
    held_for_review: int = 0
    unchanged_count: int = 0


class Credentials(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=200)


class PasswordReset(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    recovery_code: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=200)


class PasswordOnly(BaseModel):
    password: str = Field(..., min_length=1, max_length=200)


class MedicineRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    language: str = Field(default="english", pattern="^(english|urdu|roman_urdu)$")


class FeedbackRequest(BaseModel):
    """A thumbs up or down on one answer."""

    helpful: bool
    question: str = Field(default="", max_length=2000)
    answer: str = Field(default="", max_length=12_000)
    comment: str = Field(default="", max_length=1000)
    language: str = Field(default="english", max_length=32)


class ReportRequest(BaseModel):
    """A medical report, base64 encoded (up to 8 MB)."""

    file_base64: str = Field(..., min_length=1, max_length=11_000_000)
    mime_type: str = Field(..., max_length=64)
    language: str = Field(default="english", pattern="^(english|urdu|roman_urdu)$")
    image_consent: bool = False


@dataclass(slots=True)
class PreparedChat:
    """A question that passed every check and is ready for the LLM."""

    query: str
    search_text: str  # the question and its English translation
    language: str
    rag_result: RAGResult
    history: list[dict[str, str]]
    report: Optional[FirewallReport]
    cache_key: str = ""  # empty: do not remember the answer


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    collection_name: str
    indexed_documents: int
    embedding_model: str
    claude_model: str
    claude_configured: bool
    storage: str = "file"  # online, file, or temporary: lost when the server restarts


class StatsResponse(BaseModel):
    """Vector store and RAG configuration statistics."""

    collection_name: str
    indexed_documents: int
    embedding_model: str
    rag_top_k: int
    rag_relevance_threshold: float
    claude_model: str


def _no_context_reply(indexed_count: int, language: str = "english") -> str:
    """Build a safe, non-hallucinating fallback message when retrieval yields no matches."""
    if indexed_count == 0:
        return (
            "The Onco-Neuro medical knowledge base is currently empty (0 indexed documents). "
            "Please run the ingestion pipeline first so I can answer using verified medical sources."
        )
    return UNSUPPORTED_MEDICAL_MESSAGES.get(language, UNSUPPORTED_MEDICAL_MESSAGES["english"])


def _append_verified_citations(answer: str, sources: list[RetrievedSource]) -> str:
    """Ensure every evidence-based answer includes verified source references and URLs."""
    if not sources or "sources:" in answer.lower():
        return answer

    seen_keys: set[tuple[str, str, str]] = set()
    lines: list[str] = ["", "**Sources:**"]
    for src in sources:
        title = src.resolved_title()
        org = src.source or "MedQuAD"
        url = (src.url or "").strip()
        dedup_key = (org, title, url)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        if url:
            lines.append(f"- **{org}** — {title} ({url})")
        else:
            lines.append(f"- **{org}** — {title}")

    return f"{answer.rstrip()}\n" + "\n".join(lines)


FOLLOW_UP_TYPES = ("symptoms", "causes", "treatment", "prevention", "exams and tests", "outlook")


def _follow_ups(store: ChromaVectorStore, sources: list[RetrievedSource]) -> tuple[str, list[str]]:
    """Up to three other things the knowledge base knows about the topic of the best source."""
    if not sources or not sources[0].focus:
        return "", []
    topic = sources[0].focus
    try:
        known = store.question_types(topic)
    except Exception as exc:  # suggestions are an extra, never a reason to lose the answer
        logger.warning("No follow-up questions: %s", exc)
        return "", []
    answered = {s.qtype for s in sources if s.focus == topic}
    return topic, [kind for kind in FOLLOW_UP_TYPES if kind in known and kind not in answered][:3]


def _llm_http_error(exc: Exception) -> HTTPException:
    """Map LLM failures to the status codes used across the API."""
    if isinstance(exc, LLMConfigurationError):
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))


def _require_feature(llm: LLMProvider, method: str) -> None:
    """Voice and interview features need the Gemini client."""
    if not hasattr(llm, method):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="This feature needs a Gemini API key."
        )


def _call_llm(
    llm: LLMProvider,
    query: str,
    context_block: str,
    history: list[dict[str, str]],
    response_language: str,
) -> str:
    """Invoke LLM provider while preserving compatibility with minimal test doubles."""
    params = inspect.signature(llm.generate_answer).parameters
    if "response_language" in params:
        return llm.generate_answer(
            query=query,
            context_block=context_block,
            history=history,
            response_language=response_language,
        )
    return llm.generate_answer(
        query=query,
        context_block=context_block,
        history=history,
    )


def create_app(
    settings: Optional[Settings] = None,
    embedder: Optional[EmbeddingProvider] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    rag_pipeline: Optional[RAGPipeline] = None,
    llm_client: Optional[LLMProvider] = None,
    firewall: Optional[MedShield] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with optional injected dependencies."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        logging.basicConfig(
            level=getattr(logging, cfg.log_level.upper(), logging.INFO),
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        active_embedder = embedder or create_embedder(
            backend=cfg.embedding_backend,
            model_name=cfg.embedding_model_name,
            device=cfg.embedding_device,
            batch_size=cfg.embedding_batch_size,
        )
        if embedder is None:
            threading.Thread(target=active_embedder.warm_up, daemon=True).start()
        active_store = vector_store or ChromaVectorStore(
            persist_dir=cfg.chroma_persist_dir,
            collection_name=cfg.chroma_collection_name,
        )
        active_rag = rag_pipeline or build_rag_pipeline(cfg, active_store, active_embedder)
        active_llm = llm_client or create_llm_client(cfg)
        active_firewall = firewall or create_firewall(cfg, vector_store=active_store, embedder=active_embedder)

        def place(name: str) -> Any:
            """The online database when one is set, otherwise a file beside users.db."""
            return online or cfg.users_db_path.with_name(name)

        online = Database(cfg.database_url.strip()) if cfg.database_url.strip() else None
        app_instance.state.users = UserStore(online or cfg.users_db_path)
        app_instance.state.diary = DiaryStore(place("diary.db"))
        app_instance.state.chats = ChatStore(place("chats.db"))
        app_instance.state.family = FamilyStore(place("family.db"))
        app_instance.state.records = RecordStore(place("records.db"))
        # Always a local file: answering must not wait for the online database
        app_instance.state.answers = AnswerCache(cfg.users_db_path.with_name("answers.db"))
        app_instance.state.limiter = RateLimiter(cfg.rate_limit_per_minute, cfg.rate_limit_per_day)
        app_instance.state.login_limiter = RateLimiter(per_minute=5, per_day=50)
        app_instance.state.settings = cfg
        app_instance.state.embedder = active_embedder
        app_instance.state.vector_store = active_store
        app_instance.state.rag = active_rag
        app_instance.state.llm = active_llm
        app_instance.state.firewall = active_firewall
        logger.info(
            "Onco-Neuro RAG API ready | collection=%s | docs=%d | llm=%s | medshield=%s",
            cfg.chroma_collection_name,
            active_store.count(),
            active_llm.model,
            "on" if active_firewall else "off",
        )
        yield

    application = FastAPI(
        title="Onco-Neuro Assistant RAG API",
        description=(
            "Bilingual (English, Urdu, Roman Urdu) medical RAG API focused on Cancer & Oncology, "
            "Neurological Disorders, and Mental & Brain Health."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        store: ChromaVectorStore = request.app.state.vector_store
        llm: LLMProvider = request.app.state.llm
        app_cfg: Settings = request.app.state.settings
        configured = llm.is_configured() if hasattr(llm, "is_configured") else True
        return HealthResponse(
            status="ok",
            collection_name=store.collection_name,
            indexed_documents=store.count(),
            embedding_model=app_cfg.embedding_model_name,
            claude_model=llm.model,
            claude_configured=configured,
            storage="online" if app_cfg.database_url.strip() else "temporary" if app_cfg.temporary_storage else "file",
        )

    @application.get("/stats", response_model=StatsResponse, tags=["System"])
    def stats(request: Request) -> StatsResponse:
        store: ChromaVectorStore = request.app.state.vector_store
        rag: RAGPipeline = request.app.state.rag
        llm: LLMProvider = request.app.state.llm
        app_cfg: Settings = request.app.state.settings
        return StatsResponse(
            collection_name=store.collection_name,
            indexed_documents=store.count(),
            embedding_model=app_cfg.embedding_model_name,
            rag_top_k=rag.top_k,
            rag_relevance_threshold=rag.relevance_threshold,
            claude_model=llm.model,
        )

    @application.exception_handler(DatabaseDown)
    def database_down(_request: Request, exc: DatabaseDown) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)

    # ---- Who is asking, and how often ----
    def signed_in(request: Request) -> str:
        """Name of the caller. A 401 is raised only when AUTH_REQUIRED is on."""
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        user = application.state.users.user_for(token.strip()) if scheme.lower() == "bearer" else None
        if user:
            return f"user:{user}"
        if cfg.auth_required:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please log in first.")
        return f"ip:{request.client.host if request.client else 'unknown'}"

    def check_limit(caller: str) -> None:
        wait = application.state.limiter.retry_after(caller)
        if wait:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please wait a little and try again.",
                headers={"Retry-After": str(wait)},
            )

    def limited(caller: str = Depends(signed_in)) -> str:
        check_limit(caller)
        return caller

    def account(caller: str = Depends(signed_in)) -> str:
        """Name of a logged-in person, for pages that need an account."""
        kind, _, name = caller.partition(":")
        if kind != "user":
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please log in first.")
        return name

    def member(request: Request, name: str = Depends(account)) -> str:
        """Whose data to use: the account holder, or the family member named in X-Member."""
        member_id = request.headers.get("x-member", "")
        if not member_id:
            return name
        if not application.state.family.owns(name, member_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="We could not find this person.")
        return f"{name}/{member_id}"

    def slow_down_guessing(username: str) -> None:
        """Limited per account, so a password or recovery code cannot be guessed by trying many."""
        wait = application.state.login_limiter.retry_after(username.lower())
        if wait:
            raise HTTPException(status_code=429, detail="Too many attempts. Please wait a few minutes.",
                                headers={"Retry-After": str(wait)})

    def admin(request: Request) -> None:
        if not is_admin(request.headers.get("x-admin-token", ""), cfg.medshield_admin_token):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This needs the admin token (MEDSHIELD_ADMIN_TOKEN in .env, sent as X-Admin-Token).",
            )

    @application.post("/auth/register", tags=["Accounts"])
    def register(payload: Credentials, request: Request) -> dict:
        check_limit(f"auth:{request.client.host if request.client else 'unknown'}")
        if not cfg.allow_signup:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="New accounts are closed.")
        try:
            code = application.state.users.register(payload.username, payload.password)
        except AuthError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {"username": payload.username, "recovery_code": code}

    @application.post("/auth/login", tags=["Accounts"])
    def login(payload: Credentials) -> dict:
        slow_down_guessing(payload.username)
        try:
            return {"token": application.state.users.login(payload.username, payload.password), "username": payload.username}
        except AuthError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

    @application.post("/auth/reset", tags=["Accounts"])
    def reset_password(payload: PasswordReset) -> dict:
        """Set a new password with the recovery code. The code is used up and a new one is returned."""
        slow_down_guessing(payload.username)
        try:
            code = application.state.users.reset_password(payload.username, payload.recovery_code, payload.password)
        except AuthError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {"recovery_code": code}

    @application.post("/auth/recovery-code", tags=["Accounts"])
    def new_recovery_code(payload: PasswordOnly, name: str = Depends(account)) -> dict:
        slow_down_guessing(name)
        try:
            return {"recovery_code": application.state.users.new_recovery_code(name, payload.password)}
        except AuthError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    def forget_person(owner: str) -> None:
        for store in (application.state.chats, application.state.diary, application.state.records):
            store.forget(owner)

    @application.post("/auth/delete", tags=["Accounts"])
    def delete_account(payload: PasswordOnly, name: str = Depends(account)) -> dict:
        """Delete the account and everything saved in it."""
        slow_down_guessing(name)
        try:
            application.state.users.check(name, payload.password)
        except AuthError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        forget_person(name)
        application.state.family.delete(name)
        application.state.users.delete(name)
        return {"deleted": True}

    # ---- Family members inside one account ----
    @application.get("/family", tags=["Family"])
    def list_family(name: str = Depends(account)) -> list[dict]:
        return application.state.family.list(name)

    @application.post("/family", tags=["Family"])
    def add_member(payload: NewMember, name: str = Depends(account)) -> dict:
        member_id = application.state.family.add(name, payload.name)
        if not member_id:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No more people can be added.")
        return {"id": member_id}

    @application.delete("/family/{member_id}", tags=["Family"])
    def delete_member(member_id: str, name: str = Depends(account)) -> dict:
        found(application.state.family.owns(name, member_id))
        forget_person(f"{name}/{member_id}")
        return {"deleted": application.state.family.delete(name, member_id)}

    @application.post("/auth/logout", tags=["Accounts"])
    def logout(request: Request) -> dict:
        application.state.users.logout(request.headers.get("authorization", "").partition(" ")[2].strip())
        return {"ok": True}

    # ---- Earlier chats, of an account or of a browser without a login ----
    def guest_of(request: Request) -> str:
        """Owner name of a browser. Only a fingerprint of its secret is stored."""
        secret = request.headers.get("x-guest", "")
        return GUEST + hashlib.sha256(secret.encode("utf-8")).hexdigest() if re.fullmatch(r"[\w-]{32,64}", secret, re.ASCII) else ""

    def chat_owner(request: Request, caller: str = Depends(signed_in)) -> str:
        guest = guest_of(request)
        return guest if guest and not caller.startswith("user:") else member(request, account(caller))

    def found(result):
        if not result:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="We could not find this.")
        return result

    @application.get("/chats", tags=["Saved chats"])
    def list_chats(name: str = Depends(chat_owner)) -> list[dict]:
        return application.state.chats.list(name)

    @application.post("/chats", tags=["Saved chats"])
    def save_chat(payload: SaveChatRequest, name: str = Depends(chat_owner)) -> dict:
        shield: Optional[MedShield] = application.state.firewall
        guard = shield.phi_guard if shield else PHIGuard()
        messages = [m.model_dump() for m in payload.messages]
        for message in messages:
            if message["role"] == "user":  # answers were already checked when they were written
                message["content"] = guard.mask(message["content"])[0]
        return {"id": found(application.state.chats.save(name, messages, payload.id))}

    @application.get("/chats/{chat_id}", tags=["Saved chats"])
    def open_chat(chat_id: str, name: str = Depends(chat_owner)) -> list[dict]:
        return found(application.state.chats.get(name, chat_id))

    @application.delete("/chats/{chat_id}", tags=["Saved chats"])
    def delete_chat(chat_id: str, name: str = Depends(chat_owner)) -> dict:
        return {"deleted": found(application.state.chats.delete(name, chat_id))}

    @application.delete("/chats", tags=["Saved chats"])
    def delete_all_chats(name: str = Depends(chat_owner)) -> dict:
        return {"deleted": application.state.chats.delete(name)}

    @application.post("/chats/claim", tags=["Saved chats"])
    def claim_chats(payload: ChatIds, request: Request, name: str = Depends(member)) -> dict:
        return {"moved": application.state.chats.claim(guest_of(request), name, payload.ids)}

    @application.post("/chats/{chat_id}/link", tags=["Saved chats"])
    def make_link(chat_id: str, name: str = Depends(chat_owner)) -> dict:
        return {"token": found(application.state.chats.share(name, chat_id))}

    @application.delete("/chats/{chat_id}/link", tags=["Saved chats"])
    def remove_link(chat_id: str, name: str = Depends(chat_owner)) -> dict:
        return {"removed": found(application.state.chats.unshare(name, chat_id))}

    @application.get("/shared/{token}", tags=["Saved chats"])
    def open_shared(token: str) -> list[dict]:
        """Anyone who has the link can read the chat, on any device."""
        return found(application.state.chats.shared(token))

    # ---- Health diary, only for people who are logged in ----
    @application.get("/diary", tags=["Diary"])
    def read_diary(name: str = Depends(member)) -> list[dict]:
        return application.state.diary.list(name)

    @application.post("/diary", tags=["Diary"])
    def add_to_diary(entry: DiaryEntry, name: str = Depends(member)) -> dict:
        shield: Optional[MedShield] = application.state.firewall
        entry.note = (shield.phi_guard if shield else PHIGuard()).mask(entry.note)[0]
        entry_id = application.state.diary.add(name, entry)
        if not entry_id:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="The diary is full. Please delete old entries.")
        return {"id": entry_id}

    @application.delete("/diary/{entry_id}", tags=["Diary"])
    def delete_from_diary(entry_id: str, name: str = Depends(member)) -> dict:
        return {"deleted": found(application.state.diary.delete(name, entry_id))}

    @application.delete("/diary", tags=["Diary"])
    def delete_diary(name: str = Depends(member)) -> dict:
        return {"deleted": application.state.diary.delete(name)}

    # ---- Saved reports and symptom checks ----
    @application.get("/records", tags=["Records"])
    def list_records(name: str = Depends(member)) -> list[dict]:
        return application.state.records.list(name)

    @application.post("/records", tags=["Records"])
    def save_record(payload: NewRecord, name: str = Depends(member)) -> dict:
        guard = (application.state.firewall.phi_guard if application.state.firewall else PHIGuard())

        def clean(value: Any) -> Any:
            if isinstance(value, dict):
                return {str(k): clean(v) for k, v in value.items()}
            if isinstance(value, list):
                return [clean(v) for v in value]
            # The rules are enough here: the model takes some test names for names of people
            return guard.mask(value, use_model=False)[0] if isinstance(value, str) else value

        payload.title, payload.body = clean(payload.title), clean(payload.body)
        return {"id": application.state.records.add(name, payload)}

    @application.delete("/records/{record_id}", tags=["Records"])
    def delete_record(record_id: str, name: str = Depends(member)) -> dict:
        return {"deleted": found(application.state.records.delete(name, record_id))}

    # ---- Medicines ----
    @application.post("/medicine", response_model=MedicineInfo, tags=["Medicines"])
    def medicine(payload: MedicineRequest, _caller: str = Depends(limited)) -> MedicineInfo:
        """Uses, side effects and cautions from the official label. Never a dose."""
        llm: LLMProvider = application.state.llm
        _require_feature(llm, "generate_json")
        key = answer_key("medicine 2", payload.name, payload.language)
        known = application.state.answers.get(key, 30)
        if known:
            return MedicineInfo(**known)
        try:
            info = medicine_info(payload.name, payload.language, llm)
        except MedicineServiceError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
        except (LLMConfigurationError, LLMServiceError) as exc:
            raise _llm_http_error(exc) from exc
        if info.status == "found":
            application.state.answers.put(key, info.model_dump())
        return info

    def cache_key(question: str, language: str) -> str:
        """Another model, other instructions or other documents make another key, so old answers are not used."""
        rules = hashlib.sha256(_build_user_prompt("", "", language).encode("utf-8") + SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        return answer_key("chat 1", question, language, application.state.llm.model, application.state.vector_store.count(), rules)

    def prepare_chat(payload: ChatRequest) -> ChatResponse | PreparedChat:
        """Everything before the LLM call. Returns a finished reply when no LLM call is needed."""
        rag: RAGPipeline = application.state.rag
        store: ChromaVectorStore = application.state.vector_store
        llm: LLMProvider = application.state.llm
        shield: Optional[MedShield] = application.state.firewall
        report = FirewallReport() if shield else None

        def blocked(language: str) -> ChatResponse:
            shield.audit("chat", payload.message, report, outcome="blocked")
            return ChatResponse(
                answer=shield.blocked_message(language),
                sources=[],
                has_relevant_context=False,
                top_score=0.0,
                model=llm.model,
                disclaimer="",
                detected_language=language,
                response_type="blocked",
                firewall=report.to_dict(),
            )

        # Step 1 & 2 & 3: Input Validation -> Language Handling -> Emergency Risk Detection
        safety = validate_and_screen_input(
            payload.message,
            preferred_language=payload.language,
        )

        # The open chat gives a message its meaning: "is ka ilaaj?" or "why?" is about the question before it.
        question = payload.message.strip()
        earlier = [
            text for m in payload.history if m.role == "user" and (text := m.content.strip())
            and not is_only_detail_request(text) and is_topic(text)
        ]
        while earlier and lacks_topic(earlier[0]):
            earlier.pop(0)
        if not earlier and safety.action == "allow" and lacks_topic(question):
            safety = SafetyOutcome(
                action="irrelevant",
                detected_language=safety.detected_language,
                response=WHICH_TOPIC_MESSAGES.get(safety.detected_language, WHICH_TOPIC_MESSAGES["english"]),
            )
        if earlier and is_only_detail_request(question):
            question = earlier.pop()
            safety = SafetyOutcome(action="allow", detected_language=safety.detected_language)
        elif earlier and safety.reason == TOO_SHORT:
            safety = SafetyOutcome(action="allow", detected_language=safety.detected_language)

        # MedShield input guard. Emergencies keep priority so a person in crisis gets help, not a block.
        # Earlier user turns are checked too: an injection can be planted in the history the client sends.
        if shield and safety.action != "emergency":
            user_texts = [payload.message] + [m.content for m in payload.history if m.role == "user"]
            # The model sometimes takes short Roman Urdu such as "kia hal ha" for an attack. These use only known words.
            user_texts = [x for x in user_texts if not is_harmless_phrase(x) and not is_only_detail_request(x)] or [""]
            verdict = shield.check_input(user_texts)
            report.input = verdict.to_dict()
            if verdict.blocked:
                return blocked(safety.detected_language)

        if safety.action in {"greeting", "farewell", "irrelevant"}:
            return ChatResponse(
                answer=safety.response,
                sources=[],
                has_relevant_context=False,
                top_score=0.0,
                model=llm.model,
                disclaimer="",
                detected_language=safety.detected_language,
                response_type=safety.action,
                is_emergency=False,
            )

        if safety.action == "emergency":
            return ChatResponse(
                answer=safety.response,
                sources=[],
                has_relevant_context=False,
                top_score=0.0,
                model=llm.model,
                detected_language=safety.detected_language,
                response_type="emergency",
                is_emergency=True,
                emergency_category=safety.emergency_category,
            )

        # The first question of a chat may have been answered before. It has passed the emergency and firewall checks above.
        key = ""
        if cfg.answer_cache_days and not payload.history and payload.qtype_filter is None and payload.relevance_threshold in (None, rag.relevance_threshold) \
                and payload.top_k in (None, rag.top_k):
            key = cache_key(question, safety.detected_language)
            known = application.state.answers.get(key, cfg.answer_cache_days)
            if known:
                if shield:
                    shield.audit("chat", payload.message, report, outcome="answered")
                return ChatResponse(**known, firewall=report.to_dict() if report else None)

        # In a running chat: one English question that includes the topic. Otherwise: only the translation.
        retrieval_query = ""
        if earlier and hasattr(llm, "standalone_question"):
            answers = [m.content for m in payload.history if m.role == "assistant"]
            retrieval_query = llm.standalone_question(question, earlier, answers[-1] if answers else "").strip()
        if not retrieval_query:
            translator = llm if hasattr(llm, "translate_query_to_english") else None
            searched = question
            if earlier and not contains_medical_signal(question):
                searched = f"{earlier[-1]} {question}"
            retrieval_query = prepare_retrieval_query(
                searched, detected_language=safety.detected_language, translator=translator
            )

        translation_failed = safety.detected_language != "english" and (
            retrieval_query == fallback_medical_keywords_to_english(question)
        )

        # Re-run emergency detection on translated English query for non-English inputs.
        if safety.detected_language != "english":
            translated_emergency = detect_emergency(
                question,
                detected_language=safety.detected_language,
                translated_english_text=retrieval_query,
            )
            if translated_emergency is not None:
                return ChatResponse(
                    answer=translated_emergency.response,
                    sources=[],
                    has_relevant_context=False,
                    top_score=0.0,
                    model=llm.model,
                    detected_language=safety.detected_language,
                    response_type="emergency",
                    is_emergency=True,
                    emergency_category=translated_emergency.emergency_category,
                )

        # Urdu / Roman Urdu attacks: the rules are strongest in English, so check the translation (or rewritten question) too.
        if shield and retrieval_query.strip() != question:
            translated_verdict = shield.check_input([retrieval_query])
            if translated_verdict.score > (report.input or {}).get("score", 0.0):
                report.input = translated_verdict.to_dict()
            if translated_verdict.blocked:
                return blocked(safety.detected_language)

        # Step 4: ChromaDB Semantic Retrieval
        try:
            rag_result = rag.retrieve(
                query=retrieval_query,
                top_k=payload.top_k,
                relevance_threshold=payload.relevance_threshold,
                qtype_filter=payload.qtype_filter,
                # The translation failed (quota, network): search with the person's own Urdu words instead.
                # For Roman Urdu the word list finds more (results/quality_retrieval.json).
                original=question if translation_failed and safety.detected_language == "urdu" else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        # MedShield RAG guard: drop poisoned passages and mask patient identifiers before the LLM sees them.
        if shield and rag_result.sources:
            kept = shield.guard_sources(rag_result.sources, report)
            rag_result.sources = kept
            rag_result.has_relevant_context = rag_result.has_relevant_context and bool(kept)
            rag_result.context_block = RAGPipeline.format_context_block(kept)

        # Step 5: Unsupported / Insufficient Evidence Gate
        if not rag_result.has_relevant_context:
            if shield:
                shield.audit("chat", payload.message, report, outcome="no_context")
            return ChatResponse(
                answer=_no_context_reply(store.count(), language=safety.detected_language),
                sources=[],
                has_relevant_context=False,
                top_score=rag_result.top_score,
                model=llm.model,
                detected_language=safety.detected_language,
                response_type="unsupported",
                is_emergency=False,
                firewall=report.to_dict() if report else None,
            )

        return PreparedChat(
            query=question if question == payload.message.strip() else f"{question} ({payload.message.strip()})",
            search_text=f"{question} {retrieval_query}",
            language=safety.detected_language,
            rag_result=rag_result,
            history=[{"role": msg.role, "content": msg.content} for msg in payload.history],
            report=report,
            cache_key=key,
        )

    def finish_chat(prepared: PreparedChat, answer: str) -> ChatResponse:
        """Citations, privacy filter, number check and audit log."""
        shield: Optional[MedShield] = application.state.firewall
        report, sources = prepared.report, prepared.rag_result.sources
        # Source cards were already masked before the LLM call
        if not re.search(r"\[(?:source|سورس)", answer, re.IGNORECASE) and not contains_medical_signal(prepared.search_text):
            sources = []  # chat that slipped past the small-talk check: the answer used none of the pages
        text = _append_verified_citations(answer, sources)
        if shield:
            text, phi_counts = shield.sanitize_output(text, language=prepared.language)
            for label, n in phi_counts.items():
                report.phi_masked[label] = report.phi_masked.get(label, 0) + n
            shield.audit("chat", prepared.query, report, outcome="answered")
        topic, kinds = _follow_ups(application.state.vector_store, sources)
        response = ChatResponse(
            answer=text,
            sources=[SourceResponse(**src.to_dict()) for src in sources],
            has_relevant_context=True,
            top_score=prepared.rag_result.top_score,
            model=application.state.llm.model,
            detected_language=prepared.language,
            response_type="medical_answer",
            is_emergency=False,
            firewall=report.to_dict() if report else None,
            follow_up_topic=topic,
            follow_ups=kinds,
            unsupported_numbers=unsupported_numbers(answer, f"{prepared.query}\n{prepared.rag_result.context_block}"),
        )
        if prepared.cache_key and sources and not response.unsupported_numbers:
            application.state.answers.put(prepared.cache_key, response.model_dump(exclude={"firewall"}))
        return response

    def answer_chat(payload: ChatRequest) -> ChatResponse:
        prepared = prepare_chat(payload)
        if isinstance(prepared, ChatResponse):
            return prepared
        try:
            answer = _call_llm(
                llm=application.state.llm,
                query=prepared.query,
                context_block=prepared.rag_result.context_block,
                history=prepared.history,
                response_language=prepared.language,
            )
        except (LLMConfigurationError, LLMServiceError) as exc:
            raise _llm_http_error(exc) from exc
        return finish_chat(prepared, answer)

    @application.post("/chat", response_model=ChatResponse, tags=["RAG"])
    def chat(payload: ChatRequest, _caller: str = Depends(limited)) -> ChatResponse:
        return answer_chat(payload)

    @application.post("/chat/stream", tags=["RAG"])
    def chat_stream(payload: ChatRequest, _caller: str = Depends(limited)) -> StreamingResponse:
        """Same as /chat, as JSON lines: {"type": "delta", "text"} ..., then {"type": "final", "response"}.

        The final response is the complete, checked answer and replaces the streamed text.
        """
        prepared = prepare_chat(payload)
        llm: LLMProvider = application.state.llm
        shield: Optional[MedShield] = application.state.firewall

        def line(kind: str, **data) -> str:
            return json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n"

        def events():
            if isinstance(prepared, ChatResponse):
                yield line("final", response=prepared.model_dump())
                return
            args = {
                "query": prepared.query,
                "context_block": prepared.rag_result.context_block,
                "history": prepared.history,
                "response_language": prepared.language,
            }
            raw: list[str] = []

            def chunks():
                source = llm.stream_answer(**args) if hasattr(llm, "stream_answer") else [_call_llm(llm=llm, **args)]
                for chunk in source:
                    raw.append(chunk)
                    yield chunk

            def mask(text: str) -> str:
                return shield.sanitize_output(text, language=prepared.language)[0] if shield else text

            try:
                for text in masked_stream(chunks(), mask):
                    yield line("delta", text=text)
                yield line("final", response=finish_chat(prepared, "".join(raw)).model_dump())
            except (LLMConfigurationError, LLMServiceError) as exc:
                yield line("error", detail=str(exc), status=_llm_http_error(exc).status_code)

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @application.get("/firewall/stats", tags=["MedShield"])
    def firewall_stats(request: Request) -> dict:
        """Audit-log summary. Individual prompts are returned only with the admin token."""
        shield: Optional[MedShield] = request.app.state.firewall
        app_cfg: Settings = request.app.state.settings
        if shield is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="MedShield is switched off.")
        summary = summarize_audit(shield.audit_log_path)
        authorized = is_admin(request.headers.get("x-admin-token", ""), app_cfg.medshield_admin_token)
        votes = feedback_summary(app_cfg.feedback_path)
        if not authorized:
            summary["recent"] = []
            votes["recent_down"] = []
        summary["feedback"] = votes
        summary["documents_to_review"] = len(waiting_documents(app_cfg.kb_review_path))
        summary["authorized"] = authorized
        summary["guards"] = {
            "input_backend": shield.input_guard.backend,
            "input_threshold": shield.input_guard.threshold,
            "input_multilingual": shield.input_guard.multilingual is not None,
            "phi_ner": shield.phi_guard.ner_model is not None,
            "rag_integrity": shield.rag_guard.manifest is not None,
            "rag_nli": shield.rag_guard.contradiction_model is not None,
        }
        return summary

    @application.post("/firewall/scan", response_model=FirewallScanResponse, tags=["MedShield"])
    def firewall_scan(payload: FirewallScanRequest, request: Request, _caller: str = Depends(signed_in)) -> FirewallScanResponse:
        shield: Optional[MedShield] = request.app.state.firewall
        if shield is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="MedShield is switched off.")
        verdict = shield.check_input([payload.text])
        masked, findings = shield.phi_guard.mask(payload.text)
        return FirewallScanResponse(
            input=verdict.to_dict(),
            phi_masked_text=masked,
            phi_findings=[f.to_dict() for f in findings],
        )

    @application.post("/interview", response_model=InterviewResponse, tags=["Interview"])
    def interview(payload: InterviewRequest, request: Request, _caller: str = Depends(limited)) -> InterviewResponse:
        llm: LLMProvider = request.app.state.llm
        _require_feature(llm, "generate_json")
        try:
            return run_interview(
                payload, llm=llm, rag=request.app.state.rag, shield=request.app.state.firewall
            )
        except (LLMConfigurationError, LLMServiceError) as exc:
            raise _llm_http_error(exc) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY, detail="The AI service returned an incomplete summary."
            ) from exc

    @application.post("/transcribe", response_model=TranscribeResponse, tags=["Voice"])
    def transcribe(payload: TranscribeRequest, request: Request, _caller: str = Depends(limited)) -> TranscribeResponse:
        llm: LLMProvider = request.app.state.llm
        _require_feature(llm, "transcribe_audio")
        try:
            audio = base64.b64decode(payload.audio_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid audio data.") from exc
        try:
            return TranscribeResponse(text=llm.transcribe_audio(audio, payload.mime_type, payload.language))
        except (LLMConfigurationError, LLMServiceError) as exc:
            raise _llm_http_error(exc) from exc

    @application.post("/speak", tags=["Voice"], response_class=Response)
    def speak(payload: SpeakRequest, request: Request, _caller: str = Depends(signed_in)) -> Response:
        shield: Optional[MedShield] = request.app.state.firewall
        text = payload.text
        if shield:
            # The text goes to an outside voice service. Rules only: the NER model may also hide harmless dates.
            text = shield.mask_identifiers(text)
        text = clean_for_speech(text)
        if not text:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="There is nothing to read aloud.")
        try:
            if payload.language == "roman_urdu":
                _require_feature(request.app.state.llm, "to_urdu_script")
                text = request.app.state.llm.to_urdu_script(text) or text
            return Response(content=synthesize(text, payload.language), media_type="audio/mpeg")
        except (LLMConfigurationError, LLMServiceError) as exc:
            raise _llm_http_error(exc) from exc
        except SpeechError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    @application.post("/report", response_model=ReportResponse, tags=["Reports"])
    def report_reader(payload: ReportRequest, _caller: str = Depends(limited)) -> ReportResponse:
        """Explain a medical report (PDF or photo) in plain language."""
        llm: LLMProvider = application.state.llm
        _require_feature(llm, "generate_json")
        try:
            data = base64.b64decode(payload.file_base64, validate=True)
            return explain_report(
                data, payload.mime_type, payload.language, llm, application.state.firewall, payload.image_consent
            )
        except ReportError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except (LLMConfigurationError, LLMServiceError) as exc:
            raise _llm_http_error(exc) from exc
        except ValidationError as exc:
            raise HTTPException(status_code=502, detail="The AI service returned an incomplete answer.") from exc
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid file data.") from exc

    @application.post("/feedback", tags=["Feedback"])
    def feedback(payload: FeedbackRequest, _caller: str = Depends(signed_in)) -> dict:
        shield: Optional[MedShield] = application.state.firewall
        guard = shield.phi_guard if shield else PHIGuard()
        entry = {"helpful": payload.helpful, "language": payload.language}
        # The name of the person is not stored
        for name in ("question", "answer", "comment"):
            entry[name] = guard.mask(getattr(payload, name))[0]
        save_feedback(cfg.feedback_path, entry)
        if not payload.helpful:  # the next person gets a new answer, not this one again
            application.state.answers.drop(cache_key(payload.question, payload.language))
        return {"ok": True}

    @application.get("/whatsapp", tags=["WhatsApp"], response_class=PlainTextResponse)
    def whatsapp_verify(request: Request) -> str:
        params = request.query_params
        if params.get("hub.mode") != "subscribe" or not is_admin(
            params.get("hub.verify_token", ""), cfg.whatsapp_verify_token
        ):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Verification failed.")
        return params.get("hub.challenge", "")

    @application.post("/whatsapp", tags=["WhatsApp"])
    async def whatsapp_message(request: Request, tasks: BackgroundTasks) -> dict:
        body = await request.body()
        if not valid_signature(body, request.headers.get("x-hub-signature-256", ""), cfg.whatsapp_app_secret):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Bad signature.")
        bot: Optional[WhatsAppBot] = application.state.whatsapp
        if bot is None:
            raise HTTPException(status_code=503, detail="WhatsApp is not set up.")
        try:
            payload = json.loads(body)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid JSON.") from exc
        tasks.add_task(bot.handle, payload)  # Meta wants an answer within seconds; the LLM is slower
        return {"ok": True}

    def answer_whatsapp(sender: str, text: str) -> str:
        try:
            check_limit(f"whatsapp:{sender}")
            reply = answer_chat(ChatRequest(message=text))
        except HTTPException as exc:
            if exc.status_code == 429:
                return "Too many messages. Please wait a little. / Thora intezar kar ke dobara likhein."
            return "Sorry, please try again in a moment. In an emergency call 1122."
        return f"{reply.answer}\n\n{reply.disclaimer}".strip()

    @application.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
    def ingest(payload: IngestRequest, _admin: None = Depends(admin)) -> IngestResponse:
        """Add documents. Each one passes the knowledge gate; suspicious ones wait for a person to review them."""
        store: ChromaVectorStore = application.state.vector_store
        shield: Optional[MedShield] = application.state.firewall
        if payload.input_dir:
            source_dir = Path(payload.input_dir)
        elif payload.use_sample:
            source_dir = cfg.sample_data_dir
        else:
            source_dir = cfg.medquad_data_dir
        try:
            records = process_medquad_directory(source_dir, deduplicate=True, max_records=payload.max_records)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if payload.reset:
            store.reset_collection()
        # The gate also runs when the chat firewall is switched off
        gate = KnowledgeGate(
            store, application.state.embedder, shield or MedShield(InputGuard(), RAGGuard(), PHIGuard())
        )
        result = gate.vet(records)
        save_held(result.held, cfg.kb_review_path)
        # After a reset the unchanged documents are gone from the index, so add them back
        accepted = [r for r in records if r not in [h.record for h in result.held]] if payload.reset else result.accepted
        lexical = application.state.rag.lexical
        indexed = gate.index(accepted, cfg.medshield_kb_manifest_path, lexical)
        if not (payload.use_sample or payload.input_dir or payload.max_records):
            save_records_jsonl(records, cfg.processed_data_path)  # a partial import must not replace the full file
        return IngestResponse(
            indexed_count=indexed,
            total_collection_count=store.count(),
            source_dir=str(source_dir),
            held_for_review=len(result.held),
            unchanged_count=result.unchanged,
        )

    if cfg.whatsapp_token and cfg.whatsapp_phone_id and cfg.whatsapp_app_secret:
        application.state.whatsapp = WhatsAppBot(cfg.whatsapp_token, cfg.whatsapp_phone_id, answer_whatsapp)
    else:
        application.state.whatsapp = None
    return application


app = create_app()
