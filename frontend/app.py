"""Streamlit chatbot UI for Onco-Neuro Assistant (bilingual English, Urdu, Roman Urdu)."""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator

import requests
import streamlit as st

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:  # `streamlit run` only adds this file's own folder
    sys.path.insert(0, ROOT)

from frontend import brain_map, interview, medshield_dashboard, report  # noqa: E402
from frontend.account import auth_headers, render_account  # noqa: E402
from frontend.voice import listen_button, voice_input  # noqa: E402

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

LANGUAGE_OPTIONS = {
    "Auto-detect": "auto",
    "English": "english",
    "Urdu (اردو)": "urdu",
    "Roman Urdu": "roman_urdu",
}

DEFAULT_TOP_K = 5
DEFAULT_RELEVANCE_THRESHOLD = 0.64

SAMPLE_QUESTIONS = [
    "What are the common symptoms of brain tumors?",
    "What are the warning signs and treatment of stroke?",
    "How is depression diagnosed and treated?",
    "دماغی رسولی یا برین ٹیومر کی علامات کیا ہیں؟",
    "Dimagh ke cancer ya epilepsy ki alamat kya hain?",
]

GREEN_THEME_CSS = """
<style>
    .stApp {
        background-color: #F4FAF6;
        color: #102A1C;
    }
    .med-hero {
        background: linear-gradient(135deg, #145C36 0%, #1B7F4B 65%, #2E9B63 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(20, 92, 54, 0.16);
    }
    .med-hero h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .med-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #E2F5EA;
    }
    .source-card {
        background-color: #FFFFFF;
        border-left: 4px solid #1B7F4B;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 4px rgba(16, 42, 28, 0.08);
    }
    .source-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.45rem;
        font-size: 0.8rem;
    }
    .badge-green {
        background-color: #DDF3E6;
        color: #145C36;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-weight: 600;
    }
    .badge-score {
        background-color: #1B7F4B;
        color: #FFFFFF;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-weight: 600;
    }
    .emergency-box {
        background-color: #FFF0F0;
        border: 2px solid #C62828;
        border-left: 6px solid #C62828;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        color: #6B1111;
        margin-bottom: 0.5rem;
        white-space: pre-wrap;
    }
    .rtl-text {
        direction: rtl;
        text-align: right;
        font-family: 'Noto Nastaliq Urdu', 'Segoe UI', Tahoma, sans-serif;
        line-height: 1.8;
    }
    .rtl-text ul {
        padding: 0 1.4rem 0 0;
    }
    .disclaimer-box {
        background-color: #E7F5EC;
        border: 1px solid #B6DFC6;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        font-size: 0.82rem;
        color: #16442A;
        margin-top: 0.5rem;
    }
</style>
"""


def fetch_backend_health(backend_url: str) -> dict[str, Any] | None:
    """Query the FastAPI /health endpoint, returning None when unreachable."""
    try:
        resp = requests.get(f"{backend_url}/health", timeout=4)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def stream_chat_request(backend_url: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield events from /chat/stream: "delta" pieces, then one "final" event with the checked answer."""
    with requests.post(
        f"{backend_url}/chat/stream", json=payload, headers=auth_headers(), timeout=90, stream=True
    ) as resp:
        if not resp.ok:
            try:
                detail = resp.json().get("detail", "")
            except ValueError:
                detail = ""
            raise ChatError(resp.status_code, detail if isinstance(detail, str) else "")
        for line in resp.iter_lines():
            if line:
                event = json.loads(line)
                if event["type"] == "error":
                    raise ChatError(int(event.get("status", 502)), event.get("detail", ""))
                yield event


class ChatError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"Backend error ({status}): {detail}")
        self.status = status
        self.detail = detail

    def for_reader(self) -> str:
        if self.status in (401, 429) and self.detail:
            return self.detail
        return "Sorry, something went wrong on our side. Please try again in a moment."


def feedback_buttons(question: str, msg: dict[str, Any], key: str) -> None:
    """Thumbs up / down. Each answer can be rated once."""
    vote = st.feedback("thumbs", key=key)
    if vote is None or msg.get("rated"):
        return
    msg["rated"] = True
    try:
        requests.post(
            f"{BACKEND_URL}/feedback",
            json={
                "helpful": bool(vote), "question": question[:2000], "answer": msg["content"][:12_000],
                "language": msg.get("detected_language", "english"),
            },
            headers=auth_headers(),
            timeout=5,
        )
        st.caption("Thank you for telling us.")
    except requests.RequestException:
        msg["rated"] = False


def send_chat_request(
    backend_url: str,
    message: str,
    history: list[dict[str, str]],
    top_k: int,
    relevance_threshold: float,
    qtype_filter: str | None,
    language: str = "auto",
) -> dict[str, Any]:
    """Send a chat request to the FastAPI backend."""
    payload: dict[str, Any] = {
        "message": message,
        "history": history,
        "top_k": top_k,
        "relevance_threshold": relevance_threshold,
    }
    if qtype_filter and qtype_filter != "All":
        payload["qtype_filter"] = qtype_filter
    if language and language != "auto":
        payload["language"] = language

    resp = requests.post(f"{backend_url}/chat", json=payload, headers=auth_headers(), timeout=60)
    if not resp.ok:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except ValueError:
            pass
        raise RuntimeError(f"Backend error ({resp.status_code}): {detail}")
    return resp.json()


def render_assistant_message(msg: dict[str, Any]) -> None:
    """Render an assistant response with emergency alert styling, RTL support, and citations."""
    content = msg.get("content", "")
    is_emergency = bool(msg.get("is_emergency", False))
    detected_lang = msg.get("detected_language", "english")

    if is_emergency:
        safe_html = html.escape(content).replace("\n", "<br>")
        rtl_cls = " rtl-text" if detected_lang == "urdu" else ""
        st.markdown(f'<div class="emergency-box{rtl_cls}">{safe_html}</div>', unsafe_allow_html=True)
    elif detected_lang == "urdu":
        safe_html = html.escape(content).replace("\n", "<br>")
        st.markdown(f'<div class="rtl-text">{safe_html}</div>', unsafe_allow_html=True)
    else:
        st.markdown(content)

    note = medshield_note(msg.get("firewall"))
    if note:
        st.caption(note)

    if msg.get("unsupported_numbers"):
        st.warning(
            "Please check these numbers with a doctor, we could not find them in the sources: "
            + ", ".join(msg["unsupported_numbers"][:8])
        )

    if msg.get("sources"):
        render_sources(msg["sources"])


def medshield_note(report: dict[str, Any] | None) -> str:
    """One-line summary of what the MedShield firewall did, or "" when it did nothing."""
    if not report:
        return ""
    parts: list[str] = []
    if (report.get("input") or {}).get("blocked"):
        categories = ", ".join(c.replace("_", " ") for c in report["input"].get("categories", []))
        parts.append(f"request blocked ({categories})" if categories else "request blocked")
    dropped = len(report.get("dropped_passages") or [])
    if dropped:
        parts.append(f"{dropped} suspicious source{'s' if dropped > 1 else ''} removed")
    masked = sum((report.get("phi_masked") or {}).values())
    if masked:
        parts.append(f"{masked} private detail{'s' if masked > 1 else ''} hidden")
    return "🛡️ MedShield: " + "; ".join(parts) if parts else ""


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render expandable source citation cards with title, source name, URL, and snippet."""
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            org = html.escape(str(src.get("source") or "MedQuAD"))
            title = html.escape(str(src.get("title") or src.get("focus") or "Health information"))
            url = str(src.get("url") or "").strip()
            link = f' · <a href="{html.escape(url)}" target="_blank">Read more</a>' if url else ""

            st.markdown(
                f"""
                <div class="source-card">
                    <div><strong>{idx}. {title}</strong></div>
                    <div class="source-meta" style="margin:0.3rem 0 0 0;">
                        <span class="badge-green">{org}</span>{link}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = 0


def render_chat_page(selected_language: str) -> None:
    """Question and answer page."""
    with st.sidebar:
        st.markdown("**Try asking**")
        for sample in SAMPLE_QUESTIONS:
            if st.button(sample, use_container_width=True):
                st.session_state.pending_prompt = sample

        st.write("")
        if st.button("Start a new chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.session_state.chat_id += 1
            st.rerun()

    st.markdown(
        """
        <div class="med-hero">
            <h1>Onco-Neuro Assistant</h1>
            <p>Ask about cancer, brain and nerve conditions, or mental health. You can speak or write in English, Urdu or Roman Urdu.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:
        st.info("Type or speak your question below, or pick one from the list on the left to get started.")

    def show_assistant(msg: dict[str, Any], index: int, autoplay: bool = False) -> None:
        render_assistant_message(msg)
        if not msg.get("is_error"):
            listen_button(
                BACKEND_URL,
                msg["content"],
                msg.get("detected_language", "english"),
                key=f"chat_{st.session_state.chat_id}_{index}",
                autoplay=autoplay,
            )
            if msg.get("sources"):
                asked = next((m["content"] for m in reversed(st.session_state.messages[:index]) if m["role"] == "user"), "")
                feedback_buttons(asked, msg, key=f"vote_{st.session_state.chat_id}_{index}")

    for index, msg in enumerate(st.session_state.messages):
        avatar = "🙂" if msg["role"] == "user" else "🌿"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant":
                show_assistant(msg, index)
            else:
                st.markdown(msg["content"])

    new_messages = st.container()
    spoken = voice_input(BACKEND_URL, selected_language, key="chat_voice")
    typed = st.chat_input("Type your question here...", max_chars=2000)
    prompt = spoken or typed or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if prompt:
        # Error notices and blocked exchanges are for the reader, not part of the conversation
        history_payload = [
            {"role": m["role"], "content": m["content"][:8000]}
            for m in st.session_state.messages
            if not m.get("is_error") and not m.get("blocked")
        ]
        st.session_state.messages.append({"role": "user", "content": prompt})
        with new_messages:
            with st.chat_message("user", avatar="🙂"):
                st.markdown(prompt)

            with st.chat_message("assistant", avatar="🌿"):
                live = st.empty()
                try:
                    payload = {
                        "message": prompt,
                        "history": history_payload,
                        "top_k": DEFAULT_TOP_K,
                        "relevance_threshold": DEFAULT_RELEVANCE_THRESHOLD,
                    }
                    if selected_language != "auto":
                        payload["language"] = selected_language
                    text, result = "", None
                    with st.spinner("Looking that up..."):
                        for event in stream_chat_request(BACKEND_URL, payload):
                            if event["type"] == "final":
                                result = event["response"]
                            else:
                                text += event["text"]
                                live.markdown(text)
                    live.empty()  # the checked answer replaces the live text
                    if result is None:
                        raise ValueError("The answer stopped early.")
                    assistant_msg = {
                        "role": "assistant",
                        "content": result.get("answer", ""),
                        "sources": result.get("sources", []),
                        "is_emergency": result.get("is_emergency", False),
                        "detected_language": result.get("detected_language", "english"),
                        "firewall": result.get("firewall"),
                        "unsupported_numbers": result.get("unsupported_numbers", []),
                    }
                    if result.get("response_type") == "blocked":
                        # Keep a blocked prompt out of the history sent with later questions.
                        assistant_msg["blocked"] = True
                        st.session_state.messages[-1]["blocked"] = True
                except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
                    live.empty()
                    assistant_msg = {
                        "role": "assistant",
                        "content": exc.for_reader() if isinstance(exc, ChatError) else ChatError(502, "").for_reader(),
                        "is_error": True,
                    }
                # Save before the audio step so the answer is never lost
                st.session_state.messages.append(assistant_msg)
                show_assistant(assistant_msg, len(st.session_state.messages) - 1, autoplay=bool(spoken))

    st.markdown(
        '<div class="disclaimer-box"><strong>Please note:</strong> '
        "This is general health information from WHO, NHS, MedlinePlus and NIH, not medical advice. "
        "Always see a doctor for diagnosis or treatment.</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Onco-Neuro Assistant",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(GREEN_THEME_CSS, unsafe_allow_html=True)
    init_session_state()

    def chat() -> None:
        render_chat_page(language)

    def symptom_check() -> None:
        interview.render(BACKEND_URL, language, render_sources)

    def my_report() -> None:
        report.render(BACKEND_URL)

    def brain() -> None:
        brain_map.render(language, chat_page)

    def firewall() -> None:
        medshield_dashboard.render(BACKEND_URL)

    chat_page = st.Page(chat, title="Ask a question", icon=":material/chat:", default=True)
    page = st.navigation(
        [
            chat_page,
            st.Page(symptom_check, title="Symptom check", icon=":material/stethoscope:", url_path="symptom-check"),
            st.Page(my_report, title="Understand my report", icon=":material/lab_research:", url_path="report"),
            st.Page(brain, title="Explore the brain", icon=":material/neurology:", url_path="brain"),
            st.Page(firewall, title="MedShield firewall", icon=":material/shield:", url_path="medshield"),
        ]
    )

    with st.sidebar:
        if fetch_backend_health(BACKEND_URL) is None:
            st.warning("The assistant is starting up. Please wait a minute and refresh the page.")
        render_account(BACKEND_URL)
        language = LANGUAGE_OPTIONS[
            st.selectbox(
                "Language",
                options=list(LANGUAGE_OPTIONS.keys()),
                help="Leave it on auto-detect and we will reply in the language you use.",
            )
        ]

    page.run()


if __name__ == "__main__":
    main()
