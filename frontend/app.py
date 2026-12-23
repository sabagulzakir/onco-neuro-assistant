"""Streamlit chatbot UI for Onco-Neuro Assistant (bilingual English, Urdu, Roman Urdu)."""

from __future__ import annotations

import html
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterator

import requests
import streamlit as st

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:  # `streamlit run` only adds this file's own folder
    sys.path.insert(0, ROOT)

from frontend import (  # noqa: E402
    brain_map, diary, history, interview, medicine, medshield_dashboard, nearby, phone, reminder, report, theme, visit,
)
from frontend.account import auth_headers, render_account  # noqa: E402
from frontend.voice import listen_button, voice_input  # noqa: E402
from frontend.words import FOLLOW_UPS, INDEX, LANGUAGES, MORE_DETAIL, SAMPLE_QUESTIONS, lang, t  # noqa: E402
from src.language import wants_detail  # noqa: E402
from src.pdf_export import build_pdf  # noqa: E402

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

DEFAULT_TOP_K = 5
DEFAULT_RELEVANCE_THRESHOLD = 0.64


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
        return t("Sorry, something went wrong on our side. Please try again in a moment.")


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
        st.caption(t("Thank you for telling us."))
    except requests.RequestException:
        msg["rated"] = False


_CITATION = re.compile(r"\s*\[((?:Source|سورس)\s*\d[^\]]*)\]", re.IGNORECASE)
_SMALL = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def readable(content: str, sources: list[dict[str, Any]]) -> str:
    """Answer text for the screen: [Source 2] becomes a small linked number.

    The list of sources at the end is left out, because the page shows it separately.
    """
    if sources:
        content = re.split(r"\n+\**Sources:?\**:?\s*\n", content)[0]

    def link(match: re.Match) -> str:
        out = []
        for number in dict.fromkeys(re.findall(r"\d+", match.group(1))):
            url = str(sources[int(number) - 1].get("url") or "") if 0 < int(number) <= len(sources) else ""
            small = number.translate(_SMALL)
            out.append(f"[{small}]({url})" if url.startswith("http") and ")" not in url else small)
        return "\u2009" + "\u2009".join(out)

    return _CITATION.sub(link, content)


def render_assistant_message(msg: dict[str, Any], key: str = "message") -> None:
    """One answer, with the red emergency style, Urdu direction and its sources."""
    content = msg.get("content", "")
    urdu = msg.get("detected_language", "english") == "urdu"

    if msg.get("is_emergency"):
        safe_html = html.escape(content).replace("**", "")
        st.markdown(f'<div class="urgent{" rtl" if urdu else ""}">{safe_html}</div>', unsafe_allow_html=True)
    else:
        with st.container(key=f"urdu_{key}" if urdu else f"text_{key}"):
            st.markdown(readable(content, msg.get("sources") or []))

    note = medshield_note(msg.get("firewall"))
    if note:
        st.caption(note)

    if msg.get("unsupported_numbers"):
        st.warning(
            t("Please check these numbers with a doctor, we could not find them in the sources:")
            + " " + ", ".join(msg["unsupported_numbers"][:8])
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
    return "MedShield: " + "; ".join(parts) if parts else ""


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render expandable source citation cards with title, source name, URL, and snippet."""
    if not sources:
        return

    with st.expander(f"{t('Sources')} ({len(sources)})", expanded=False):
        rows = []
        for idx, src in enumerate(sources, start=1):
            org = html.escape(str(src.get("source") or "MedQuAD"))
            title = html.escape(str(src.get("title") or src.get("focus") or "Health information"))
            url = str(src.get("url") or "").strip()
            if url.startswith("http"):
                title = f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{title}</a>'
            rows.append(f'<div class="src" dir="ltr">{idx}. {title}<br><span>{org}</span></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = 0


def chat_pdf(messages: list[dict[str, Any]]) -> bytes:
    """The open chat as a PDF to keep or to show a doctor."""
    sections, question = [], ""
    for msg in messages:
        if msg["role"] == "user":
            question = msg["content"]
        elif not msg.get("is_error"):
            text = msg["content"].replace("**", "").replace("*", "").replace("#", "")
            sections.append((question, [line.strip().lstrip("- ") for line in text.split("\n")]))
    return build_pdf("Onco-Neuro Assistant: chat", sections)


def ask(question: str) -> None:
    st.session_state.pending_prompt = question


def render_welcome(brain_page=None, shortcuts=()) -> None:
    left, right = st.columns([13, 8], gap="medium", vertical_alignment="center")
    with left:
        st.title(t("What would you like to know?"))
        st.markdown(f'<p class="lead">{t("Answers come from WHO, NHS, MedlinePlus and NIH pages, with a link to each one. Write or speak in English, Urdu or Roman Urdu.")}</p>',
                    unsafe_allow_html=True)
        st.markdown(f"**{t('People often ask')}**")
        with st.container(key="rows_samples"):
            for n, question in enumerate(SAMPLE_QUESTIONS[lang()]):
                st.button(question, key=f"sample_{n}", type="tertiary", on_click=ask, args=(question,), width="stretch")
    with right, st.container(key="brain_picture"):
        st.markdown(brain_map.picture(), unsafe_allow_html=True)
        if brain_page:
            st.page_link(brain_page, label=t("Explore the brain"), icon=":material/arrow_forward:")
    if shortcuts:
        with st.container(key="shortcuts"):
            for column, target in zip(st.columns(len(shortcuts)), shortcuts):
                column.page_link(target, width="stretch")


def render_follow_ups(msg: dict[str, Any], key: str) -> None:
    """Questions the knowledge base can also answer about the same topic."""
    topic, kinds = msg.get("follow_up_topic"), [k for k in msg.get("follow_ups") or [] if k in FOLLOW_UPS]
    if not msg.get("sources"):
        return
    i = INDEX.get(msg.get("detected_language", "english"), 0)
    asked = next((m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"), "")
    if not topic:
        kinds = []
    if wants_detail(asked) and not kinds:
        return
    st.markdown(f"**{t('You could also ask')}**")
    with st.container(key=f"rows_{key}"):
        if not wants_detail(asked):
            st.button(MORE_DETAIL[i], key=f"{key}_detail", type="tertiary", on_click=ask, args=(MORE_DETAIL[i],), width="stretch")
        for kind in kinds:
            question = FOLLOW_UPS[kind][i].format(x=topic)
            st.button(question, key=f"{key}_{kind}", type="tertiary", on_click=ask, args=(question,), width="stretch")


def render_chat_page(selected_language: str, brain_page=None, shortcuts=()) -> None:
    """Question and answer page."""
    def show_assistant(msg: dict[str, Any], index: int, autoplay: bool = False) -> None:
        key = f"{st.session_state.chat_id}_{index}"
        render_assistant_message(msg, key)
        if not msg.get("is_error"):
            listen_button(BACKEND_URL, msg["content"], msg.get("detected_language", "english"), key=f"chat_{key}", autoplay=autoplay)
            if msg.get("sources"):
                asked = next((m["content"] for m in reversed(st.session_state.messages[:index]) if m["role"] == "user"), "")
                feedback_buttons(asked, msg, key=f"vote_{key}")

    waiting = st.session_state.pending_prompt
    welcome = st.empty()
    if not st.session_state.messages and not waiting:
        with welcome.container():
            render_welcome(brain_page, shortcuts)

    if st.session_state.messages or waiting:
        # On a phone the sidebar is closed, so the button is here too
        with st.container(key="new_chat_top", horizontal=True, horizontal_alignment="right"):
            st.button(t("New chat"), icon=":material/edit_square:", key="new_chat_page", type="tertiary", on_click=history.start_new_chat)

    if st.session_state.get("link_note"):
        st.info(t(st.session_state.link_note))

    for index, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                show_assistant(msg, index)
            else:
                st.markdown(msg["content"])

    new_messages = st.container()
    spoken = voice_input(BACKEND_URL, selected_language, key="chat_voice")
    typed = st.chat_input(t("Type your question here..."), max_chars=2000)
    prompt = spoken or typed or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if prompt:
        welcome.empty()
        # Error notices and blocked exchanges are for the reader, not part of the conversation
        history_payload = [
            {"role": m["role"], "content": m["content"][:8000]}
            for m in st.session_state.messages
            if not m.get("is_error") and not m.get("blocked")
        ]
        st.session_state.messages.append({"role": "user", "content": prompt})
        with new_messages:
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                live = st.container(key=f"{'urdu' if lang() == 1 else 'text'}_live").empty()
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
                    with st.spinner(t("Looking that up...")):
                        for event in stream_chat_request(BACKEND_URL, payload):
                            if event["type"] == "final":
                                result = event["response"]
                            else:
                                text += event["text"]
                                live.markdown(readable(text, []))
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
                        "follow_up_topic": result.get("follow_up_topic", ""),
                        "follow_ups": result.get("follow_ups", []),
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
                history.save_chat(BACKEND_URL)

    last = st.session_state.messages[-1] if st.session_state.messages else {}
    if last.get("role") == "assistant" and not last.get("is_error"):
        with new_messages:
            render_follow_ups(last, key=f"next_{st.session_state.chat_id}_{len(st.session_state.messages)}")
            messages = list(st.session_state.messages)
            st.download_button(t("Save chat as PDF"), lambda: chat_pdf(messages), "chat.pdf", "application/pdf",
                               icon=":material/download:", key="chat_pdf")
            history.link_box(BACKEND_URL)
    st.caption(t("Written by AI from the sources shown. General information, not medical advice. "
                 "See a doctor for diagnosis or treatment."))


def main() -> None:
    st.set_page_config(page_title="Onco-Neuro Assistant", page_icon=str(phone.ICON), layout="wide",
                       initial_sidebar_state="auto")
    state = st.session_state
    init_session_state()
    history.know_browser()
    history.open_link(BACKEND_URL)
    theme.apply(urdu=lang() == 1, large_text=state.get("large_text", False))
    # English on the page means: answer in whatever language the person writes
    language = "auto" if lang() == 0 else list(INDEX)[lang()]

    def page(render, title: str, icon: str, path: str = "", **kw):
        return st.Page(render, title=t(title), icon=f":material/{icon}:", url_path=path, **kw)

    def chat() -> None:
        render_chat_page(language, brain_page, shortcuts)

    def symptom_check() -> None:
        interview.render(BACKEND_URL, language, render_sources)

    def my_report() -> None:
        report.render(BACKEND_URL)

    def medicines() -> None:
        medicine.render(BACKEND_URL)

    def doctor_visit() -> None:
        visit.render(BACKEND_URL)

    def my_diary() -> None:
        diary.render(BACKEND_URL)

    def brain() -> None:
        brain_map.render(language, chat_page)

    def safety_log() -> None:
        medshield_dashboard.render(BACKEND_URL)

    chat_page = page(chat, "Ask a question", "chat", default=True)
    brain_page = page(brain, "Explore the brain", "neurology", "brain")
    check_page = page(symptom_check, "Symptom check", "stethoscope", "symptom-check")
    report_page = page(my_report, "Understand my report", "lab_research", "report")
    medicine_page = page(medicines, "Medicine information", "medication", "medicine")
    visit_page = page(doctor_visit, "Prepare for a doctor visit", "assignment", "doctor-visit")
    shortcuts = (check_page, report_page, medicine_page, visit_page)
    current = st.navigation(
        {
            t("Get help"): [
                chat_page,
                check_page,
                report_page,
                medicine_page,
                page(nearby.render, "Find care nearby", "location_on", "nearby"),
            ],
            t("Keep track"): [
                page(my_diary, "Health diary", "edit_calendar", "diary"),
                visit_page,
                page(reminder.render, "Medicine reminder", "alarm", "reminder"),
            ],
            t("Learn"): [brain_page, page(safety_log, "Safety log", "shield", "medshield")],
        },
        position="top",  # the side is for the chats
    )

    if state.pop("go_to_chat", False) and current != chat_page:
        st.switch_page(chat_page)

    with st.sidebar:
        st.button(t("New chat"), icon=":material/edit_square:", key="new_chat", type="primary", use_container_width=True, on_click=history.start_new_chat)
        chat_list = st.container(key="chats_box")
        health = fetch_backend_health(BACKEND_URL)
        if health is None:
            st.warning(t("The assistant is starting up. Please wait a minute and refresh the page."))
        state.storage = (health or {}).get("storage", "file")
        render_account(BACKEND_URL)
        names = {code: name for name, code in LANGUAGES.items()}
        st.segmented_control("Language · زبان", list(names), format_func=names.get, key="ui_language", required=True,
                             default=None if "ui_language" in state else "english")
        st.toggle(t("Larger text"), key="large_text")
        phone.render()
        history.remember_browser()

    current.run()
    with chat_list:  # after the page, so that a new chat is listed as soon as it has an answer
        history.render_history(BACKEND_URL)


if __name__ == "__main__":
    main()
