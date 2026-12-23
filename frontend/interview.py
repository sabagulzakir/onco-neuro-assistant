"""Symptom check page: the assistant asks the questions, then prepares a summary for the doctor."""

from __future__ import annotations

import html
from datetime import date
from typing import Any, Callable

import requests
import streamlit as st

from frontend import records
from frontend.voice import listen_button, post, voice_input
from frontend.words import INDEX as LANG_INDEX
from frontend.words import t
from src.pdf_export import build_pdf

MAX_QUESTIONS = 8  # keep in step with src/interview.py

# Every text is (English, Urdu, Roman Urdu)
LABELS = {
    "urgency_heading": ("How soon to see a doctor", "ڈاکٹر کو کب دکھائیں", "Doctor ko kab dikhayein"),
    "told_us": ("What you told us", "آپ نے ہمیں کیا بتایا", "Aap ne hamein kya bataya"),
    "causes": (
        "Things to ask your doctor about",
        "ڈاکٹر سے ان کے بارے میں پوچھیں",
        "Doctor se in ke baare mein poochein",
    ),
    "no_causes": (
        "We did not find a good match in our sources. A doctor can look into this properly.",
        "ہمیں اپنے ذرائع میں کوئی واضح مماثلت نہیں ملی۔ ڈاکٹر صحیح طرح جانچ سکتا ہے۔",
        "Hamein apne sources mein koi wazeh match nahi mila. Doctor sahi tarah jaanch sakta hai.",
    ),
    "who": ("Who to see", "کس ڈاکٹر سے ملیں", "Kis doctor se milein"),
    "questions": ("Questions for your doctor", "ڈاکٹر سے پوچھنے والے سوالات", "Doctor se poochne wale sawalat"),
    "emergency": ("Get help now", "فوراً مدد حاصل کریں", "Fauran madad hasil karein"),
    "soon": (
        "See a doctor in the next few days",
        "اگلے چند دنوں میں ڈاکٹر سے ملیں",
        "Agle chand dinon mein doctor se milein",
    ),
    "routine": ("Book a routine visit", "معمول کے مطابق ڈاکٹر سے ملیں", "Mamool ke mutabiq doctor se milein"),
    "not_diagnosis": (
        "This is not a diagnosis. It is a summary to help you talk to a doctor. If you get worse, do not wait.",
        "یہ تشخیص نہیں ہے۔ یہ خلاصہ ڈاکٹر سے بات کرنے میں مدد کے لیے ہے۔ طبیعت بگڑے تو انتظار نہ کریں۔",
        "Yeh tashkhees nahi hai. Yeh khulasa doctor se baat karne mein madad ke liye hai. "
        "Tabiyat bigre to intezar na karein.",
    ),
}
SEX_OPTIONS = {"Female": "female", "Male": "male", "Prefer not to say": "unspecified"}


def summary_text(summary: dict[str, Any], i: int) -> str:
    """Plain-text version of the summary, for reading aloud and for the download."""
    causes = [f"- {c['name']}: {c['why']}" for c in summary["possible_causes"]] or [LABELS["no_causes"][i]]
    return "\n".join(
        [
            LABELS[summary["urgency"]][i],
            summary["urgency_reason"],
            "",
            LABELS["told_us"][i],
            *(f"- {point}" for point in summary["told_us"]),
            "",
            LABELS["causes"][i],
            *causes,
            "",
            LABELS["who"][i],
            summary["who_to_see"],
            "",
            LABELS["questions"][i],
            *(f"- {question}" for question in summary["questions_for_doctor"]),
            "",
            LABELS["not_diagnosis"][i],
        ]
    )


def download_text(step: dict[str, Any], data: dict[str, Any], turns: list[dict[str, Any]], i: int) -> str:
    """Summary plus the patient's own answers and the references, for the doctor."""
    return "\n".join(
        [
            f"Age: {data['age']}   Sex: {data['sex']}",
            f"Main problem: {data['complaint']}",
            "",
            summary_text(step["summary"], i),
            "",
            "Questions and answers",
            *(f"{n}. {t['question']}\n   {t['answer']}" for n, t in enumerate(turns, 1)),
            "",
            "References",
            *(f"{n}. {s['source']}: {s['title']} {s['url']}" for n, s in enumerate(step["sources"], 1)),
        ]
    )


def summary_pdf(step: dict[str, Any], data: dict[str, Any], turns: list[dict[str, Any]], i: int) -> bytes:
    """The same summary as a printable PDF. Headings are in the language of the interview."""
    summary = step["summary"]
    return build_pdf("Symptom summary", [
        ("Patient", [f"Age: {data['age']}   Sex: {data['sex']}", data["complaint"]]),
        (LABELS["urgency_heading"][i], [step["emergency_message"] or LABELS[summary["urgency"]][i], summary["urgency_reason"]]),
        (LABELS["told_us"][i], summary["told_us"]),
        (LABELS["causes"][i], [f"{c['name']} {c['sources']}: {c['why']}" for c in summary["possible_causes"]]
         or [LABELS["no_causes"][i]]),
        (LABELS["who"][i], [summary["who_to_see"]]),
        (LABELS["questions"][i], summary["questions_for_doctor"]),
        ("Questions and answers", [f"{t['question']} {t['answer']}" for t in turns]),
        ("References", [f"{n}. {s['source']}: {s['title']} {s['url']}" for n, s in enumerate(step["sources"], 1)]),
        ("Please note", [LABELS["not_diagnosis"][i]]),
    ])


def _reset() -> None:
    for key in [k for k in st.session_state if str(k).startswith("iv_")]:
        del st.session_state[key]


def _advance(backend_url: str, language: str) -> None:
    """Get the next step. If that fails, the answers stay saved so the person can retry."""
    state = st.session_state
    payload = {
        **state.iv_data,
        "turns": state.iv_turns,
        "language": language,
        "finish": state.get("iv_finish", False),
    }
    try:
        with st.spinner(t("One moment...")):
            state.iv_step = post(backend_url, "/interview", payload, timeout=180).json()
    except (requests.RequestException, ValueError):
        state.iv_step = {"type": "error"}
    st.rerun()


def _render_start(backend_url: str, language: str) -> None:
    state = st.session_state
    st.write(t("Tell us what is bothering you. We will ask up to eight short questions, "
               "then write a summary you can show to a doctor."))
    warning = t("If someone has a drooping face, weakness on one side, trouble speaking or breathing, "
                "or a seizure that will not stop, call 1122 or your local emergency number now.")
    st.markdown(f'<div class="urgent">{warning}</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    age = col1.number_input(t("Age"), min_value=0, max_value=120, value=None, step=1, key="iv_age")
    sex = col2.selectbox(t("Sex"), list(SEX_OPTIONS), index=None, format_func=t, placeholder=t("Choose"), key="iv_sex")

    spoken = voice_input(backend_url, language, key="iv_start_voice", send_label="Use this")
    if spoken:
        state.iv_complaint = spoken
    complaint = st.text_area(
        t("What is the main problem?"),
        placeholder=t("For example: I have had headaches every morning for two weeks"),
        max_chars=2000,
        key="iv_complaint",
    ).strip()
    st.caption(t("Your answers are sent to an AI service (Groq or Google) to write the questions. Please leave out names."))

    if st.button(t("Start"), type="primary"):
        if age is None or sex is None or not complaint:
            st.warning(t("Please fill in the age, sex and main problem first."))
            return
        state.iv_data = {
            "age": int(age),
            "sex": SEX_OPTIONS[sex],
            "complaint": complaint,
            "complaint_not_current": False,
        }
        state.iv_turns = []
        _advance(backend_url, language)


def _render_summary(step: dict[str, Any], backend_url: str, render_sources: Callable) -> None:
    state = st.session_state
    i = LANG_INDEX.get(step["language"], 0)
    summary = step["summary"]
    rtl = " rtl" if i == 1 else ""

    def card(title: str, body: str) -> None:
        st.markdown(
            f'<div class="block{rtl}"><strong>{html.escape(title)}</strong>{body}</div>',
            unsafe_allow_html=True,
        )

    def bullets(items: list[str]) -> str:
        return "<ul>" + "".join(f"<li>{html.escape(item)}</li>" for item in items) + "</ul>"

    if step["emergency_message"]:
        message = html.escape(step["emergency_message"])
        st.markdown(f'<div class="urgent{rtl}">{message}</div>', unsafe_allow_html=True)
    else:
        card(LABELS[summary["urgency"]][i], f"<p>{html.escape(summary['urgency_reason'])}</p>")
    card(LABELS["told_us"][i], bullets(summary["told_us"]))
    causes = "".join(
        f"<p><strong>{html.escape(c['name'])}</strong> [{', '.join(map(str, c['sources']))}]<br>"
        f"{html.escape(c['why'])}</p>"
        for c in summary["possible_causes"]
    )
    card(LABELS["causes"][i], causes or f"<p>{LABELS['no_causes'][i]}</p>")
    card(LABELS["who"][i], f"<p>{html.escape(summary['who_to_see'])}</p>")
    card(LABELS["questions"][i], bullets(summary["questions_for_doctor"]))
    render_sources(step["sources"])
    st.warning(LABELS["not_diagnosis"][i])

    listen_button(backend_url, summary_text(summary, i), step["language"], key="iv_summary")
    st.download_button(
        t("Download as PDF for your doctor"),
        data=summary_pdf(step, state.iv_data, state.iv_turns, i),
        file_name="symptom-summary.pdf",
        mime="application/pdf",
        type="primary",
    )
    if state.get("iv_saved"):
        st.caption(t("Saved. You can add it on the page “Prepare for a doctor visit”."))
    elif st.button(t("Keep this summary for the doctor visit")):
        if records.save(backend_url, "symptoms", date.today(), state.iv_data["complaint"], {"summary": summary, "data": state.iv_data}):
            state.iv_saved = True
            st.rerun()
        st.error(t("This could not be saved."))
    st.download_button(
        t("Download as text"),
        data=download_text(step, state.iv_data, state.iv_turns, i).encode("utf-8-sig"),
        file_name="symptom-summary.txt",
        mime="text/plain",
    )


def _render_emergency(step: dict[str, Any], backend_url: str, language: str) -> None:
    state = st.session_state
    rtl = " rtl" if step["language"] == "urdu" else ""
    message = step["emergency_message"]
    st.markdown(f'<div class="urgent{rtl}">{html.escape(message)}</div>', unsafe_allow_html=True)
    listen_button(backend_url, message, step["language"], key=f"iv_emergency_{len(state.iv_turns)}")
    st.write(t("Only continue if this is not happening now."))
    if st.button(t("It is not happening now, continue")):
        if state.iv_turns:
            state.iv_turns[-1]["not_current"] = True
        else:
            state.iv_data["complaint_not_current"] = True
        _advance(backend_url, language)


def _render_question(step: dict[str, Any], backend_url: str, language: str) -> None:
    state = st.session_state
    n = len(state.iv_turns)
    st.progress((n + 1) / MAX_QUESTIONS, text=t("Question {n} of up to {all}", n=n + 1, all=MAX_QUESTIONS))
    listen_button(backend_url, step["question"], step["language"], key=f"iv_question_{n}")

    answer = None
    for k, option in enumerate(step["options"]):
        if st.button(option, key=f"iv_option_{n}_{k}", use_container_width=True):
            answer = option
    answer = voice_input(backend_url, language, key=f"iv_voice_{n}") or answer
    answer = st.chat_input(t("Or type your own answer..."), max_chars=2000, key=f"iv_typed_{n}") or answer
    if answer and answer.strip():
        state.iv_turns.append({"question": step["question"], "answer": answer.strip(), "not_current": False})
        _advance(backend_url, language)

    if n >= 2 and st.button(t("Skip to the summary")):
        state.iv_finish = True
        _advance(backend_url, language)


def render(backend_url: str, language: str, render_sources: Callable) -> None:
    """Render the symptom check page."""
    state = st.session_state
    st.title(t("Symptom check"))

    if "iv_step" not in state:
        _render_start(backend_url, language)
        return

    st.sidebar.button(t("Start over"), on_click=_reset, use_container_width=True)

    def bubble(role: str, text: str) -> None:
        with st.chat_message(role):
            st.markdown(f'<div dir="auto">{html.escape(text)}</div>', unsafe_allow_html=True)

    step = state.iv_step
    # Fold the conversation away at the end so the summary is the first thing on screen
    with st.expander(t("Your answers")) if step["type"] == "summary" else st.container():
        bubble("user", state.iv_data["complaint"])
        for turn in state.iv_turns:
            bubble("assistant", turn["question"])
            bubble("user", turn["answer"])

    if step["type"] == "question":
        bubble("assistant", step["question"])
        _render_question(step, backend_url, language)
    elif step["type"] == "emergency":
        _render_emergency(step, backend_url, language)
    elif step["type"] == "blocked":
        st.warning(step["blocked_message"])
        st.button(t("Start again"), type="primary", on_click=_reset)
    elif step["type"] == "summary":
        _render_summary(step, backend_url, render_sources)
    else:
        st.error(t("Sorry, we could not continue just now. Your answers are saved."))
        if st.button(t("Try again"), type="primary"):
            _advance(backend_url, language)
