"""Medical report page: upload a PDF or a photo and get a plain-language explanation."""

from __future__ import annotations

import base64
import hashlib
import html
from datetime import date

import requests
import streamlit as st

from frontend import records
from frontend.voice import listen_button, post
from frontend.words import LANGUAGES, lang, t
from src.compare import compare_reports
from src.pdf_export import build_pdf

STATUS = {"low": ("Low", "blue"), "normal": ("Normal", "gray"), "high": ("High", "red"), "unclear": ("Ask your doctor", "gray")}


def _error_text(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    if response is not None and response.status_code in (400, 401, 429):
        try:
            return str(response.json()["detail"])
        except (ValueError, KeyError):
            pass
    return t("Sorry, we could not explain this report just now. Please try again in a moment.")


def report_pdf(explanation: dict) -> bytes:
    return build_pdf("Your report explained", [
        ("Overview", [explanation["overview"]]),
        ("Please see a doctor soon", [explanation["urgent_reason"]] if explanation["urgent"] else []),
        ("Results", [
            f"{i['name']}: {i['value']}" + (f" (normal: {i['normal_range']})" if i["normal_range"] else "") + f". {i['meaning']}"
            for i in explanation["items"]
        ]),
        ("Questions for your doctor", explanation["questions_for_doctor"]),
    ])


CHANGE = {"up": ("Higher than before", "arrow_upward"), "down": ("Lower than before", "arrow_downward"),
          "same": ("No change", "equal"), "unknown": ("Cannot be compared", "help")}


def _save_form(backend_url: str, explanation: dict, language: str) -> None:
    state = st.session_state
    if not explanation["items"]:
        return
    if state.get("report_saved") == state.report_for:
        st.caption(t("This report is saved. Save another one to compare them below."))
        return
    with st.form("report_save", border=True):
        st.markdown(f"**{t('Save this report to compare it with another one')}**")
        left, right = st.columns(2)
        day = left.date_input(t("Date on the report"), value="today", max_value="today", format="DD/MM/YYYY")
        title = right.text_input(t("Name (optional)"), max_chars=60, placeholder=t("For example: blood test"))
        if st.form_submit_button(t("Save this report")):
            body = {"overview": explanation["overview"], "items": explanation["items"], "language": language}
            if records.save(backend_url, "report", day, title.strip(), body):
                state.report_saved = state.report_for
                st.rerun()
            st.error(t("This could not be saved."))
        records.where_kept()


def _show_saved(backend_url: str) -> None:
    """Earlier reports, and two of them side by side."""
    saved = records.load(backend_url, "report")
    if not saved:
        return
    st.divider()
    st.subheader(t("Compare two reports"))
    if len(saved) < 2:
        st.caption(t("You have one saved report. Save a second one to compare them."))
    else:
        ids = {r["id"]: r for r in saved}
        left, right = st.columns(2)
        old = left.selectbox(t("Old report"), list(ids), index=1, format_func=lambda i: records.label(ids[i]))
        new = right.selectbox(t("New report"), list(ids), index=0, format_func=lambda i: records.label(ids[i]))
        if old == new:
            st.caption(t("Choose two different reports."))
        else:
            _show_comparison(ids[old], ids[new])
    with st.expander(t("Saved reports")):
        records.where_kept()
        for record in saved:
            left, right = st.columns([5, 1], vertical_alignment="center")
            left.text(records.label(record))
            right.button(t("Delete"), key=f"record_{record['id']}", type="tertiary",
                         on_click=records.delete, args=(backend_url, record["id"]))


def _show_comparison(old: dict, new: dict) -> None:
    if old["day"] > new["day"]:
        old, new = new, old
    result = compare_reports(old["body"]["items"], new["body"]["items"])
    if not result["rows"]:
        st.info(t("These two reports have no test in common."))
    for row in result["rows"]:
        with st.container(border=True):
            left, right = st.columns([3, 2], vertical_alignment="center")
            left.markdown(f"**{html.escape(row['name'])}**")
            left.markdown(f'<div dir="ltr">{html.escape(row["old"])} → <strong>{html.escape(row["new"])}</strong></div>', unsafe_allow_html=True)
            word, icon = CHANGE[row["change"]]
            step = f" ({row['difference']})" if row["change"] in ("up", "down") else ""
            right.markdown(f":material/{icon}: {t(word)}{step}")
            before, after = (t(STATUS.get(row[k], STATUS["unclear"])[0]) for k in ("old_status", "new_status"))
            right.caption(f"{t('Before')}: {before}. {t('Now')}: {after}")
    for names, text in ((result["only_old"], "Only in the old report"), (result["only_new"], "Only in the new report")):
        if names:
            st.caption(f"{t(text)}: {', '.join(names)}")
    st.warning(t("Higher or lower is not the same as better or worse, and laboratories can differ. Ask your doctor what the change means."))


def render(backend_url: str) -> None:
    _show_upload(backend_url)
    _show_saved(backend_url)


def _show_upload(backend_url: str) -> None:
    state = st.session_state
    st.title(t("Understand my report"))
    st.write(t("Upload a blood test, scan report or discharge letter and we will explain it in simple words."))
    label = st.radio(t("Explain it in"), list(LANGUAGES), index=lang(), horizontal=True)
    upload = st.file_uploader(t("Report (PDF or photo, up to 8 MB)"), type=["pdf", "png", "jpg", "jpeg", "webp"])
    if upload is None:
        st.caption(t("With a PDF, names, ID numbers, phone numbers and addresses are hidden before the text is sent to Google's AI service."))
        return
    consent = True
    if upload.type != "application/pdf":
        consent = st.checkbox(
            t("I agree to send this photo to Google's AI service. We cannot hide names in a photo, so please cover them first.")
        )
    if st.button(t("Explain my report"), type="primary", disabled=not consent):
        state.pop("report_result", None)
        for key in [k for k in state if str(k).startswith("report_audio")]:
            del state[key]
        try:
            with st.spinner(t("Reading your report...")):
                state.report_result = post(backend_url, "/report", {
                    "file_base64": base64.b64encode(upload.getvalue()).decode("ascii"),
                    "mime_type": upload.type, "language": LANGUAGES[label], "image_consent": consent,
                }, timeout=120).json()
                state.report_for = hashlib.sha256(upload.getvalue()).hexdigest()
        except (requests.RequestException, ValueError) as exc:
            st.error(_error_text(exc))
            return

    result = state.get("report_result")
    if not result or state.get("report_for") != hashlib.sha256(upload.getvalue()).hexdigest():
        return
    if result["blocked_message"]:
        st.warning(result["blocked_message"])
        return
    explanation = result["explanation"]
    rtl = " rtl" if result["language"] == "urdu" else ""

    def show(text: str, css: str = "lead") -> None:
        st.markdown(f'<div class="{css}{rtl}">{html.escape(text)}</div>', unsafe_allow_html=True)

    if explanation["urgent"]:
        show(explanation["urgent_reason"] or t("Please contact a doctor today."), "urgent")
    show(explanation["overview"])
    for item in explanation["items"]:
        with st.container(border=True):
            left, right = st.columns([3, 1])
            normal = f" ({t('normal')}: {item['normal_range']})" if item["normal_range"] else ""
            left.markdown(f"**{html.escape(item['name'])}**: {html.escape(item['value'] + normal)}")
            word, colour = STATUS.get(item["status"], STATUS["unclear"])
            right.badge(t(word), color=colour)
            st.markdown(f'<div dir="auto">{html.escape(item["meaning"])}</div>', unsafe_allow_html=True)
    if explanation["questions_for_doctor"]:
        st.subheader(t("Questions for your doctor"))
        for question in explanation["questions_for_doctor"]:
            st.markdown(f'<div dir="auto">• {html.escape(question)}</div>', unsafe_allow_html=True)
    if result["masked_details"]:
        st.caption(t("{n} private details were hidden before the report was read.", n=result["masked_details"]))
    st.warning(t("This explains the report in general terms. Only your doctor can say what it means for you."))
    listen_button(backend_url, explanation["overview"], result["language"], key="report_audio")
    st.download_button(t("Download as PDF"), report_pdf(explanation), "report-explained.pdf", "application/pdf")
    _save_form(backend_url, explanation, result["language"])
