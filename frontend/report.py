"""Medical report page: upload a PDF or a photo and get a plain-language explanation."""

from __future__ import annotations

import base64
import hashlib
import html

import requests
import streamlit as st

from frontend.voice import listen_button, post
from frontend.words import LANGUAGES, lang, t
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


def render(backend_url: str) -> None:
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
