"""Medicine information page: uses, side effects and cautions from the official label. Never a dose."""

from __future__ import annotations

import html
from typing import Any

import requests
import streamlit as st

from frontend.voice import post
from frontend.words import INDEX, lang, t

PARTS = (
    ("used_for", "What it is used for"), ("get_help", "Get medical help at once if you have"),
    ("tell_your_doctor", "Tell your doctor first about"), ("common_side_effects", "Common side effects"),
)


def _look_up(backend_url: str, name: str) -> None:
    state = st.session_state
    state.medicine_result = None
    try:
        with st.spinner(t("Reading the official label...")):
            state.medicine_result = post(backend_url, "/medicine", {"name": name, "language": list(INDEX)[lang()]}, timeout=90).json()
    except (requests.RequestException, ValueError):
        st.error(t("The medicine service does not answer right now. Please try again in a moment."))


def _show(info: dict[str, Any]) -> None:
    rtl = " rtl" if info["language"] == "urdu" else ""
    st.subheader(", ".join(info["ingredients"]))
    st.caption(t("Check that this is the generic name printed on your box. The same brand name can be another medicine in another country."))
    for part, title in PARTS:
        if info[part]:
            css = "urgent" if part == "get_help" else "block"
            items = "".join(f"<li>{html.escape(line)}</li>" for line in info[part])
            st.markdown(f'<div class="{css}{rtl}"><strong>{t(title)}</strong><ul>{items}</ul></div>', unsafe_allow_html=True)
    date = f" ({info['label_date']})" if info["label_date"] else ""
    st.markdown(f"[{t('Official label at the US National Library of Medicine')}{date}]({info['source_url']})")
    st.caption(t("An AI put the label into simple words, so there can be mistakes. The official label counts."))
    st.warning(t("We do not show doses. Ask your doctor or pharmacist how much to take, and never start or stop a medicine because of this page."))


def render(backend_url: str) -> None:
    state = st.session_state
    st.title(t("Medicine information"))
    st.write(t("Write the name on the box. We read the official medicine label and explain it in simple words."))
    st.markdown(f'<div class="urgent">{t("Took too much, or swelling of the face or trouble breathing after a medicine? Call 1122 now.")}</div>', unsafe_allow_html=True)
    with st.form("medicine_form", border=False):
        name = st.text_input(t("Name of the medicine, in English letters"), max_chars=60, placeholder="Panadol, Tegral, Topiramate")
        if st.form_submit_button(t("Look it up"), type="primary") and name.strip():
            _look_up(backend_url, name.strip())
    st.caption(t("Only the name of the medicine is sent, to US government health services and to an AI service. Do not write your own name here."))
    info = state.get("medicine_result")
    if not info:
        return
    if info["status"] == "found":
        _show(info)
    elif info["status"] == "choose":
        st.write(f"**{t('We do not know this name. Do you mean one of these? Compare the spelling with your box.')}**")
        for n, suggestion in enumerate(info["suggestions"]):
            if st.button(suggestion, key=f"medicine_{n}"):
                _look_up(backend_url, suggestion)
                if state.medicine_result:
                    st.rerun()
    else:
        st.info(t("We found no official label for this name. Try the generic name, in small print on the box, or ask a pharmacist."))
