"""Health diary page: write down symptoms, see them on a chart, and take a PDF to the doctor."""

from __future__ import annotations

import html
from collections import Counter
from datetime import date, datetime
from typing import Any

import altair as alt
import streamlit as st

from frontend.history import call
from frontend.words import t
from src.pdf_export import build_pdf

NAMES = {
    "headache": "Headache", "seizure": "Seizure", "low_mood": "Low mood", "anxiety": "Anxiety", "tremor": "Tremor",
    "dizziness": "Dizziness", "nausea": "Nausea or vomiting", "pain": "Pain", "tiredness": "Tiredness",
    "sleep": "Poor sleep", "other": "Something else",
}


def diary_pdf(entries: list[dict[str, Any]]) -> bytes:
    """Counts first, then every entry. In English, because it is for the doctor's file."""
    counts = Counter(e["symptom"] for e in entries)
    totals = []
    for symptom, n in counts.most_common():
        levels = [e["severity"] for e in entries if e["symptom"] == symptom]
        totals.append(f"{NAMES[symptom]}: {n} time{'s' if n > 1 else ''}, average level {sum(levels) / n:.1f}, worst {max(levels)} of 10")
    lines = [
        f"{e['day']} {e['at']}  {NAMES[e['symptom']]}, {e['severity']} of 10"
        + (f", {e['minutes']} minutes" if e["minutes"] is not None else "") + (f". {e['note']}" if e["note"] else "")
        for e in entries
    ]
    return build_pdf("Health diary", [
        ("Period", [f"{entries[-1]['day']} to {entries[0]['day']}, as written down by the patient"]),
        ("Summary", totals),
        ("Entries", lines),
    ])


def _add_form(backend_url: str) -> None:
    with st.form("diary_form", clear_on_submit=True, border=True):
        symptom = st.selectbox(t("What happened?"), list(NAMES), format_func=lambda s: t(NAMES[s]))
        left, right = st.columns(2)
        day = left.date_input(t("Day"), value="today", max_value="today", format="DD/MM/YYYY")
        at = right.time_input(t("Time"), value=datetime.now().time().replace(second=0, microsecond=0), step=300)
        severity = st.slider(t("How bad was it? 1 is mild, 10 is the worst"), 1, 10, 5)
        left, right = st.columns(2)
        minutes = left.number_input(t("How many minutes did it last? (optional)"), min_value=0, max_value=1440, value=None, step=5)
        note = right.text_input(t("Note (optional)"), max_chars=300, placeholder=t("For example: after a bad night's sleep"))
        if st.form_submit_button(t("Add to my diary"), type="primary"):
            saved = call("POST", f"{backend_url}/diary", json={
                "day": day.isoformat(), "at": at.strftime("%H:%M") if at else None, "symptom": symptom,
                "severity": severity, "minutes": minutes, "note": note,
            })
            if not saved:
                st.error(t("This could not be saved."))


def render(backend_url: str) -> None:
    st.title(t("Health diary"))
    st.write(t("Write down each time a symptom happens. A doctor can see much more from dates and numbers than from memory."))
    st.caption(t("The diary only records. It does not judge your health. A seizure longer than 5 minutes, or thoughts of "
                 "harming yourself, need help now: call 1122."))
    if not st.session_state.get("auth_token"):
        st.info(t("Log in from the menu to keep a diary. Only you can open it."))
        return

    _add_form(backend_url)
    entries = call("GET", f"{backend_url}/diary")
    if entries is None:
        st.error(t("The diary cannot be reached right now."))
        return
    if not entries:
        st.caption(t("Your diary is empty. Add the first entry above."))
        return

    present = [s for s in NAMES if any(e["symptom"] == s for e in entries)]
    choice = st.selectbox(t("Show"), ["", *present], format_func=lambda s: t(NAMES[s]) if s else t("Everything"))
    shown = [e for e in entries if not choice or e["symptom"] == choice]

    st.subheader(t("Worst level each day"))
    worst: dict[tuple[str, str], int] = {}
    for e in shown:
        key = (e["day"], t(NAMES[e["symptom"]]))
        worst[key] = max(worst.get(key, 0), e["severity"])
    points = alt.Data(values=[{"day": d, "level": v, "symptom": s} for (d, s), v in worst.items()])
    st.altair_chart(
        alt.Chart(points, height=260).mark_circle(size=90, opacity=0.9).encode(
            x=alt.X("yearmonthdate(day):T", title=None, axis=alt.Axis(format="%d/%m", grid=False), scale=alt.Scale(padding=14)),
            y=alt.Y("level:Q", title=None, scale=alt.Scale(domain=[0, 10.6], nice=False), axis=alt.Axis(values=[0, 2, 4, 6, 8, 10])),
            color=alt.Color("symptom:N", title=None, legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("yearmonthdate(day):T", format="%d/%m/%Y", title="-"), "symptom:N", "level:Q"],
        ),
        width="stretch",
    )

    st.subheader(f"{t('Entries')} ({len(shown)})")
    for e in shown[:30]:
        left, right = st.columns([6, 1], vertical_alignment="center")
        when = f"{date.fromisoformat(e['day']):%d/%m/%Y} {e['at']}"
        length = f", {e['minutes']} {t('minutes')}" if e["minutes"] is not None else ""
        note = f"<br>{html.escape(e['note'])}" if e["note"] else ""
        left.markdown(f'<div class="src"><b>{t(NAMES[e["symptom"]])}, {e["severity"]}/10</b>{length}<br>'
                      f"<span>{when}{note}</span></div>", unsafe_allow_html=True)
        if right.button(t("Delete"), key=f"diary_{e['id']}", type="tertiary"):
            call("DELETE", f"{backend_url}/diary/{e['id']}")
            st.rerun()

    st.download_button(t("Download as PDF for your doctor"), lambda: diary_pdf(shown), "health-diary.pdf", "application/pdf",
                       type="primary", icon=":material/download:")
    if st.checkbox(t("I want to delete my whole diary")) and st.button(t("Delete all")):
        call("DELETE", f"{backend_url}/diary")
        st.rerun()
