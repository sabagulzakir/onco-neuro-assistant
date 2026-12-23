"""One page for the doctor: the diary, the symptom check, reports, medicines and questions together."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from typing import Any

import streamlit as st

from frontend import records
from frontend.diary import NAMES
from frontend.history import call
from frontend.words import t
from src.compare import compare_reports
from src.pdf_export import build_pdf


def _lines(text: str) -> list[str]:
    return [line.strip(" -•\t") for line in text.splitlines() if line.strip()]


def _cut(text: str, size: int = 170) -> str:
    return text if len(text) <= size else text[:size].rsplit(" ", 1)[0] + "..."


def diary_lines(entries: list[dict[str, Any]]) -> list[str]:
    out = []
    for symptom, n in Counter(e["symptom"] for e in entries).most_common(5):
        same = [e for e in entries if e["symptom"] == symptom]
        levels = [e["severity"] for e in same]
        days = f"{same[-1]['day']} to {same[0]['day']}" if same[-1]["day"] != same[0]["day"] else same[0]["day"]
        out.append(f"{NAMES[symptom]}: {n} time{'s' if n > 1 else ''} ({days}), average {sum(levels) / n:.1f}, worst {max(levels)} of 10")
    notes = [f"{e['day']}: {_cut(e['note'], 90)}" for e in entries if e["note"]][:3]
    return out + notes


def _first(lines: list[str], most: int) -> list[str]:
    left = len(lines) - most
    return lines if left <= 0 else [*lines[:most], f"and {left} more, please see the report itself"]


def report_lines(chosen: list[dict[str, Any]]) -> list[str]:
    """The results outside the normal range of the newest report, and what changed since the one before."""
    if not chosen:
        return []
    chosen = sorted(chosen, key=lambda r: r["day"])
    newest = chosen[-1]["body"]["items"]
    name = f"{chosen[-1]['day']} {chosen[-1]['title']}".strip()
    marked = [f"{name}: {i['name']} {i['value']} ({i['status']}"
           + (f", normal {i['normal_range']})" if i["normal_range"] else ")") for i in newest if i["status"] in ("low", "high")]
    out = _first(marked, 8)
    if not out:
        out = [f"{name}: no result marked low or high"]
    if len(chosen) > 1:
        rows = [r for r in compare_reports(chosen[-2]["body"]["items"], newest)["rows"] if r["change"] in ("up", "down")]
        out += _first([f"Since {chosen[-2]['day']}: {r['name']} {r['old']} to {r['new']}" for r in rows], 5)
    return out


def visit_pdf(reason: str, medicines: str, allergies: str, questions: str, diary: list[dict[str, Any]],
              symptoms: dict[str, Any] | None, reports: list[dict[str, Any]], person: str = "") -> bytes:
    """Headings are in English because the page is for the doctor's file.

    What the person typed is never shortened, so a very long list can need a second page.
    """
    summary = (symptoms or {}).get("summary") or {}
    data = (symptoms or {}).get("data") or {}
    about = [f"Age {data['age']}, sex: {data['sex']}", _cut(data["complaint"])] if data else []
    return build_pdf(f"For the doctor{': ' + person if person else ''}", [
        ("Reason for the visit", _lines(reason)),
        ("Medicines now", _lines(medicines)),
        ("Allergies", _lines(allergies)),
        ("Symptom check", about + [_cut(x, 140) for x in summary.get("told_us", [])[:6]]),
        ("Health diary", diary_lines(diary)),
        ("Lab reports", report_lines(reports)),
        ("My questions", _lines(questions) + [_cut(x, 140) for x in summary.get("questions_for_doctor", [])[:4]]),
        ("Please note", ["Written down by the patient with the help of an app. Results were read by a computer; please check the original report."]),
    ], compact=True)


def render(backend_url: str) -> None:
    state = st.session_state
    st.title(t("Prepare for a doctor visit"))
    st.write(t("A visit is short. Put everything important on one page and show it to the doctor."))

    left, right = st.columns(2)
    reason = left.text_area(t("Why are you going?"), key="visit_reason", max_chars=600, height=110,
                            placeholder=t("For example: headaches are getting more frequent"))
    questions = right.text_area(t("What do you want to ask? One per line"), key="visit_questions", max_chars=800, height=110)
    medicines = left.text_area(t("Medicines you take, one per line, as on the box"), key="visit_medicines", max_chars=800, height=110)
    allergies = right.text_area(t("Allergies"), key="visit_allergies", max_chars=300, height=110)

    st.subheader(t("Add from this app"))
    diary: list[dict[str, Any]] = []
    if state.get("auth_token"):
        days = st.selectbox(t("Health diary"), [30, 90, 365, 0], format_func=lambda d: t("Leave out") if not d else t("Last {n} days", n=d))
        entries = call("GET", f"{backend_url}/diary") or []
        since = (date.today() - timedelta(days=days)).isoformat()
        diary = [e for e in entries if days and e["day"] >= since]
        st.caption(f"{t('Entries')}: {len(diary)}")
    else:
        st.caption(t("Log in to add your health diary."))

    checks = records.load(backend_url, "symptoms")
    if state.get("iv_step", {}).get("type") == "summary" and not state.get("iv_saved"):
        checks.insert(0, {"id": "now", "day": date.today().isoformat(), "title": state.iv_data["complaint"][:80],
                          "body": {"summary": state.iv_step["summary"], "data": state.iv_data}})
    symptoms = None
    if checks:
        picked = st.selectbox(t("Symptom check"), [*checks, None], format_func=lambda c: records.label(c) if c else t("Leave out"))
        symptoms = picked["body"] if picked else None
    else:
        st.caption(t("Do the symptom check first if you want its summary here."))

    reports = records.load(backend_url, "report")
    chosen: list[dict[str, Any]] = []
    if reports:
        ids = {r["id"]: r for r in reports}
        chosen = [ids[i] for i in st.multiselect(t("Reports (up to two)"), list(ids), default=list(ids)[:2], max_selections=2,
                                                 format_func=lambda i: records.label(ids[i]))]
    else:
        st.caption(t("Reports you save on the page “Understand my report” can be added here."))

    st.download_button(
        t("Download the page for your doctor"),
        lambda: visit_pdf(reason, medicines, allergies, questions, diary, symptoms, chosen, state.get("member_name", "")),
        "doctor-visit.pdf", "application/pdf", type="primary", icon=":material/download:",
        disabled=not any([reason.strip(), questions.strip(), medicines.strip(), diary, symptoms, chosen]),
    )
    st.caption(t("The headings are in English for the doctor. What you write here is not saved."))
