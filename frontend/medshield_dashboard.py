"""MedShield dashboard page: what the AI firewall blocked, removed and masked."""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

from frontend.words import t

_OUTCOME_LABELS = {
    "answered": "Answered",
    "blocked": "Blocked prompts",
    "no_context": "No safe sources",
}


def fetch_stats(backend_url: str, token: str = "") -> dict[str, Any] | None:
    headers = {"x-admin-token": token} if token else {}
    try:
        resp = requests.get(f"{backend_url}/firewall/stats", headers=headers, timeout=10)
    except requests.RequestException:
        return None
    return resp.json() if resp.ok else None


def _pretty(name: str) -> str:
    return name.replace("_", " ").capitalize()


def render(backend_url: str) -> None:
    st.title(t("Safety log"))
    st.caption("What the MedShield firewall blocked, removed or hid in recent conversations. Messages in this log are stored with private details masked.")

    token = st.sidebar.text_input("Admin token", type="password", help="Needed to see individual prompts.")
    stats = fetch_stats(backend_url, token)
    if stats is None:
        st.warning("MedShield statistics are not available. Is the backend running with MedShield switched on?")
        return

    guards = stats.get("guards", {})
    st.markdown(
        " · ".join([
            f"Input guard: **{guards.get('input_backend', '?')}**",
            f"Urdu classifier: **{'on' if guards.get('input_multilingual') else 'off'}**",
            f"PHI model: **{'on' if guards.get('phi_ner') else 'rules only'}**",
            f"KB integrity: **{'on' if guards.get('rag_integrity') else 'off'}**",
            f"Contradiction check: **{'on' if guards.get('rag_nli') else 'off'}**",
        ])
    )

    outcomes = stats.get("outcomes", {})
    dropped = sum(stats.get("dropped_flags", {}).values())
    masked = sum(stats.get("phi_labels", {}).values())
    cols = st.columns(4)
    cols[0].metric("Requests checked", stats.get("total", 0))
    cols[1].metric("Prompts blocked", outcomes.get("blocked", 0))
    cols[2].metric("Sources removed", dropped)
    cols[3].metric("Private details hidden", masked)

    votes = stats.get("feedback") or {}
    cols = st.columns(4)
    cols[0].metric("Helpful answers", votes.get("up", 0))
    cols[1].metric("Not helpful", votes.get("down", 0))
    cols[2].metric("Documents waiting for review", stats.get("documents_to_review", 0))
    if votes.get("recent_down"):
        with st.expander("Answers people did not find helpful"):
            st.dataframe(votes["recent_down"], hide_index=True, width="stretch")

    if not stats.get("total"):
        st.info("No conversations have been logged yet.")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("Why prompts were blocked")
        cats = stats.get("input_categories", {})
        if cats:
            st.bar_chart({_pretty(k): v for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}, horizontal=True)
        else:
            st.write("Nothing blocked yet.")
    with right:
        st.subheader("Private details hidden")
        phi = stats.get("phi_labels", {})
        if phi:
            st.bar_chart(dict(sorted(phi.items(), key=lambda kv: -kv[1])), horizontal=True)
        else:
            st.write("No private details found in answers yet.")

    flags = stats.get("dropped_flags", {})
    if flags:
        st.subheader("Why sources were removed")
        st.bar_chart({_pretty(k): v for k, v in sorted(flags.items(), key=lambda kv: -kv[1])}, horizontal=True)

    per_day = stats.get("per_day", {})
    if len(per_day) > 1:
        st.subheader("Requests per day")
        st.line_chart(per_day)

    st.subheader("Recent firewall events")
    if not stats.get("authorized"):
        st.write("Enter the admin token in the sidebar to see individual events.")
        return
    rows = []
    for event in stats.get("recent", []):
        rows.append({
            "Time (UTC)": (event.get("ts") or "").replace("T", " ")[:19],
            "Outcome": _OUTCOME_LABELS.get(event.get("outcome"), event.get("outcome")),
            "Reason": ", ".join(_pretty(c) for c in (event.get("input") or {}).get("categories", [])),
            "Sources removed": len(event.get("dropped_passages") or []),
            "Details hidden": sum((event.get("phi_masked") or {}).values()),
            "Prompt (masked)": event.get("prompt", ""),
        })
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.write("No blocked or filtered requests yet.")
