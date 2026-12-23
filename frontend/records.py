"""Saved reports and symptom checks. Logged in: kept by the backend. Otherwise: only until the page is closed."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Any

import streamlit as st

from frontend.history import call
from frontend.words import t


def _visit() -> list[dict[str, Any]]:
    return st.session_state.setdefault("visit_records", [])


def save(backend_url: str, kind: str, day: date, title: str, body: dict[str, Any]) -> bool:
    record = {"kind": kind, "day": day.isoformat(), "title": title[:80], "body": body}
    if st.session_state.get("auth_token"):
        return bool(call("POST", f"{backend_url}/records", json=record))
    _visit().append({"id": f"visit{uuid.uuid4().hex[:8]}", **record})
    return True


def load(backend_url: str, kind: str) -> list[dict[str, Any]]:
    """Newest first."""
    if st.session_state.get("auth_token"):
        for record in list(_visit()):  # kept before logging in
            if call("POST", f"{backend_url}/records", json={k: record[k] for k in ("kind", "day", "title", "body")}):
                _visit().remove(record)
        saved = call("GET", f"{backend_url}/records")
        if saved is None:
            st.caption(t("Your saved reports cannot be loaded right now."))
        records = saved or []
    else:
        records = sorted(reversed(_visit()), key=lambda r: r["day"], reverse=True)
    return [r for r in records if r["kind"] == kind]


def delete(backend_url: str, record_id: str) -> None:
    before = len(_visit())
    st.session_state.visit_records = [r for r in _visit() if r["id"] != record_id]
    if len(_visit()) == before:
        call("DELETE", f"{backend_url}/records/{record_id}")


def label(record: dict[str, Any]) -> str:
    return f"{date.fromisoformat(record['day']):%d/%m/%Y}" + (f" · {record['title']}" if record["title"] else "")


def where_kept() -> None:
    if not st.session_state.get("auth_token"):
        st.caption(t("Without an account this is kept only until you close the page."))
