"""Sidebar list of earlier chats, for people who are logged in."""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

from frontend.account import auth_headers
from frontend.words import t


def call(method: str, url: str, **kwargs) -> Any:
    """Returns the reply, or None when it did not work."""
    try:
        resp = requests.request(method, url, headers=auth_headers(), timeout=8, **kwargs)
        return resp.json() if resp.ok else None
    except (requests.RequestException, ValueError):
        return None


def new_chat(messages: list[dict[str, Any]] | None = None, saved_id: str | None = None) -> None:
    st.session_state.messages = messages or []
    st.session_state.saved_chat_id = saved_id
    st.session_state.pending_prompt = None
    st.session_state.chat_id += 1  # fresh keys for the buttons under each answer


def save_chat(backend_url: str) -> None:
    state = st.session_state
    if not state.get("auth_token") or not state.get("keep_chats", True):
        return
    keep = [m for m in state.messages if not m.get("is_error") and not m.get("blocked")][-200:]
    if not any(m["role"] == "assistant" for m in keep):
        return
    reply = call("POST", f"{backend_url}/chats", json={"id": state.get("saved_chat_id"), "messages": keep})
    if reply:
        state.saved_chat_id = reply["id"]
    else:
        st.caption(t("This chat could not be saved."))


def render_history(backend_url: str) -> None:
    state = st.session_state
    if not state.get("auth_token"):
        st.caption(t("Log in to keep your chats and read them later."))
        return
    with st.expander(t("My earlier chats")):
        # Streamlit forgets a checkbox when another page is opened, so the choice is kept separately
        state.keep_box = state.get("keep_chats", True)
        st.checkbox(t("Save my chats"), key="keep_box", on_change=lambda: state.update(keep_chats=state.keep_box),
                    help=t("Names and phone numbers in your questions are hidden before saving."))
        chats = call("GET", f"{backend_url}/chats")
        if chats is None:
            st.caption(t("Your chats cannot be loaded right now."))
            return
        if not chats:
            st.caption(t("Nothing saved yet."))
            return
        for chat in chats:
            if st.button(chat["title"], key=f"open_{chat['id']}", use_container_width=True,
                         disabled=chat["id"] == state.get("saved_chat_id")):
                messages = call("GET", f"{backend_url}/chats/{chat['id']}")
                if messages:
                    new_chat(messages, chat["id"])
                    st.rerun()
        current = state.get("saved_chat_id")
        if current and st.button(t("Delete the open chat"), use_container_width=True):
            if call("DELETE", f"{backend_url}/chats/{current}"):
                new_chat()
                st.rerun()
        sure = st.checkbox(t("I want to delete all my chats"), key="sure_delete")
        if sure and st.button(t("Delete all"), use_container_width=True):
            if call("DELETE", f"{backend_url}/chats"):
                new_chat()
                st.rerun()
