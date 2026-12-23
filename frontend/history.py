"""New chat, and the list of chats in the sidebar.

Logged in: saved by the backend. Not logged in: kept for this visit only.
"""

from __future__ import annotations

import uuid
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
    """Open an empty conversation, or an earlier one. Earlier questions of other chats are not used in it."""
    st.session_state.messages = list(messages or [])
    st.session_state.saved_chat_id = saved_id
    st.session_state.pending_prompt = None
    st.session_state.chat_id += 1  # fresh keys for the buttons under each answer


def start_new_chat() -> None:
    new_chat()
    st.session_state.go_to_chat = True  # the button is on every page


def _keeps_chats() -> bool:
    return bool(st.session_state.get("auth_token")) and st.session_state.get("keep_chats", True)


def _visit_chats() -> dict[str, dict[str, Any]]:
    """Chats of this visit, for people who are not logged in. They are gone when the page is closed."""
    return st.session_state.setdefault("visit_chats", {})


def save_chat(backend_url: str) -> None:
    state = st.session_state
    keep = [m for m in state.messages if not m.get("is_error") and not m.get("blocked")][-200:]
    if not any(m["role"] == "assistant" for m in keep):
        return
    if not _keeps_chats():
        chat_id = state.get("saved_chat_id") or f"visit{uuid.uuid4().hex[:8]}"
        title = next((m["content"] for m in keep if m["role"] == "user"), "Chat").replace("\n", " ")[:60]
        chats = _visit_chats()
        chats.pop(chat_id, None)  # the newest chat is last
        chats[chat_id] = {"id": chat_id, "title": title, "messages": keep}
        state.saved_chat_id = chat_id
        return
    known = state.get("saved_chat_id")
    known = None if known in _visit_chats() else known
    reply = call("POST", f"{backend_url}/chats", json={"id": known, "messages": keep})
    if reply:
        _visit_chats().pop(state.get("saved_chat_id"), None)
        state.saved_chat_id = reply["id"]
    else:
        st.caption(t("This chat could not be saved."))


def _open(backend_url: str, chat_id: str) -> None:
    visit = _visit_chats().get(chat_id)
    messages = visit["messages"] if visit else call("GET", f"{backend_url}/chats/{chat_id}")
    if messages:
        new_chat(messages, chat_id)
        st.session_state.go_to_chat = True


def _delete_open(backend_url: str) -> None:
    chat_id = st.session_state.get("saved_chat_id")
    if _visit_chats().pop(chat_id, None) or call("DELETE", f"{backend_url}/chats/{chat_id}"):
        new_chat()


def _delete_all(backend_url: str) -> None:
    if st.session_state.get("auth_token") and not call("DELETE", f"{backend_url}/chats"):
        return
    _visit_chats().clear()
    new_chat()


def render_history(backend_url: str) -> None:
    """The list of chats in the sidebar, newest first. The open one is marked."""
    state = st.session_state
    logged_in = bool(state.get("auth_token"))
    chats = list(reversed(_visit_chats().values()))
    if logged_in:
        if _keeps_chats() and chats:  # started before logging in
            for chat in reversed(chats):
                reply = call("POST", f"{backend_url}/chats", json={"id": None, "messages": chat["messages"]})
                if reply:
                    del _visit_chats()[chat["id"]]
                    if state.get("saved_chat_id") == chat["id"]:
                        state.saved_chat_id = reply["id"]
            chats = list(reversed(_visit_chats().values()))
        saved = call("GET", f"{backend_url}/chats")
        if saved is None:
            st.caption(t("Your chats cannot be loaded right now."))
        chats += saved or []
    if chats:
        st.markdown(f"**{t('Your chats')}**")
        with st.container(key="chat_list", height=300 if len(chats) > 7 else "content", border=False):
            for chat in chats:
                is_open = chat["id"] == state.get("saved_chat_id")
                st.button(chat["title"], key=f"{'now' if is_open else 'open'}_{chat['id']}", use_container_width=True,
                          type="secondary" if is_open else "tertiary", on_click=_open, args=(backend_url, chat["id"]))
    if not logged_in:
        st.caption(t("Your chats disappear when you close this page. Log in to keep them.") if chats
                   else t("Log in to keep your chats and read them later."))
    if not logged_in and not chats:
        return
    with st.expander(t("Chat settings")):
        if logged_in:
            # Streamlit forgets a checkbox when another page is opened, so the choice is kept separately
            state.keep_box = state.get("keep_chats", True)
            st.checkbox(t("Save my chats"), key="keep_box", on_change=lambda: state.update(keep_chats=state.keep_box),
                        help=t("Names and phone numbers in your questions are hidden before saving."))
        if any(chat["id"] == state.get("saved_chat_id") for chat in chats):
            st.button(t("Delete the open chat"), use_container_width=True, on_click=_delete_open, args=(backend_url,))
        if st.checkbox(t("I want to delete all my chats"), key="sure_delete"):
            st.button(t("Delete all"), use_container_width=True, on_click=_delete_all, args=(backend_url,))
