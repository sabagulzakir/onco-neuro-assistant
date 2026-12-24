"""New chat, and the list of chats in the sidebar.

Saved by the backend: for the account, or without a login for this browser, which keeps a secret name.
Only when saving is switched off are the chats kept for this visit alone. A chat can get a link that opens it on any device.
"""

from __future__ import annotations

import re
import secrets
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
import streamlit as st
import streamlit.components.v1 as components

from frontend.account import auth_headers
from frontend.words import t


def call(method: str, url: str, **kwargs) -> Any:
    """Returns the reply, or None when it did not work."""
    try:
        resp = requests.request(method, url, headers=auth_headers(), timeout=8, **kwargs)
        return resp.json() if resp.ok else None
    except (requests.RequestException, ValueError):
        return None


_browser_name = components.declare_component("browser_name", path=str(Path(__file__).parent / "browser"))


def know_browser() -> None:
    """Without a login the chats belong to this browser. It keeps the secret name; a new browser gets one proposed."""
    state = st.session_state
    if "guest_id" not in state:
        state.guest_id = secrets.token_urlsafe(32)


def remember_browser() -> None:
    state = st.session_state
    with st.container(key="browser_name"):
        known = _browser_name(proposed=state.guest_id, key="browser_name_value", default=None)
    if isinstance(known, str) and known != state.guest_id and re.fullmatch(r"[\w-]{32,64}", known, re.ASCII):
        state.guest_id = known  # it was here before: show its chats
        st.rerun()


def open_link(backend_url: str) -> None:
    """The address has ?chat=...: show that chat. New questions are saved as the reader's own copy."""
    state = st.session_state
    token = st.query_params.get("chat", "")
    if not token or state.get("opened_link") == token:
        return
    state.opened_link = token
    messages = call("GET", f"{backend_url}/shared/{token}") if re.fullmatch(r"[\w-]{20,64}", token, re.ASCII) else None
    if messages:
        new_chat(messages)
        state.link_note = "This chat was opened from a link. New questions are saved in your own copy."
    else:
        state.link_note = "This link does not work any more."


def _forget_link() -> None:
    st.session_state.pop("link_note", None)
    st.session_state.pop("opened_link", None)
    if "chat" in st.query_params:
        del st.query_params["chat"]


def link_box(backend_url: str) -> None:
    """Make a link to the open chat."""
    state = st.session_state
    chat_id = state.get("saved_chat_id")
    if not chat_id or chat_id in _visit_chats():
        return
    with st.popover(t("Link to this chat"), icon=":material/link:"):
        st.write(t("Anyone who has the link can read this whole chat on any device, also what you add later."))
        links = state.setdefault("links", {})
        if chat_id not in links:
            if st.button(t("Make the link"), type="primary", key="make_link"):
                reply = call("POST", f"{backend_url}/chats/{chat_id}/link")
                if reply:
                    links[chat_id] = reply["token"]
                    st.rerun()
                st.error(t("This could not be saved."))
            return
        here = urlsplit(st.context.url or "")
        st.code(f"{here.scheme}://{here.netloc}/?chat={links[chat_id]}", language=None, wrap_lines=True)
        if st.button(t("Switch the link off"), key="remove_link") and call("DELETE", f"{backend_url}/chats/{chat_id}/link"):
            del links[chat_id]
            st.rerun()


def new_chat(messages: list[dict[str, Any]] | None = None, saved_id: str | None = None) -> None:
    """Open an empty conversation, or an earlier one. Earlier questions of other chats are not used in it."""
    st.session_state.messages = list(messages or [])
    st.session_state.saved_chat_id = saved_id
    st.session_state.pending_prompt = None
    st.session_state.chat_id += 1  # fresh keys for the buttons under each answer


def start_new_chat() -> None:
    _forget_link()
    new_chat()
    st.session_state.go_to_chat = True  # the button is on every page


def _keeps_chats() -> bool:
    return st.session_state.get("keep_chats", True)


def _visit_chats() -> dict[str, dict[str, Any]]:
    """Chats that are not saved by the backend. They are gone when the page is closed."""
    return st.session_state.setdefault("visit_chats", {})


def save_chat(backend_url: str) -> None:
    state = st.session_state
    keep = [m for m in state.messages if not m.get("is_error") and not m.get("blocked")][-200:]
    if not any(m["role"] == "assistant" for m in keep):
        return
    if "opened_link" in state:  # from here on it is the reader's own chat
        _forget_link()
    known = state.get("saved_chat_id")
    known = None if known in _visit_chats() else known
    reply = call("POST", f"{backend_url}/chats", json={"id": known, "messages": keep}) if _keeps_chats() else None
    if reply:
        _visit_chats().pop(state.get("saved_chat_id"), None)
        state.saved_chat_id = reply["id"]
        if not state.get("auth_token"):
            state.setdefault("guest_chats", set()).add(reply["id"])
    else:
        chat_id = state.get("saved_chat_id") or f"visit{uuid.uuid4().hex[:8]}"
        title = next((m["content"] for m in keep if m["role"] == "user"), "Chat").replace("\n", " ")[:60]
        chats = _visit_chats()
        chats.pop(chat_id, None)  # the newest chat is last
        chats[chat_id] = {"id": chat_id, "title": title, "messages": keep}
        state.saved_chat_id = chat_id
        if _keeps_chats():
            st.caption(t("This chat could not be saved."))


def _open(backend_url: str, chat_id: str) -> None:
    visit = _visit_chats().get(chat_id)
    messages = visit["messages"] if visit else call("GET", f"{backend_url}/chats/{chat_id}")
    if messages:
        _forget_link()
        new_chat(messages, chat_id)
        st.session_state.go_to_chat = True


def _delete(backend_url: str, chat_id: str) -> None:
    state = st.session_state
    state.chat_to_delete = None
    if _visit_chats().pop(chat_id, None) or call("DELETE", f"{backend_url}/chats/{chat_id}"):
        state.get("guest_chats", set()).discard(chat_id)
        if state.get("saved_chat_id") == chat_id:
            _forget_link()
            new_chat()
    else:
        state.delete_failed = True


def _name(title: str) -> str:
    """The title for the list. A hidden name ("[NAME]") is not shown as a title."""
    title = re.sub(r"\s*\[[A-Z_]+\]\s*", " … ", title).strip()
    return title if re.search(r"\w", title) else t("Chat")


def _row(backend_url: str, chat: dict[str, Any], is_open: bool) -> None:
    """One chat: open it, or delete it after a second click."""
    state, chat_id = st.session_state, chat["id"]
    with st.container(key=f"row_{chat_id}", horizontal=True, vertical_alignment="center", gap=None):
        st.button(_name(chat["title"]), key=f"{'now' if is_open else 'open'}_{chat_id}", width="stretch",
                  type="secondary" if is_open else "tertiary", on_click=_open, args=(backend_url, chat_id))
        st.button("", key=f"bin_{chat_id}", type="tertiary", icon=":material/delete:", help=t("Delete this chat"),
                  on_click=lambda: state.update(chat_to_delete=chat_id))
    if state.get("chat_to_delete") == chat_id:
        with st.container(key=f"sure_{chat_id}", horizontal=True, vertical_alignment="center", gap="small"):
            st.button(t("Delete"), key=f"yes_{chat_id}", type="primary", on_click=_delete, args=(backend_url, chat_id))
            st.button(t("Cancel"), key=f"no_{chat_id}", on_click=lambda: state.update(chat_to_delete=None))


def _delete_all(backend_url: str) -> None:
    if not call("DELETE", f"{backend_url}/chats"):
        return
    _visit_chats().clear()
    new_chat()


def render_history(backend_url: str) -> None:
    """The list of chats in the sidebar, newest first. The open one is marked."""
    state = st.session_state
    logged_in = bool(state.get("auth_token"))
    chats = list(reversed(_visit_chats().values()))
    if _keeps_chats() and chats:  # could not be saved before
        for chat in reversed(chats):
            reply = call("POST", f"{backend_url}/chats", json={"id": None, "messages": chat["messages"]})
            if reply:
                del _visit_chats()[chat["id"]]
                if state.get("saved_chat_id") == chat["id"]:
                    state.saved_chat_id = reply["id"]
        chats = list(reversed(_visit_chats().values()))
    if logged_in and state.get("guest_chats"):  # started before logging in
        if call("POST", f"{backend_url}/chats/claim", json={"ids": list(state.guest_chats)}):
            state.guest_chats = set()
    saved = call("GET", f"{backend_url}/chats")
    chats += saved or []
    st.markdown(f"**{t('Your chats')}**")
    if saved is None:
        st.caption(t("Your chats cannot be loaded right now."))
    elif not chats:
        st.caption(t("Your questions will be listed here."))
    if chats:
        with st.container(key="chat_list", height=420 if len(chats) > 10 else "content", border=False):
            for chat in chats:
                _row(backend_url, chat, chat["id"] == state.get("saved_chat_id"))
    if state.pop("delete_failed", False):
        st.warning(t("This chat could not be deleted. Please try again."))
    if _keeps_chats() and state.get("storage") == "temporary":
        st.caption(t("Chats are kept only until the server restarts. Save important ones as PDF."))
    elif not logged_in:
        st.caption(t("Chats are saved for this browser, for 90 days. On a shared computer, delete them when you are done.")
                   if _keeps_chats() else t("Your chats disappear when you close this page."))
    with st.expander(t("Chat settings")):
        # Streamlit forgets a checkbox when another page is opened, so the choice is kept separately
        state.keep_box = state.get("keep_chats", True)
        st.checkbox(t("Save my chats"), key="keep_box", on_change=lambda: state.update(keep_chats=state.keep_box),
                    help=t("Names and phone numbers in your questions are hidden before saving."))
        if st.checkbox(t("I want to delete all my chats"), key="sure_delete"):
            st.button(t("Delete all"), use_container_width=True, on_click=_delete_all, args=(backend_url,))
