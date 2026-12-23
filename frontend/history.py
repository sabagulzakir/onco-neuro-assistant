"""New chat, and the list of chats in the sidebar.

Saved by the backend: for the account, or without a login for this browser, which keeps a secret name in a cookie.
Only when saving is switched off are the chats kept for this visit alone. A chat can get a link that opens it on any device.
"""

from __future__ import annotations

import json
import re
import secrets
import uuid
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


COOKIE = "onco_guest"


def know_browser() -> None:
    """Without a login the chats belong to this browser. Runs before anything is loaded."""
    state = st.session_state
    if "guest_id" not in state:
        known = str(st.context.cookies.get(COOKIE, ""))
        state.guest_id = known if re.fullmatch(r"[\w-]{32,64}", known, re.ASCII) else secrets.token_urlsafe(32)


def remember_browser() -> None:
    """Write the cookie, for 90 days from the last visit. A different one that is already there is left alone."""
    value = json.dumps(f"{COOKIE}={st.session_state.guest_id}")
    with st.container(key="browser_cookie"):
        components.html(f"""<script>
        try {{
          const page = window.parent, mine = {value};
          const now = page.document.cookie.split("; ").find((c) => c.startsWith("{COOKIE}="));
          if (!now || now === mine)
            page.document.cookie = mine + "; max-age=7776000; path=/; samesite=lax" + (page.location.protocol === "https:" ? "; secure" : "");
        }} catch (error) {{ /* cookies are switched off: the chats last for this visit */ }}
        </script>""", height=0)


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


def _delete_open(backend_url: str) -> None:
    chat_id = st.session_state.get("saved_chat_id")
    if _visit_chats().pop(chat_id, None) or call("DELETE", f"{backend_url}/chats/{chat_id}"):
        new_chat()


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
        st.caption(t("Chats are saved for this browser, for 90 days. On a shared computer, delete them when you are done.")
                   if _keeps_chats() else t("Your chats disappear when you close this page."))
    with st.expander(t("Chat settings")):
        # Streamlit forgets a checkbox when another page is opened, so the choice is kept separately
        state.keep_box = state.get("keep_chats", True)
        st.checkbox(t("Save my chats"), key="keep_box", on_change=lambda: state.update(keep_chats=state.keep_box),
                    help=t("Names and phone numbers in your questions are hidden before saving."))
        if any(chat["id"] == state.get("saved_chat_id") for chat in chats):
            st.button(t("Delete the open chat"), use_container_width=True, on_click=_delete_open, args=(backend_url,))
        if st.checkbox(t("I want to delete all my chats"), key="sure_delete"):
            st.button(t("Delete all"), use_container_width=True, on_click=_delete_all, args=(backend_url,))
