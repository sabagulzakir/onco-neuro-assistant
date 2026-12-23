"""Login box, family members and account settings in the sidebar, and the headers every backend call needs."""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

from frontend.words import t

UNAVAILABLE = "The server is not available right now."


def auth_headers() -> dict[str, str]:
    state = st.session_state
    guest = {"X-Guest": state.guest_id} if state.get("guest_id") else {}
    if not state.get("auth_token"):
        return guest
    headers = {**guest, "Authorization": f"Bearer {state.auth_token}"}
    if state.get("member_id"):
        headers["X-Member"] = state.member_id
    return headers


def _send(backend_url: str, path: str, body: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """(reply, error message). One of the two is empty."""
    try:
        resp = requests.post(f"{backend_url}{path}", json=body, headers=auth_headers(), timeout=20)
        reply = resp.json()
        if resp.ok:
            return reply, ""
        detail = reply.get("detail")
        return {}, detail if isinstance(detail, str) else "Please check the username and password."
    except (requests.RequestException, ValueError, AttributeError):
        return {}, UNAVAILABLE


def _log_in(backend_url: str, name: str, password: str) -> str:
    reply, error = _send(backend_url, "/auth/login", {"username": name.strip(), "password": password})
    if not error:
        st.session_state.auth_token, st.session_state.auth_name = reply["token"], reply["username"]
    return error


def _submit(backend_url: str, name: str, password: str, new_account: bool) -> str:
    """Log in (after creating the account if asked). Returns an error message, or "" on success."""
    if new_account:
        reply, error = _send(backend_url, "/auth/register", {"username": name.strip(), "password": password})
        if error:
            return error
        st.session_state.recovery_code = reply["recovery_code"]
    return _log_in(backend_url, name, password)


def _clear(*keep: str) -> None:
    """Nobody else on this computer should see the chat."""
    for key in list(st.session_state):
        if key not in ("ui_language", "large_text", "guest_id", *keep):
            del st.session_state[key]


def _show_recovery_code() -> None:
    state = st.session_state
    code = state.get("recovery_code")
    if not code:
        return
    with st.container(border=True):
        st.markdown(f"**{t('Your recovery code')}**")
        st.code(code, language=None)
        st.write(t("Write it down or take a photo. It is the only way back if you forget your password, and we show it only once."))
        st.download_button(t("Save as a file"), f"Onco-Neuro Assistant\nUsername: {state.get('auth_name', '')}\nRecovery code: {code}\n",
                           "recovery-code.txt", use_container_width=True)
        st.button(t("I have saved it"), type="primary", use_container_width=True, on_click=lambda: state.pop("recovery_code", None))


def switch_person(member_id: str, name: str = "") -> None:
    """Another person: an empty chat, and nothing of the person before."""
    state = st.session_state
    for key in list(state):
        if str(key).startswith(("iv_", "report_", "visit_", "medicine_", "nearby_")):
            del state[key]
    state.member_id, state.member_name = member_id, name
    state.messages, state.saved_chat_id, state.pending_prompt = [], None, None
    state.chat_id = state.get("chat_id", 0) + 1


def _family(backend_url: str) -> None:
    from frontend.history import call  # history imports this module

    state = st.session_state
    members = call("GET", f"{backend_url}/family")
    if members is None:
        st.caption(t("Your family list cannot be loaded right now."))
        return
    names = {"": t("Me"), **{m["id"]: m["name"] for m in members}}
    if state.get("member_id", "") not in names:
        switch_person("")
    if members:
        state.person_box = state.get("member_id", "")
        st.selectbox(t("Who is this for?"), list(names), format_func=names.get, key="person_box",
                     on_change=lambda: switch_person(state.person_box, names[state.person_box] if state.person_box else ""))
    with st.expander(t("Family")):
        st.caption(t("Each person has their own chats, diary and reports."))
        with st.form("add_member", border=False, clear_on_submit=True):
            name = st.text_input(t("Name, for example Ammi"), max_chars=30)
            if st.form_submit_button(t("Add a person"), use_container_width=True) and name.strip():
                if call("POST", f"{backend_url}/family", json={"name": name}):
                    st.rerun()
                st.error(t("This person could not be added. An account can have up to 8 people."))
        if state.get("member_id"):
            sure = st.checkbox(t("I want to delete {name} with all chats, diary and reports", name=names[state.member_id]))
            if sure and st.button(t("Delete this person"), use_container_width=True):
                if call("DELETE", f"{backend_url}/family/{state.member_id}"):
                    switch_person("")
                    st.rerun()


def _settings(backend_url: str) -> None:
    state = st.session_state
    with st.expander(t("Account settings")):
        with st.form("account_form", border=False, clear_on_submit=True):
            password = st.text_input(t("Your password"), type="password")
            new_code = st.form_submit_button(t("Make a new recovery code"), use_container_width=True)
            sure = st.checkbox(t("I want to delete my account and everything in it"))
            delete = st.form_submit_button(t("Delete my account"), use_container_width=True)
        if new_code:
            reply, error = _send(backend_url, "/auth/recovery-code", {"password": password or "-"})
            if error:
                st.error(t(error))
            else:
                state.recovery_code = reply["recovery_code"]
                st.rerun()
        elif delete and not sure:
            st.warning(t("Please tick the box first."))
        elif delete:
            _, error = _send(backend_url, "/auth/delete", {"password": password or "-"})
            if error:
                st.error(t(error))
            else:
                _clear()
                st.rerun()


def render_account(backend_url: str) -> None:
    if st.session_state.get("auth_token"):
        st.write(f"{t('Logged in as')} **{st.session_state.auth_name}**")
        _show_recovery_code()
        _family(backend_url)
        _settings(backend_url)
        if st.button(t("Log out"), use_container_width=True):
            _send(backend_url, "/auth/logout", {})
            _clear()
            st.rerun()
        return
    with st.expander(t("Log in or create an account")):
        with st.form("login", border=False):
            name = st.text_input(t("Username"))
            password = st.text_input(t("Password"), type="password", help=t("At least 8 characters"))
            new_account = st.checkbox(t("I am new here"))
            if st.form_submit_button(t("Continue"), type="primary", use_container_width=True):
                error = _submit(backend_url, name, password, new_account)
                if error:
                    st.error(t(error))
                else:
                    st.rerun()
    with st.expander(t("Forgot your password?")):
        with st.form("reset", border=False):
            name = st.text_input(t("Username"))
            code = st.text_input(t("Recovery code"), placeholder="ABCD-EFGH-JKMN-PQRS")
            password = st.text_input(t("New password"), type="password", help=t("At least 8 characters"))
            if st.form_submit_button(t("Set the new password"), type="primary", use_container_width=True):
                reply, error = _send(backend_url, "/auth/reset", {
                    "username": name.strip() or "-", "recovery_code": code.strip() or "-", "password": password or "-"})
                if not error:
                    st.session_state.recovery_code = reply["recovery_code"]
                    error = _log_in(backend_url, name, password)
                if error:
                    st.error(t(error))
                else:
                    st.rerun()
        st.caption(t("Without the recovery code we cannot open the account, because we do not have your email or phone number."))
