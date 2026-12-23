"""Login box in the sidebar, and the headers every backend call needs."""

from __future__ import annotations

import requests
import streamlit as st

from frontend.words import t


def auth_headers() -> dict[str, str]:
    token = st.session_state.get("auth_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _submit(backend_url: str, name: str, password: str, new_account: bool) -> str:
    """Log in (after creating the account if asked). Returns an error message, or "" on success."""
    try:
        body = {"username": name.strip(), "password": password}
        for path in (["/auth/register"] if new_account else []) + ["/auth/login"]:
            resp = requests.post(f"{backend_url}{path}", json=body, timeout=15)
            if not resp.ok:
                detail = resp.json().get("detail")
                return detail if isinstance(detail, str) else "Please check the username and password."
        st.session_state.auth_token = resp.json()["token"]
        st.session_state.auth_name = resp.json()["username"]
        return ""
    except (requests.RequestException, ValueError, KeyError):
        return "The server is not available right now."


def render_account(backend_url: str) -> None:
    if st.session_state.get("auth_token"):
        st.write(f"{t('Logged in as')} **{st.session_state.auth_name}**")
        if st.button(t("Log out"), use_container_width=True):
            try:
                requests.post(f"{backend_url}/auth/logout", headers=auth_headers(), timeout=5)
            except requests.RequestException:
                pass
            for key in list(st.session_state):  # nobody else on this computer should see the chat
                if key not in ("ui_language", "large_text"):
                    del st.session_state[key]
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
                    st.error(error)
                else:
                    st.rerun()
