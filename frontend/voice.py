"""Voice controls shared by the chat and symptom check pages."""

from __future__ import annotations

import base64
import hashlib

import requests
import streamlit as st

from frontend.account import auth_headers
from frontend.words import t


def post(backend_url: str, path: str, payload: dict, timeout: int = 90) -> requests.Response:
    """POST JSON to the backend and raise on any error status."""
    resp = requests.post(f"{backend_url}{path}", json=payload, headers=auth_headers(), timeout=timeout)
    resp.raise_for_status()
    return resp


def voice_input(backend_url: str, language: str, key: str, send_label: str = "Send") -> str | None:
    """Record, transcribe, let the person correct the text, and return it once they confirm."""
    n = st.session_state.setdefault(f"{key}_round", 0)
    with st.expander(t("Speak instead of typing"), icon=":material/mic:"):
        recording = st.audio_input(t("Press the microphone and speak in Urdu or English"), key=f"{key}_audio_{n}")
        st.caption(t("Your recording is sent to Google to turn it into text. Please leave out names and phone numbers."))
        return _confirm(backend_url, language, recording.getvalue(), key, send_label) if recording else None


def chat_box(backend_url: str, language: str, key: str) -> tuple[str | None, bool]:
    """The chat field with a microphone in it: (question, was it spoken). What was heard can be corrected before it is sent."""
    state = st.session_state
    waiting = f"{key}_recording"
    # A recording belongs to the chat it was made in, and is dropped when another question is asked
    if state.pending_prompt or state.get(waiting, (state.chat_id,))[0] != state.chat_id:
        state.pop(waiting, None)
    given = st.chat_input(t("Type your question here..."), max_chars=2000, accept_audio=True, key=f"{key}_field")
    if given and given.text.strip():
        state.pop(waiting, None)
        return given.text.strip(), False
    if given and given.audio:
        state[waiting] = (state.chat_id, given.audio.getvalue())
    if waiting in state:
        box = st.empty()
        with box.container(border=True):
            text = None
            if state.get("google_voice"):
                text = _confirm(backend_url, language, state[waiting][1], key, "Send")
            else:  # asked once, before the first recording leaves this app
                st.markdown(t("Google turns your voice into text. Please leave out names and phone numbers."))
                st.button(t("Continue"), key=f"{key}_agree", type="primary", on_click=lambda: state.update(google_voice=True))
            if text:
                del state[waiting]
                box.empty()
                return text, True
            st.button(t("Cancel"), key=f"{key}_cancel", type="tertiary", on_click=lambda: state.pop(waiting, None))
    return None, False


def _confirm(backend_url: str, language: str, audio: bytes, key: str, send_label: str) -> str | None:
    """Turn a recording into text once, and return it when the person has checked it."""
    round_key = f"{key}_round"
    n = st.session_state.setdefault(round_key, 0)
    text_key = f"{key}_text_{n}"
    heard_key = f"{key}_heard_{n}"
    digest = hashlib.sha256(audio).hexdigest()
    if st.session_state.get(heard_key) != digest:
        try:
            with st.spinner(t("Listening...")):
                text = post(
                    backend_url,
                    "/transcribe",
                    {
                        "audio_base64": base64.b64encode(audio).decode("ascii"),
                        "mime_type": "audio/wav",
                        "language": language,
                    },
                ).json()["text"]
        except (requests.RequestException, ValueError, KeyError):
            st.error(t("Sorry, we could not process the recording. Please try again or type instead."))
            return None
        st.session_state[heard_key] = digest
        st.session_state[text_key] = text[:2000]

    if not st.session_state.get(text_key):
        st.warning(t("We could not hear any words. Record again, or type what you wanted to say."))
    text = st.text_area(t("This is what we heard. Correct it if needed."), key=text_key, max_chars=2000)
    if st.button(t(send_label), key=f"{key}_send_{n}", type="primary", disabled=not text.strip()):
        st.session_state[round_key] = n + 1
        return text.strip()
    return None


def listen_button(backend_url: str, text: str, language: str, key: str, autoplay: bool = False) -> None:
    """Show a button that reads text aloud. With autoplay, prepare and play it straight away."""
    audio_key = f"{key}_mp3"
    play_now = False
    if audio_key not in st.session_state:
        play_now = autoplay or st.button(
            t("Listen"), key=f"{key}_listen", icon=":material/volume_up:",
            help=t("The text is sent to Microsoft's voice service."),
        )
        if not play_now:
            return
        try:
            with st.spinner(t("Preparing the audio...")):
                st.session_state[audio_key] = post(
                    backend_url, "/speak", {"text": text[:12000], "language": language}
                ).content
        except requests.RequestException:
            st.caption(t("Audio is not available right now."))
            return
    st.audio(st.session_state[audio_key], format="audio/mpeg", autoplay=play_now)
