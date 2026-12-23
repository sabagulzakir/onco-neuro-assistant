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
    round_key = f"{key}_round"
    n = st.session_state.setdefault(round_key, 0)
    text_key = f"{key}_text_{n}"
    heard_key = f"{key}_heard_{n}"

    with st.expander(t("Speak instead of typing"), icon=":material/mic:"):
        recording = st.audio_input(t("Press the microphone and speak in Urdu or English"), key=f"{key}_audio_{n}")
        st.caption(t("Your recording is sent to Google to turn it into text. Please leave out names and phone numbers."))
        if recording is None:
            return None

        audio = recording.getvalue()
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
