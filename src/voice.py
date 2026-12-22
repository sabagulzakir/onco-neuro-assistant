"""Text-to-speech for answers, using Microsoft Edge neural voices (Pakistani Urdu and English)."""

from __future__ import annotations

import re

import edge_tts

VOICES = {
    "english": "en-GB-SoniaNeural",
    "urdu": "ur-PK-UzmaNeural",
    "roman_urdu": "ur-PK-UzmaNeural",  # text is converted to Urdu script first
}

_SOURCES_TAIL_RE = re.compile(r"\n\s*\**\s*sources:\s*\**.*\Z", re.IGNORECASE | re.DOTALL)
_SOURCE_TAG_RE = re.compile(r"\s*\[\s*sources?[^\]]*\]", re.IGNORECASE)
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"\(?https?://\S+")


class SpeechError(RuntimeError):
    """Raised when speech could not be generated."""


def clean_for_speech(text: str) -> str:
    """Remove citations, links and markdown so only the spoken words remain."""
    text = _SOURCES_TAIL_RE.sub("", text)
    text = _SOURCE_TAG_RE.sub("", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub("", text)
    text = re.sub(r"^\s*(?:#{1,6}|[-*•]|>)\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_`#]+", "", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def synthesize(text: str, language: str) -> bytes:
    """Return MP3 audio for already-cleaned text."""
    voice = VOICES.get(language, VOICES["english"])
    try:
        audio = b"".join(
            chunk["data"] for chunk in edge_tts.Communicate(text, voice).stream_sync() if chunk["type"] == "audio"
        )
    except Exception as exc:
        raise SpeechError("The voice service is not available right now.") from exc
    if not audio:
        raise SpeechError("The voice service returned no audio.")
    return audio
