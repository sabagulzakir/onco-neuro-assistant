"""WhatsApp Cloud API webhook: people send a question, the chatbot replies.

Off until WHATSAPP_TOKEN, WHATSAPP_PHONE_ID, WHATSAPP_VERIFY_TOKEN and WHATSAPP_APP_SECRET are set.
Every request must carry Meta's signature, so nobody else can post messages here.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
from collections import OrderedDict
from typing import Any, Callable, Iterator

import httpx

logger = logging.getLogger(__name__)

API = "https://graph.facebook.com/v21.0"
MAX_REPLY = 3900  # WhatsApp allows 4096 characters
HELP = (
    "Please send your health question as text, in English, Urdu or Roman Urdu.\n"
    "Apna sawal likh kar bhejein.\nEmergency: 1122"
)


def valid_signature(body: bytes, header: str, app_secret: str) -> bool:
    expected = "sha256=" + hmac.new(app_secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return bool(app_secret) and hmac.compare_digest(header.encode("utf-8"), expected.encode("utf-8"))


def incoming_messages(payload: dict[str, Any]) -> Iterator[tuple[str, str, str]]:
    """Yield (message id, sender, text). Text is empty for photos, stickers and voice notes."""
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            for message in (change.get("value") or {}).get("messages") or []:
                yield str(message.get("id") or ""), str(message.get("from") or ""), str(
                    (message.get("text") or {}).get("body") or ""
                )


def to_whatsapp(text: str) -> str:
    """WhatsApp uses *bold*, has no headings, and cuts long messages."""
    lines = [line.lstrip("# ").replace("**", "*") for line in text.splitlines()]
    out = "\n".join(line.replace("*   ", "- ", 1) if line.lstrip().startswith("*   ") else line for line in lines).strip()
    return out if len(out) <= MAX_REPLY else out[: MAX_REPLY - 1].rsplit(" ", 1)[0] + "…"


class WhatsAppBot:
    def __init__(self, token: str, phone_id: str, answer: Callable[[str, str], str]) -> None:
        self.token = token
        self.phone_id = phone_id
        self.answer = answer
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def _is_new(self, message_id: str) -> bool:
        """Meta sends a message again when a reply is slow; answer each one once."""
        with self._lock:
            if message_id in self._seen:
                return False
            self._seen[message_id] = None
            if len(self._seen) > 5000:
                self._seen.popitem(last=False)
        return True

    def handle(self, payload: dict[str, Any]) -> None:
        for message_id, sender, text in incoming_messages(payload):
            if not sender or not self._is_new(message_id):
                continue
            try:
                self.send(sender, self.answer(sender, text.strip()[:2000]) if text.strip() else HELP)
            except Exception:
                logger.exception("Could not answer a WhatsApp message")  # never logs the text or the number

    def send(self, to: str, text: str) -> None:
        resp = httpx.post(
            f"{API}/{self.phone_id}/messages",
            headers={"Authorization": f"Bearer {self.token}"},
            json={"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": to_whatsapp(text)}},
            timeout=20,
        )
        if not resp.is_success:
            logger.warning("WhatsApp refused a reply (%d)", resp.status_code)
