"""Cheap check that the numbers in an answer (doses, ages, percentages) really come from its sources.

An invented number is one of the most harmful mistakes a medical chatbot can make, and it can be found
without another AI call. This does not prove that the rest of the answer is right.
"""

from __future__ import annotations

import re

_SOURCES_TAIL = re.compile(r"\n\s*\**\s*sources:\s*\**.*\Z", re.IGNORECASE | re.DOTALL)
_TAGS = re.compile(r"\[\s*(?:sources?|ماخذ)[^\]]*\]", re.IGNORECASE)
_URL = re.compile(r"https?://\S+")
_LIST_NUMBER = re.compile(r"^\s*[*#>\-]*\s*\d{1,2}[.)]\s", re.MULTILINE)
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*")
_EASTERN = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")
_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_WORDS |= {"twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "half": "50"}
# Emergency numbers come from the system prompt and templates, not from passages
_ALWAYS_OK = {"1122", "115", "999", "911", "112"}


def _numbers(text: str) -> set[str]:
    text = text.translate(_EASTERN)
    found = set()
    for raw in _NUMBER.findall(text):
        value = re.sub(r",(?=\d{3}\b)", "", raw).replace(",", ".")
        found.add(value.rstrip("0").rstrip(".") if "." in value else value)
    return found


def unsupported_numbers(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer that appear neither in the evidence nor in the question."""
    text = _URL.sub(" ", _TAGS.sub(" ", _SOURCES_TAIL.sub("", answer)))
    known = _numbers(evidence) | {_WORDS[w] for w in re.findall(r"[a-z]+", evidence.lower()) if w in _WORDS}
    return sorted(_numbers(_LIST_NUMBER.sub(" ", text)) - known - _ALWAYS_OK)
