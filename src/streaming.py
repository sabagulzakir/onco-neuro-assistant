"""Stream an answer without letting a private detail through half-finished."""

from __future__ import annotations

import re
from typing import Callable, Iterable, Iterator

# Safe places to cut: after a sentence or a line. "Dr. Khan" is kept together by the abbreviation check.
_CUT = re.compile(r"(?<=[.!?۔؟])\s+|\n+")
_ABBREVIATION = re.compile(r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|St|No|e\.g|i\.e|approx)|\b[A-Z])\.$")


def masked_stream(chunks: Iterable[str], mask: Callable[[str], str]) -> Iterator[str]:
    """Hold text back until a sentence is complete, mask it, then pass it on.

    Masking word by word would show "Bilal" before the filter could see "Bilal Khan, CNIC ...".
    """
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        cut = 0
        for match in _CUT.finditer(buffer):
            if match.end() == len(buffer) and "\n" not in match.group():
                break  # the next chunk may continue this sentence
            if not _ABBREVIATION.search(buffer[: match.start()]):
                cut = match.end()
        if cut:
            ready, buffer = buffer[:cut], buffer[cut:]
            yield mask(ready)
    if buffer:
        yield mask(buffer)
