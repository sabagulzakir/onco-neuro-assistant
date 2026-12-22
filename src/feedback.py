"""Thumbs up / down on answers. Text is masked before it is stored."""

from __future__ import annotations

import json
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def save_feedback(path: Path, entry: dict[str, Any]) -> None:
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    with _lock:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def feedback_summary(path: Path, recent: int = 50) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    votes = Counter("up" if r.get("helpful") else "down" for r in rows)
    return {"up": votes["up"], "down": votes["down"], "recent_down": [r for r in rows if not r.get("helpful")][-recent:][::-1]}
