"""Puts two lab reports side by side. Only arithmetic: it says what went up or down, never whether that is good or bad."""

from __future__ import annotations

import re
from typing import Any, Optional

_NUMBER = re.compile(r"^\s*(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?\s*(.*)$", re.DOTALL)
# The same test under different names
_SAME = {
    "haemoglobin": "hemoglobin", "hb": "hemoglobin", "hgb": "hemoglobin", "tlc": "wbc", "white blood cells": "wbc",
    "white blood cell count": "wbc", "wbc count": "wbc", "total leucocyte count": "wbc", "total leukocyte count": "wbc",
    "platelets": "platelet count", "plt": "platelet count", "rbc count": "rbc", "red blood cells": "rbc",
    "red blood cell count": "rbc", "glycated hemoglobin": "hba1c", "glycated haemoglobin": "hba1c", "sgpt": "alt", "sgot": "ast",
}


def test_key(name: str) -> str:
    plain = " ".join(re.findall(r"[^\W_]+", re.sub(r"\(.*?\)", " ", name.lower())))
    return _SAME.get(plain, plain)


test_key.__test__ = False  # not a pytest test


def number_and_unit(value: str) -> Optional[tuple[float, str]]:
    """(12.5, "g/dl"), or None for "<0.5", "120/80", "Positive" and anything else that is not one plain number."""
    match = _NUMBER.match(value)
    rest = re.sub(r"^[x*]\s*(?=10\s*[\^e*]|10³|10⁹)", "times", match[3], flags=re.IGNORECASE) if match else ""  # 4.5 x 10^9/L
    if not match or re.match(r"[-–/,.:x*^]?\s*\d", rest):
        return None
    unit = re.sub(r"\s*\((?:low|high|normal|[lhn])\)$|\s+(?:low|high|normal|[LHN])$", "", match[3].strip(), flags=re.IGNORECASE)
    return float(match[1].replace(",", "") + (match[2] or "")), re.sub(r"\s+", "", unit.lower().replace("μ", "u").replace("µ", "u"))


def compare_reports(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: tests that are in both. only_old / only_new: names of the other tests."""
    before = {test_key(i["name"]): i for i in old}
    rows, only_new, seen = [], [], set()
    for item in new:
        key = test_key(item["name"])
        if key in seen:
            continue
        seen.add(key)
        was = before.pop(key, None)
        if was is None:
            only_new.append(item["name"])
            continue
        a, b = number_and_unit(was["value"]), number_and_unit(item["value"])
        change, difference = "unknown", ""
        if a and b and a[1] == b[1]:  # different units cannot be compared
            step = round(b[0] - a[0], 6)
            change = "up" if step > 0 else "down" if step < 0 else "same"
            difference = f"{step:+.10g}"
        elif was["value"].strip().lower() == item["value"].strip().lower():
            change = "same"
        rows.append({"name": item["name"], "old": was["value"], "new": item["value"], "change": change, "difference": difference,
                     "old_status": was.get("status", "unclear"), "new_status": item.get("status", "unclear")})
    return {"rows": rows, "only_old": [i["name"] for i in before.values()], "only_new": only_new}
