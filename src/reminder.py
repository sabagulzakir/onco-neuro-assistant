"""Medicine reminders as a calendar file (.ics).

The phone's own calendar rings, so reminders work while this app is closed. The person types what the doctor
prescribed; nothing here suggests or checks a medicine or a dose.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, time, timedelta, timezone

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _escape(text: str) -> str:
    text = " ".join(text.split())
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")


def _fold(line: str) -> str:
    """Calendar lines may hold at most 75 bytes; longer ones continue after a line break and a space."""
    parts, current = [], ""
    for char in line:
        if len((current + char).encode("utf-8")) > 73:
            parts.append(current)
            current = ""
        current += char
    return "\r\n ".join([*parts, current])


def build_calendar(medicine: str, times: list[time], start: date, days: int, weekdays: list[int] | None = None,
                   note: str = "") -> bytes:
    """One repeating event with an alarm for each time. weekdays uses 0 for Monday; None means every day.

    Times carry no time zone, so the phone rings at that local time.
    """
    if not medicine.strip() or not times or days < 1:
        raise ValueError("A name, a time and a number of days are needed.")
    last = start + timedelta(days=days - 1)
    first = start
    rule = "FREQ=DAILY"
    if weekdays is not None:
        while first <= last and first.weekday() not in weekdays:
            first += timedelta(days=1)
        if first > last:
            raise ValueError("None of the chosen days fall in this period.")
        rule = "FREQ=WEEKLY;BYDAY=" + ",".join(WEEKDAYS[d][:2].upper() for d in sorted(set(weekdays)))
    title = _escape(f"Medicine: {medicine}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Onco-Neuro Assistant//Reminder//EN", "CALSCALE:GREGORIAN"]
    for at in sorted(set(times)):
        begin = datetime.combine(first, at)
        lines += [
            "BEGIN:VEVENT", f"UID:{uuid.uuid4()}", f"DTSTAMP:{stamp}",
            f"DTSTART:{begin:%Y%m%dT%H%M%S}", "DURATION:PT10M",
            f"RRULE:{rule};UNTIL={last:%Y%m%d}T235959",
            f"SUMMARY:{title}",
            *([f"DESCRIPTION:{_escape(note)}"] if note.strip() else []),
            "BEGIN:VALARM", "ACTION:DISPLAY", "TRIGGER:PT0M", f"DESCRIPTION:{title}", "END:VALARM", "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    return ("\r\n".join(_fold(line) for line in lines) + "\r\n").encode("utf-8")
