"""Medicine reminder page: makes a calendar file that rings on the phone."""

from __future__ import annotations

from datetime import date, time

import streamlit as st

from src.reminder import WEEKDAYS, build_calendar

DEFAULT_TIMES = [time(9), time(21), time(15), time(12)]


def render() -> None:
    st.title("Medicine reminder · دوا کی یاد دہانی")
    st.write("Copy the details from your doctor's prescription. You get a calendar file, and your phone does the reminding.")
    st.warning(
        "We do not check the medicine, the dose or the times. Follow your prescription, and ask your doctor or "
        "pharmacist if anything is unclear or if you miss a dose."
    )
    medicine = st.text_input("Medicine, as written on the prescription · دوا کا نام", max_chars=100)
    note = st.text_input("Note (optional)", placeholder="For example: after food", max_chars=200)

    col1, col2, col3 = st.columns(3)
    start = col1.date_input("First day", value=date.today(), min_value=date.today())
    days = col2.number_input("For how many days", min_value=1, max_value=365, value=7)
    count = col3.number_input("Times a day", min_value=1, max_value=4, value=1)
    chosen = st.multiselect("Only on some days of the week? Leave this empty for every day.", WEEKDAYS)

    times = [
        col.time_input(f"Time {i + 1}", value=DEFAULT_TIMES[i], step=300, key=f"rem_time_{i}")
        for i, col in enumerate(st.columns(int(count)))
    ]
    if not medicine.strip():
        st.caption("Type the medicine's name to get the file.")
        return
    if len(set(times)) < len(times):
        st.error("Two of the times are the same. Please change one.")
        return
    try:
        data = build_calendar(
            medicine, times, start, int(days), [WEEKDAYS.index(d) for d in chosen] if chosen else None, note
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    when = ", ".join(chosen) if chosen else "every day"
    st.info(f"**{medicine.strip()}**: {when} at {', '.join(t.strftime('%I:%M %p') for t in sorted(times))}, "
            f"for {int(days)} day{'s' if days > 1 else ''} from {start:%d %B %Y}.")
    st.download_button("Download the reminder", data, file_name="medicine_reminder.ics", mime="text/calendar", type="primary")
    st.caption(
        "Open the file on your phone and add it to your calendar. Then open one reminder there and check that its alert "
        "is on, because some calendar apps use their own alert setting. We do not save what you typed."
    )
