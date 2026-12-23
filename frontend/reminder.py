"""Medicine reminder page: makes a calendar file that rings on the phone."""

from __future__ import annotations

from datetime import date, time, timedelta

import streamlit as st

from frontend.words import t
from src.reminder import WEEKDAYS, build_calendar

DEFAULT_TIMES = [time(9), time(21), time(15), time(12)]


def render() -> None:
    st.title(t("Medicine reminder"))
    st.write(t("Copy the details from your doctor's prescription. You get a calendar file, and your phone does the reminding."))
    st.warning(
        t("We do not check the medicine, the dose or the times. Follow your prescription, and ask your doctor or "
          "pharmacist if anything is unclear or if you miss a dose.")
    )
    medicine = st.text_input(t("Medicine, as written on the prescription"), max_chars=100)
    note = st.text_input(t("Note (optional)"), placeholder=t("For example: after food"), max_chars=200)

    col1, col2, col3 = st.columns(3)
    start = col1.date_input(t("First day"), value=date.today(), min_value=date.today())
    days = col2.number_input(t("For how many days"), min_value=1, max_value=365, value=7)
    count = col3.number_input(t("Times a day"), min_value=1, max_value=4, value=1)
    chosen = st.multiselect(t("Only on some days of the week? Leave this empty for every day."), WEEKDAYS, format_func=t, placeholder=t("Choose"))

    times = [
        col.time_input(f"{t('Time')} {i + 1}", value=DEFAULT_TIMES[i], step=300, key=f"rem_time_{i}")
        for i, col in enumerate(st.columns(int(count)))
    ]
    if not medicine.strip():
        st.caption(t("Type the medicine's name to get the file."))
        return
    if len(set(times)) < len(times):
        st.error(t("Two of the times are the same. Please change one."))
        return
    try:
        data = build_calendar(
            medicine, times, start, int(days), [WEEKDAYS.index(d) for d in chosen] if chosen else None, note
        )
    except ValueError as exc:
        st.error(t(str(exc)))
        return
    when = ", ".join(map(t, chosen)) if chosen else t("every day")
    at = ", ".join(x.strftime("%I:%M %p") for x in sorted(times))
    st.info(f"**{medicine.strip()}**: {when}, {at} ({start:%d/%m/%Y} – {start + timedelta(days=int(days) - 1):%d/%m/%Y})")
    st.download_button(t("Download the reminder"), data, file_name="medicine_reminder.ics", mime="text/calendar", type="primary")
    st.caption(
        t("Open the file on your phone and add it to your calendar. Then open one reminder there and check that its alert "
          "is on, because some calendar apps use their own alert setting. We do not save what you typed.")
    )
