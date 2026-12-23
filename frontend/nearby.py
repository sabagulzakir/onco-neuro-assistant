"""Find a hospital or specialist nearby. Opens a Google Maps search; the app keeps no list of doctors."""

from __future__ import annotations

from urllib.parse import quote_plus

import streamlit as st

from frontend.words import t

PLACES = {
    "Hospital with an emergency department": "hospital emergency department",
    "Neurologist (brain and nerves)": "neurologist",
    "Oncologist (cancer)": "oncologist cancer hospital",
    "Psychiatrist or mental health clinic": "psychiatrist mental health clinic",
    "Pharmacy": "pharmacy",
}


def maps_link(place: str, area: str) -> str:
    where = f"in {area.strip()}" if area.strip() else "near me"
    return f"https://www.google.com/maps/search/?api=1&query={quote_plus(f'{PLACES[place]} {where}')}"


def render() -> None:
    st.title(t("Find care nearby"))
    st.markdown(f'<div class="urgent">{t("In an emergency, do not search. Call 1122 (Pakistan) or your local emergency number now.")}</div>', unsafe_allow_html=True)
    st.link_button(t("Call 1122"), "tel:1122", icon=":material/call:")
    place = st.selectbox(t("What do you need?"), list(PLACES), format_func=t)
    area = st.text_input(t("City or area (optional)"), placeholder=t("For example: Gulberg, Lahore"), max_chars=80)
    st.link_button(t("Search on Google Maps"), maps_link(place, area), type="primary")
    st.caption(t("Results come from Google Maps. We have not checked these places, so call before you go."))
