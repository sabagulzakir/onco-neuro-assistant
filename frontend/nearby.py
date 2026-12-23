"""Find a hospital or specialist nearby. Opens a Google Maps search; the app keeps no list of doctors."""

from __future__ import annotations

from urllib.parse import quote_plus

import streamlit as st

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
    st.title("Find care nearby · قریبی علاج")
    st.error("In an emergency, do not search. Call 1122 (Pakistan) or your local emergency number now.")
    st.link_button("Call 1122", "tel:1122")
    place = st.selectbox("What do you need?", list(PLACES))
    area = st.text_input("City or area (optional)", placeholder="For example: Gulberg, Lahore", max_chars=80)
    st.link_button("Search on Google Maps", maps_link(place, area), type="primary")
    st.caption("Results come from Google Maps. We have not checked these places, so call before you go.")
