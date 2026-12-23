"""Find a hospital or specialist nearby.

With the person's permission the browser gives their position, and OpenStreetMap (free, no key) lists the places
around it. A Google Maps search is always offered too, because OpenStreetMap knows few specialists in Pakistan.
"""

from __future__ import annotations

import html
import logging
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import requests
import streamlit as st
import streamlit.components.v1 as components

from frontend.words import lang, t

logger = logging.getLogger(__name__)

_HOSPITAL = '["amenity"="hospital"]'
# Google Maps words, and the OpenStreetMap filter
PLACES = {
    "Hospital with an emergency department": ("hospital emergency department", _HOSPITAL),
    "Neurologist (brain and nerves)": ("neurologist", '["healthcare:speciality"~"neurolog|neurosurg"]'),
    "Oncologist (cancer)": ("oncologist cancer hospital", '["healthcare:speciality"~"oncolog|radiotherapy"]'),
    "Psychiatrist or mental health clinic": ("psychiatrist mental health clinic", '["healthcare:speciality"~"psychiatr"]'),
    "Pharmacy": ("pharmacy", '["amenity"="pharmacy"]'),
}
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
SHOWN = 8
# Not the right door for a stroke, a seizure or a cancer emergency
_OTHER_HOSPITAL = re.compile(r"\b(?:eye|dental|dentist|skin|cosmetic|maternity|veterinary|animal|pet|homeo\w*|hair)\b", re.IGNORECASE)

_my_location = components.declare_component("my_location", path=str(Path(__file__).parent / "location"))


def maps_link(place: str, area: str, position: tuple[float, float] | None = None) -> str:
    words = PLACES[place][0]
    if area.strip() or not position:
        where = f"in {area.strip()}" if area.strip() else "near me"
        return f"https://www.google.com/maps/search/?api=1&query={quote_plus(f'{words} {where}')}"
    return f"https://www.google.com/maps/search/{quote(words)}/@{position[0]},{position[1]},14z"


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def nearest(elements: list[dict[str, Any]], position: tuple[float, float]) -> list[dict[str, Any]]:
    """OpenStreetMap results as a list sorted by distance, each place once."""
    found = []
    for item in elements:
        tags, spot = item.get("tags") or {}, item.get("center") or item
        if "lat" not in spot or not tags.get("name"):
            continue
        found.append({
            "names": (tags.get("name:en") or tags["name"], tags.get("name:ur") or tags["name"]),
            "km": distance_km(position, (spot["lat"], spot["lon"])),
            "lat": spot["lat"], "lon": spot["lon"],
            "phone": tags.get("phone") or tags.get("contact:phone") or "",
            "emergency": tags.get("emergency") == "yes",
        })
    # The same place is often on the map twice; keep the entry that has a phone number
    out: list[dict[str, Any]] = []
    for place in sorted(found, key=lambda p: p["km"]):
        word = place["names"][0].lower().split()[0]
        twin = next((p for p in out if p["names"][0].lower() == place["names"][0].lower() or (
            p["names"][0].lower().split()[0] == word and distance_km((p["lat"], p["lon"]), (place["lat"], place["lon"])) < 0.2)), None)
        if twin is None:
            out.append(place)
        else:
            twin["phone"] = twin["phone"] or place["phone"]
            twin["emergency"] = twin["emergency"] or place["emergency"]
    return out[:SHOWN]


def search(osm_filter: str, position: tuple[float, float]) -> list[dict[str, Any]]:
    """Places around a position. Looks further away when there are only a few close by."""
    places: list[dict[str, Any]] = []
    for metres in (4_000, 25_000):
        query = f'[out:json][timeout:15];nwr(around:{metres},{position[0]},{position[1]}){osm_filter}["name"];out center tags 1500;'
        reply = requests.post(OVERPASS_URL, data={"data": query}, headers={"User-Agent": "health-info-app/1.0"}, timeout=20)
        reply.raise_for_status()
        elements = reply.json()["elements"]
        if osm_filter == _HOSPITAL:
            elements = [e for e in elements if not _OTHER_HOSPITAL.search(" ".join((e.get("tags") or {}).get(k, "") for k in ("name", "name:en")))]
        places = nearest(elements, position)
        if len(places) >= 4:
            break
    return places


def places_near(osm_filter: str, position: tuple[float, float]) -> list[dict[str, Any]] | None:
    """search(), remembered for this visit only. None when OpenStreetMap does not answer."""
    remembered = st.session_state.setdefault("nearby_places", {})
    if (osm_filter, position) not in remembered:
        try:
            with st.spinner(t("Looking for places near you...")):
                remembered[osm_filter, position] = search(osm_filter, position)
        except (requests.RequestException, ValueError, KeyError) as exc:
            logger.warning("OpenStreetMap search failed: %s", type(exc).__name__)
            return None
    return remembered[osm_filter, position]


def show_places(places: list[dict[str, Any]], emergency: bool = False) -> None:
    rows = []
    for place in places:
        name = html.escape(place["names"][1 if lang() == 1 else 0])
        details = [f'{place["km"]:.1f} km']
        if emergency and place["emergency"]:
            details.append(t("emergency department listed"))
        phone = re.split(r"[;,/]", place["phone"])[0].strip()
        digits = re.sub(r"[^\d+]", "", phone)
        if len(digits) >= 3:
            details.append(f'<a href="tel:{digits}" dir="ltr">{html.escape(phone)}</a>')
        route = f'https://www.google.com/maps/dir/?api=1&destination={place["lat"]},{place["lon"]}'
        details.append(f'<a href="{route}" target="_blank" rel="noopener">{t("Directions")}</a>')
        rows.append(f'<div class="src"><b>{name}</b><br><span>{" · ".join(details)}</span></div>')
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_results(place: str, position: tuple[float, float]) -> None:
    osm_filter = PLACES[place][1]
    specialist = "speciality" in osm_filter
    st.subheader(t("Close to you"))
    places = places_near(osm_filter, position)
    if places is None:
        st.info(t("The list of places is not available right now. Please use Google Maps below."))
        return
    if places:
        show_places(places, emergency=osm_filter == _HOSPITAL)
        if osm_filter == _HOSPITAL:
            st.caption(t("Not every hospital here has an emergency department. Call and ask before you go."))
    if specialist:
        # Few specialists are on the map, so the nearest hospitals are shown as well
        st.info(t("The free map knows only a few specialists. Google Maps below shows more, or call a hospital and ask if they have one."))
        hospitals = places_near(_HOSPITAL, position)
        if hospitals:
            st.markdown(f"**{t('Hospitals close to you')}**")
            show_places(hospitals[:5])
    elif not places:
        st.info(t("The free map shows nothing within 25 km. Please use Google Maps below."))


def render() -> None:
    st.title(t("Find care nearby"))
    st.markdown(f'<div class="urgent">{t("In an emergency, do not search. Call 1122 (Pakistan) or your local emergency number now.")}</div>', unsafe_allow_html=True)
    st.link_button(t("Call 1122"), "tel:1122", icon=":material/call:")
    place = st.selectbox(t("What do you need?"), list(PLACES), format_func=t)

    answer = _my_location(label=t("Use my location"), busy=t("Finding you..."), rtl=lang() == 1, key="my_location", default=None)
    if answer:
        st.session_state["nearby_answer"] = answer
    answer = st.session_state.get("nearby_answer") or {}
    st.caption(t("Your browser will ask for permission. Your position, rounded to about 100 metres, is sent to OpenStreetMap for this search. We do not save it."))
    position = (answer["lat"], answer["lon"]) if "lat" in answer else None
    if answer.get("error") == "denied":
        st.warning(t("Your browser did not allow it. Allow location for this site in the browser settings, or write your area below."))
    elif answer.get("error"):
        st.warning(t("Your device could not find your position. Turn location on, or write your area below."))
    if position:
        if answer.get("accuracy", 0) > 3000:
            st.warning(t("Your position is only approximate, so the distances may be wrong. A phone with GPS is more exact."))
        render_results(place, position)

    area = st.text_input(t("City or area (optional)"), placeholder=t("For example: Gulberg, Lahore"), max_chars=80)
    st.link_button(t("Search on Google Maps"), maps_link(place, area, position), type="secondary" if position and "speciality" not in PLACES[place][1] else "primary")
    st.caption(t("The list comes from OpenStreetMap and Google Maps. We have not checked these places, so call before you go."))
