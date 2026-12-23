"""An icon on the phone's home screen. Streamlit cannot be installed as a real app; this is a shortcut to the website."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from frontend.words import t

ICON = Path(__file__).resolve().parent.parent / "assets" / "icon-192.png"


@lru_cache(maxsize=1)
def _script() -> str:
    data = base64.b64encode(ICON.read_bytes()).decode("ascii")
    # On Streamlit Cloud the app sits in a frame of the same site, and the phone reads the outer page
    return f"""<script>
    const icon = "data:image/png;base64,{data}";
    for (const page of new Set([window.parent, window.top])) {{
      try {{
        const head = page.document.head;
        if (head.querySelector("[data-home-icon]")) continue;
        const add = (tag, values) => {{
          const item = page.document.createElement(tag);
          item.dataset.homeIcon = "1";
          for (const [key, value] of Object.entries(values)) item.setAttribute(key, value);
          head.appendChild(item);
        }};
        add("link", {{rel: "apple-touch-icon", href: icon}});
        add("link", {{rel: "icon", sizes: "192x192", type: "image/png", href: icon}});
        add("meta", {{name: "apple-mobile-web-app-title", content: "Onco-Neuro"}});
        add("meta", {{name: "theme-color", content: "#0E5A6B"}});
      }} catch (error) {{ /* another site around the app: nothing to do */ }}
    }}
    </script>"""


def render() -> None:
    with st.expander(t("Put this on your phone")):
        st.markdown(t("**Android (Chrome):** open this page, tap ⋮ and then “Add to Home screen”."))
        st.markdown(t("**iPhone (Safari):** open this page, tap the share button and then “Add to Home Screen”."))
        st.caption(t("This is a shortcut to the website, so it needs the internet."))
    with st.container(key="home_icon"):
        components.html(_script(), height=0)
