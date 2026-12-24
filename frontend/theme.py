"""Look of the website. Colours of the standard controls are in .streamlit/config.toml."""

from __future__ import annotations

import streamlit as st

# Atkinson Hyperlegible was drawn for people with low vision; Noto Nastaliq is the script Urdu readers know from print.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:ital,wght@0,400;0,600;0,700;1,400&family=Noto+Naskh+Arabic:wght@400;600;700&family=Noto+Nastaliq+Urdu:wght@400;700&display=swap');

[data-testid=stMainBlockContainer] { max-width: 60rem; padding-top: 3rem; }
h1 { font-size: 2rem !important; line-height: 1.15 !important; letter-spacing: -0.01em; padding: 0 0 .4rem !important; }
h2 { font-size: 1.35rem !important; }
h3 { font-size: 1.1rem !important; }
.lead { font-size: 1.1rem; max-width: 38rem; color: #45555A; margin-bottom: 1rem; }
.brain { width: 100%; max-width: 440px; display: block; margin: 0 auto; }
.st-key-home_icon, .st-key-browser_name { position: absolute; height: 0; overflow: hidden; }
[data-testid=stSidebarHeader] img { height: 2.6rem; max-width: 100%; }

/* Notices are plain; only an emergency is red */
[data-testid=stAlertContainer] { background: #F3F5F5; color: #1C2629; border-radius: 6px; }
.urgent { background: #FBEBE9; color: #7A1A12; border: 1px solid #DE9A93; border-radius: 6px; padding: .85rem 1rem;
          margin-bottom: 1rem; white-space: pre-wrap; }
.block { border-top: 1px solid #D5DCDD; padding: .9rem 0 .3rem; }
.block p { margin: .35rem 0; }
.block ul { margin: .35rem 0; }
.src { padding: .5rem 0; border-bottom: 1px solid #E6EAEA; }
.src:last-child { border: 0; }
.src span, .quiet { color: #55656A; font-size: .9rem; }

/* Chat: the question sits in a grey box, the answer is ordinary text */
[data-testid^=stChatMessageAvatar] { display: none; }
[data-testid=stChatMessage] { background: none; padding: .25rem 0; }
[data-testid=stChatMessage]:has([data-testid=stChatMessageContent][aria-label*="user"]) {
    background: #EEF2F2; padding: .7rem 1rem; width: fit-content; max-width: 85%; margin-inline-start: auto; }
.st-key-ui_language button { padding: .25rem .5rem; font-size: .9rem; }

/* New chat and the list of chats */
.st-key-chat_list { gap: .1rem; }
.st-key-chat_list [class*="st-key-row_"] { flex-wrap: nowrap; }
.st-key-chat_list [class*="st-key-row_"] > :first-child { min-width: 0; flex: 1 1 0; }
.st-key-chat_list [class*="st-key-row_"] button { justify-content: flex-start; text-align: start; border: 0; border-radius: 6px; padding: .3rem .6rem; min-height: 36px; }
.st-key-chat_list [class*="st-key-row_"] button > div { justify-content: flex-start; overflow: hidden; width: 100%; }
.st-key-chat_list button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-chat_list [class*="st-key-row_"] button:hover { background: #E6ECEC; }
.st-key-chat_list [class*="st-key-bin_"] button { color: #5B6B70; min-width: 36px; }
.st-key-chat_list [class*="st-key-bin_"] button:hover { color: #A32020; }
.st-key-chat_list [class*="st-key-sure_"] { padding: .2rem 0 .6rem .6rem; }
.st-key-chat_list [class*="st-key-now_"] button { background: #DDE5E6; font-weight: 700; }

/* Sample questions and follow-ups: ruled rows */
[class*="st-key-rows"] { gap: 0; }
[class*="st-key-rows"] button { width: 100%; justify-content: flex-start; text-align: start; border: 0; border-radius: 0;
    border-bottom: 1px solid #D5DCDD; padding: .75rem .1rem; background: none; min-height: 44px; }
[class*="st-key-rows"] button > div { justify-content: flex-start; text-align: start; }
[class*="st-key-rows"] button:hover { color: #0E5A6B; border-color: #0E5A6B; background: none; }

.rtl, [class*="st-key-urdu"] { direction: rtl; text-align: right; }
.rtl, [class*="st-key-urdu"] p, [class*="st-key-urdu"] li { font-family: 'Noto Nastaliq Urdu', 'Noto Naskh Arabic', serif; line-height: 2.25; }
.rtl ul, [class*="st-key-urdu"] ul { padding: 0 1.4rem 0 0; }
/* On a phone the picture would push the title off the first screen */
@media (min-width: 641px) { .st-key-new_chat_top { display: none; } }
@media (max-width: 640px) { .st-key-brain_picture { display: none; } h1 { font-size: 1.7rem !important; } [data-testid=stMainBlockContainer] { padding-top: 3.5rem; } }
/* Streamlit Cloud puts its badge in the bottom corner: the Send button has to stay above it */
[data-testid=stBottomBlockContainer] { padding-bottom: 3.2rem; }
/* A page with a chat field opens at its end, so the home page has to fit on a small screen */
@media (max-height: 700px) { .st-key-rows_samples > :nth-child(n+4) { display: none; } }
@media (max-height: 700px) and (max-width: 640px) {
    .st-key-rows_samples > :nth-child(n+3) { display: none; }
    [data-testid=stMainBlockContainer] { padding-top: 3rem; padding-bottom: 0; }
}
</style>
"""

# Name and mark at the top of the menu: the outline of the brain drawing on "Explore the brain"
LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 330 64" role="img" aria-label="Onco-Neuro Assistant">
<g transform="translate(-4 0) scale(.115)"><path fill="#0e5a6b" d="M165 298C128 308 84 298 70 255C46 190 76 114 140 80C196 44 270 34 335 42C410 42 476 76 515 130C560 175 592 236 576 290C566 324 540 336 566 366C568 416 508 452 456 444C430 438 412 446 412 460C416 480 420 496 424 518C408 526 390 526 374 518C372 478 366 420 340 385C270 398 200 385 175 350C160 330 155 312 165 298Z"/><path fill="none" stroke="#fff" stroke-width="16" stroke-linecap="round" d="M335 60C350 110 300 130 310 180C312 215 290 235 285 250C240 268 215 280 180 292M285 250C340 236 390 222 455 232M515 140C495 180 470 190 462 225"/></g>
<text x="76" y="29" font-family="Segoe UI, Roboto, Arial, sans-serif" font-size="24" font-weight="700" fill="#1c2629">Onco-Neuro</text>
<text x="76" y="53" font-family="Segoe UI, Roboto, Arial, sans-serif" font-size="19" fill="#45555a">Assistant</text></svg>"""

URDU_PAGE = """
<style>
[data-testid=stMainBlockContainer], [data-testid=stSidebarContent] { direction: rtl; text-align: right; }
[data-testid=stMarkdownContainer], [data-testid=stCaptionContainer] { text-align: right; width: 100%; }
.src[dir=ltr] { text-align: left; }
[data-testid=stButton] [data-testid=stMarkdownContainer], [data-testid=stButtonGroup] button [data-testid=stMarkdownContainer] { width: auto; }
[data-testid=stMainBlockContainer] h1, [data-testid=stMainBlockContainer] h2 {
    font-family: 'Noto Nastaliq Urdu', 'Noto Naskh Arabic', serif; line-height: 2 !important; letter-spacing: 0; }
[data-testid=stSlider], [data-testid=stVegaLiteChart], [data-testid=stAudioInput], [data-testid=stAudio],
[data-testid=stTimeInput] [role=group], [data-testid=stDateInput] [role=group] { direction: ltr; }
</style>
"""

LARGE_TEXT = "<style>html { font-size: 19.5px; }</style>"


def apply(urdu: bool, large_text: bool) -> None:
    st.logo(LOGO, size="large")
    st.markdown(CSS + (URDU_PAGE if urdu else "") + (LARGE_TEXT if large_text else ""), unsafe_allow_html=True)
