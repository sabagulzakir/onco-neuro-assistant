"""Interactive brain map. Region facts are paraphrased from Cancer Research UK."""

from __future__ import annotations

import base64
import html

import streamlit as st

SOURCE_NAME = "Cancer Research UK: Brain tumour symptoms"
SOURCE_URL = "https://www.cancerresearchuk.org/about-cancer/brain-tumours/symptoms"

# Every text is (English, Urdu, Roman Urdu)
LANG_INDEX = {"english": 0, "urdu": 1, "roman_urdu": 2}

REGIONS: dict[str, dict] = {
    "frontal": {
        "name": ("Frontal lobe", "فرنٹل لوب (سامنے کا حصہ)", "Frontal lobe (samne ka hissa)"),
        "does": (
            "Controls movement, such as walking, and is part of your personality.",
            "حرکت، جیسے چلنا، کنٹرول کرتا ہے اور آپ کی شخصیت کا حصہ ہے۔",
            "Harkat, jaise chalna, control karta hai aur aap ki shakhsiyat ka hissa hai.",
        ),
        "signs": ["walking", "sight", "speaking", "weakness"],
    },
    "parietal": {
        "name": ("Parietal lobe", "پیرائٹل لوب (اوپر کا حصہ)", "Parietal lobe (upar ka hissa)"),
        "does": (
            "Helps you recognise objects and coordinate your movements.",
            "چیزوں کو پہچاننے اور حرکات میں ہم آہنگی رکھنے میں مدد کرتا ہے۔",
            "Cheezon ko pehchanne aur harkaat mein ham-aahangi rakhne mein madad karta hai.",
        ),
        "signs": ["speaking", "understanding", "reading", "feeling"],
    },
    "temporal": {
        "name": ("Temporal lobe", "ٹیمپورل لوب (کان کے قریب)", "Temporal lobe (kaan ke qareeb)"),
        "does": (
            "Processes sounds and stores memories.",
            "آوازوں کو سمجھتا ہے اور یادیں محفوظ رکھتا ہے۔",
            "Aawazon ko samajhta hai aur yaadein mehfooz rakhta hai.",
        ),
        "signs": ["memory", "hearing", "speaking", "understanding"],
    },
    "occipital": {
        "name": ("Occipital lobe", "آکسیپیٹل لوب (پچھلا حصہ)", "Occipital lobe (pichla hissa)"),
        "does": (
            "Processes what you see.",
            "جو کچھ آپ دیکھتے ہیں اسے سمجھتا ہے۔",
            "Jo kuch aap dekhte hain use samajhta hai.",
        ),
        "signs": ["sight", "colour"],
    },
    "cerebellum": {
        "name": ("Cerebellum", "سیریبیلم (نیچے پچھلا حصہ)", "Cerebellum (neeche pichla hissa)"),
        "does": (
            "Controls balance and posture.",
            "جسم کا توازن اور انداز کنٹرول کرتا ہے۔",
            "Jism ka tawazun aur andaaz control karta hai.",
        ),
        "signs": ["balance", "dizziness", "sickness"],
    },
    "brainstem": {
        "name": ("Brain stem", "برین اسٹیم (دماغ کی جڑ)", "Brain stem (dimagh ki jarr)"),
        "does": (
            "Controls important body functions such as breathing.",
            "سانس لینے جیسے اہم جسمانی کام کنٹرول کرتا ہے۔",
            "Saans lene jaise aham jismani kaam control karta hai.",
        ),
        "signs": ["swallowing", "speaking", "walking", "balance"],
    },
}

SIGNS: dict[str, tuple[str, str, str]] = {
    "speaking": ("Trouble speaking", "بولنے میں دشواری", "Bolne mein dushwari"),
    "understanding": ("Trouble understanding speech", "بات سمجھنے میں دشواری", "Baat samajhne mein dushwari"),
    "memory": ("Short-term memory loss", "حال کی باتیں بھول جانا", "Haal ki baatein bhool jana"),
    "hearing": ("Trouble hearing", "سننے میں دشواری", "Sunne mein dushwari"),
    "sight": ("Changes in sight", "نظر میں تبدیلی", "Nazar mein tabdeeli"),
    "colour": (
        "Trouble judging colour or size",
        "رنگ یا سائز پہچاننے میں دشواری",
        "Rang ya size pehchanne mein dushwari",
    ),
    "reading": (
        "Trouble with reading, writing or numbers",
        "پڑھنے، لکھنے یا گنتی میں دشواری",
        "Parhne, likhne ya ginti mein dushwari",
    ),
    "weakness": ("Weakness on one side", "جسم کے ایک طرف کمزوری", "Jism ke ek taraf kamzori"),
    "feeling": ("Loss of feeling in a body part", "جسم کے کسی حصے کا سن ہونا", "Jism ke kisi hisse ka sunn hona"),
    "walking": ("Difficulty walking", "چلنے میں دشواری", "Chalne mein dushwari"),
    "balance": ("Unsteadiness or poor balance", "توازن بگڑنا", "Tawazun bigarna"),
    "dizziness": ("Dizziness", "چکر آنا", "Chakkar aana"),
    "sickness": ("Feeling or being sick", "متلی یا الٹی", "Matli ya ulti"),
    "swallowing": ("Difficulty swallowing", "نگلنے میں دشواری", "Nigalne mein dushwari"),
}

TEXT = {
    "title": ("Explore the brain", "دماغ کو جانیں", "Dimagh ko janein"),
    "intro": (
        "Tap a part of the brain to see what it does, or choose a symptom to see which parts it can be linked to.",
        "دماغ کے کسی حصے کو دبائیں اور جانیں کہ وہ کیا کرتا ہے، یا کوئی علامت چنیں اور دیکھیں کہ وہ کن حصوں سے جڑی ہو سکتی ہے۔",
        "Dimagh ke kisi hisse ko dabayein aur janein ke woh kya karta hai, ya koi alamat chunein aur dekhein "
        "ke woh kin hisson se juri ho sakti hai.",
    ),
    "region": ("Part of the brain", "دماغ کا حصہ", "Dimagh ka hissa"),
    "symptom": ("Find by symptom", "علامت سے تلاش کریں", "Alamat se talash karein"),
    "choose": ("Choose a symptom", "علامت چنیں", "Alamat chunein"),
    "signs": (
        "A tumour here may cause",
        "یہاں رسولی ہو تو یہ علامات ہو سکتی ہیں",
        "Yahan rasoli ho to yeh alamaat ho sakti hain",
    ),
    "ask": ("Ask about this", "اس کے بارے میں پوچھیں", "Is ke baare mein poochein"),
    "note": (
        "These symptoms have many causes, and most are not a brain tumour. This map cannot tell you what is wrong. "
        "See a doctor if you are worried.",
        "ان علامات کی بہت سی وجوہات ہوتی ہیں اور زیادہ تر دماغی رسولی نہیں ہوتی۔ یہ نقشہ بیماری نہیں بتا سکتا۔ "
        "فکر ہو تو ڈاکٹر سے ملیں۔",
        "In alamaat ki bohat si wajuhaat hoti hain aur zyada tar dimaghi rasoli nahi hoti. Yeh naqsha bimari "
        "nahi bata sakta. Fikr ho to doctor se milein.",
    ),
    "urgent": (
        "Sudden face drooping, weakness on one side, or trouble speaking or seeing can be a stroke. "
        "Call 1122 or your local emergency number at once.",
        "اچانک منہ ٹیڑھا ہونا، ایک طرف کمزوری، یا بولنے یا دیکھنے میں دشواری فالج ہو سکتی ہے۔ فوراً 1122 پر کال کریں۔",
        "Achanak muh terha hona, ek taraf kamzori, ya bolne ya dekhne mein dushwari falij ho sakti hai. "
        "Fauran 1122 par call karein.",
    ),
}

QUESTIONS = (
    "What are the symptoms of a tumour in the {name} of the brain?",
    "دماغ کے {name} میں رسولی کی علامات کیا ہیں؟",
    "Dimagh ke {name} mein rasoli ki alamat kya hain?",
)

SVG = """
<svg viewBox="30 20 580 510" role="group" aria-label="Side view of the brain, facing left">
  <g class="region" data-region="brainstem">
    <path class="shape" d="M328 385C352 384 378 376 400 364C392 398 402 424 410 446C416 470 420 496 424 518C408 526 390 526 374 518C372 478 350 440 328 385Z"/>
    <path class="fold" d="M352 398C370 404 384 402 394 396M364 424C380 430 394 428 402 422"/>
  </g>
  <g class="region" data-region="cerebellum">
    <path class="shape" d="M400 364C424 340 452 340 482 340C524 346 560 334 566 366C568 416 508 452 456 444C414 436 388 404 400 364Z"/>
    <path class="fold" d="M410 372C456 354 512 356 560 360M406 388C454 370 514 372 562 378M410 404C456 388 508 390 552 398M420 420C460 406 500 408 534 416M438 434C464 424 488 426 508 432"/>
  </g>
  <g class="region" data-region="frontal">
    <path class="shape" d="M165 298C128 308 84 298 70 255C46 190 76 114 140 80C196 44 270 34 335 42C344 90 300 130 310 170C316 200 296 225 285 250C245 264 200 280 165 298Z"/>
    <path class="fold" d="M96 238C118 222 112 196 136 188C164 180 158 152 184 146M112 148C136 148 134 122 160 118C188 114 190 88 216 84M240 66C236 94 262 100 254 126C246 150 272 160 264 186M208 120C228 132 206 152 226 166C246 180 226 200 240 216M108 270C134 258 150 270 168 252C184 236 178 220 196 206M300 66C296 88 280 98 288 120"/>
  </g>
  <g class="region" data-region="parietal">
    <path class="shape" d="M335 42C410 42 476 76 515 130C500 165 470 185 462 225C440 240 420 234 400 222C360 228 320 240 285 250C296 225 316 200 310 170C300 130 344 90 335 42Z"/>
    <path class="fold" d="M366 68C372 98 338 112 344 142C350 170 338 190 330 212M404 78C396 104 424 112 414 138C404 160 428 172 416 196M446 100C440 126 466 130 454 156C446 174 450 184 442 200M372 130C386 144 370 160 380 178C388 192 374 200 372 210"/>
  </g>
  <g class="region" data-region="occipital">
    <path class="shape" d="M515 130C560 175 592 236 576 290C564 326 530 346 480 338C470 300 456 260 462 225C470 185 500 165 515 130Z"/>
    <path class="fold" d="M518 166C510 190 536 198 526 222C516 244 540 254 530 278M490 212C500 230 482 246 494 266C504 284 490 298 500 318M554 224C546 246 562 256 552 280C546 296 534 304 526 316"/>
  </g>
  <g class="region" data-region="temporal">
    <path class="shape" d="M165 298C200 280 245 264 285 250C320 240 360 228 400 222C420 234 440 240 462 225C456 260 470 300 480 338C430 344 400 374 340 385C270 398 200 385 175 350C160 330 155 312 165 298Z"/>
    <path class="fold" d="M190 312C224 292 250 306 284 286C318 266 348 280 382 258C402 246 420 260 440 252M196 344C230 326 256 342 290 322C324 304 350 318 384 298C410 284 428 298 450 288M240 370C270 354 296 366 326 350C356 336 380 346 408 330C424 322 440 326 456 322"/>
  </g>
  <g aria-hidden="true">
    <text x="178" y="182">Frontal</text><text x="398" y="152">Parietal</text><text x="318" y="318">Temporal</text>
    <text x="519" y="250">Occipital</text><text x="484" y="400">Cerebellum</text>
    <text x="338" y="482" class="outside">Brain stem</text>
  </g>
</svg>
"""

CSS = """
.wrap { width: 100%; max-width: 620px; margin: 0 auto; }
svg { width: 100%; height: auto; display: block; }
.region { cursor: pointer; outline: none; }
.shape { stroke: #ffffff; stroke-width: 5; stroke-linejoin: round; transition: fill .2s, opacity .2s; }
.fold { fill: none; stroke: #1c2629; stroke-opacity: .2; stroke-width: 3.5; stroke-linecap: round; pointer-events: none; }
[data-region=frontal] .shape { fill: #7fb3bd; }
[data-region=parietal] .shape { fill: #efc88b; }
[data-region=temporal] .shape { fill: #e39f86; }
[data-region=occipital] .shape { fill: #9fbbdc; }
[data-region=cerebellum] .shape { fill: #b9a4cf; }
[data-region=brainstem] .shape { fill: #b9c0b2; }
.region:not(.on) .shape { opacity: .45; }
.region.on .shape { stroke: #0e5a6b; stroke-width: 6; }
.region:hover .shape { opacity: 1; }
.region:focus-visible .shape { stroke: #1c2629; stroke-width: 8; }
text { font: 600 19px sans-serif; fill: #1c2629; text-anchor: middle; pointer-events: none;
       paint-order: stroke; stroke: rgba(255,255,255,.75); stroke-width: 5px; stroke-linejoin: round; }
text.outside { text-anchor: end; }
"""

JS = """
export default function ({ data, parentElement, setTriggerValue }) {
  const active = new Set(data.active);
  parentElement.querySelectorAll(".region").forEach((el) => {
    const id = el.dataset.region;
    const pick = () => setTriggerValue("region", id);
    el.classList.toggle("on", active.has(id));
    el.setAttribute("tabindex", "0");
    el.setAttribute("role", "button");
    el.setAttribute("aria-label", data.names[id]);
    el.setAttribute("aria-pressed", String(active.has(id)));
    el.onclick = pick;
    el.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); }
    };
  });
}
"""


def picture() -> str:
    """The same drawing as a plain image tag, for the first page."""
    colours = "".join(line for line in CSS.splitlines() if line.startswith("[data-region"))
    style = (
        ".shape{stroke:#fff;stroke-width:5;stroke-linejoin:round}text{display:none}"
        ".fold{fill:none;stroke:#1c2629;stroke-opacity:.22;stroke-width:3.5;stroke-linecap:round}" + colours
    )
    drawing = SVG.strip().replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1).replace(">", f"><style>{style}</style>", 1)
    data = base64.b64encode(drawing.encode("utf-8")).decode("ascii")
    return f'<img class="brain" alt="" src="data:image/svg+xml;base64,{data}">'


def regions_for_sign(sign: str) -> list[str]:
    """Return the regions whose source text mentions a symptom."""
    return [region for region, info in REGIONS.items() if sign in info["signs"]]


def render(language: str, chat_page) -> None:
    """Render the brain map page."""
    i = LANG_INDEX.get(language, 0)
    rtl = " rtl" if i == 1 else ""
    state = st.session_state
    # Separate keys per language, so the drop-downs redraw in the new language
    region_key, sign_key = f"brain_region_{i}", f"brain_sign_{i}"

    def say(text: str, tag: str = "p") -> None:
        st.markdown(f'<{tag} class="{rtl.strip()}">{html.escape(text)}</{tag}>', unsafe_allow_html=True)

    def choose_region() -> None:
        if state.brain_svg.region:
            state[region_key] = state.brain_svg.region
            state[sign_key] = None

    st.title(TEXT["title"][i])
    say(TEXT["intro"][i])
    left, right = st.columns([3, 2], gap="large")

    with right:
        sign = st.selectbox(
            TEXT["symptom"][i],
            options=list(SIGNS),
            index=None,
            format_func=lambda s: SIGNS[s][i],
            placeholder=TEXT["choose"][i],
            key=sign_key,
        )
        if sign:
            shown = regions_for_sign(sign)
        else:
            shown = [
                st.selectbox(
                    TEXT["region"][i],
                    options=list(REGIONS),
                    format_func=lambda r: REGIONS[r]["name"][i],
                    key=region_key,
                )
            ]

        for region in shown:
            info = REGIONS[region]
            items = "".join(f"<li>{html.escape(SIGNS[s][i])}</li>" for s in info["signs"])
            detail = "" if sign else f"<strong>{TEXT['signs'][i]}</strong><ul>{items}</ul>"
            st.markdown(
                f'<div class="block{rtl}"><strong>{html.escape(info["name"][i])}</strong>'
                f"<p>{html.escape(info['does'][i])}</p>{detail}</div>",
                unsafe_allow_html=True,
            )

        if not sign and st.button(TEXT["ask"][i], type="primary"):
            state.pending_prompt = QUESTIONS[i].format(name=REGIONS[shown[0]]["name"][i].split(" (")[0])
            st.switch_page(chat_page)

    with left:
        brain = st.components.v2.component("brain_map", html=f'<div class="wrap">{SVG}</div>', css=CSS, js=JS)
        brain(
            data={"active": shown, "names": {r: v["name"][i] for r, v in REGIONS.items()}},
            key="brain_svg",
            on_region_change=choose_region,
        )

    st.markdown(f'<div class="urgent{rtl}">{html.escape(TEXT["urgent"][i])}</div>', unsafe_allow_html=True)
    say(TEXT["note"][i])
    st.caption(f"Source: [{SOURCE_NAME}]({SOURCE_URL})")
