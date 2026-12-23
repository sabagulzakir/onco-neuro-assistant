"""Language detection and cross-lingual medical query preparation (English, Urdu, Roman Urdu)."""

from __future__ import annotations

import re
from typing import Optional, Protocol

SUPPORTED_LANGUAGES = ("english", "urdu", "roman_urdu")

LANGUAGE_DISPLAY_NAMES = {
    "english": "English",
    "urdu": "Urdu (اردو)",
    "roman_urdu": "Roman Urdu",
}

_URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_WORD_RE = re.compile(r"[a-zA-Z]+")

# Unambiguous Roman Urdu markers that rarely or never appear as ordinary English words.
_ROMAN_URDU_STRONG_MARKERS = {
    # Everyday verbs and pronouns
    "karo",
    "karein",
    "kijiye",
    "bhool",
    "jao",
    "jaye",
    "gaya",
    "gayi",
    "apni",
    "apna",
    "apne",
    "yeh",
    "woh",
    "kuch",
    "tumhe",
    "hamein",
    "unhe",
    "kaha",
    "pehle",
    "mat",
    "kya",
    "kia",
    "hain",
    "hai",
    "hoon",
    "hun",
    "kaise",
    "kesay",
    "kese",
    "kyun",
    "kion",
    "kahan",
    "kaun",
    "mera",
    "meri",
    "mere",
    "mujhe",
    "mujhko",
    "humara",
    "hamara",
    "aap",
    "aapka",
    "aapki",
    "tum",
    "nahi",
    "nahin",
    "aur",
    "lekin",
    "agar",
    "bhi",
    "mein",
    "liye",
    "baare",
    "bare",
    "alamat",
    "alaamat",
    "ilaaj",
    "ilaj",
    "dawai",
    "dawa",
    "bimari",
    "beemari",
    "marz",
    "dard",
    "sar",
    "dimagh",
    "dimag",
    "zehni",
    "sehat",
    "saans",
    "seenay",
    "seena",
    "chakkar",
    "chakar",
    "behosh",
    "behoshi",
    "falij",
    "kanser",
    "sartan",
    "bukhar",
    "ulti",
    "kamzori",
    "thakan",
    "ghabrahat",
    "udaasi",
    "udasi",
    "neend",
    "wajah",
    "waja",
    "khatra",
    "bachao",
    "hifazat",
    "tashkhees",
    "aspatal",
    "shukriya",
    "assalam",
    "assalamualaikum",
    "salam",
    "alaikum",
    "salaam",
    "naam",
    "batao",
    "batayein",
    "bataein",
    "samjhao",
    "madad",
    "zaroori",
    "achanak",
    "shadeed",
    "hota",
    "hoti",
    "hotay",
    "hote",
    "karna",
    "karni",
    "karne",
    "lagta",
    "lagti",
    "raha",
    "rahi",
    "rahe",
    "sakta",
    "sakti",
    "sakte",
    "taraf",
    "jism",
    "mirgi",
    "daura",
    "asabi",
    "pareshani",
    "khudkushi",
    "bechaini",
    "mutalliq",
    "kyunki",
    "ke",
    "ki",
    "ka",
    "ko",
    "se",
    "pe",
    "tak",
}

# Words that exist in English too, counted only if paired with other Roman Urdu markers.
# Other spellings people use when they chat: "mujhay btao", "nai hota", "kesa rok saktay"
_ROMAN_URDU_STRONG_MARKERS |= set(
    "mujhay mujay muje mjhe batao btao btaao batayein batayen btayein batain bataen batadein karo karoon karun karna karain "
    "karein karen krna krain hota hoti hotay hote hoga hogi sakta sakti saktay sakte sakty chahiye chahye chaiye chahie "
    "kesa kesi kesy kaisa kaisi kyu kyo kiyo kiun kab nai nhi nahe apka apki apko aapko aapke haal theek thik acha achha "
    "bhot bohat bohot buhat rasoli mirgi yaddasht ammi abbu mareez tafseel tafsil dawae bimariyan gharelu zara "
    "isay usay unko inko kitna kitni kitne konsi konsa kaunsa kaunsi raha rahi rahay rahe".split()
)
_ROMAN_URDU_WEAK_MARKERS = {
    "main", "ho", "hi", "par", "na", "ya", "is", "to", "doctor", "cancer",
    "ha", "hy", "ap", "ma", "ka", "ki", "ke", "ko", "se", "hal", "kon",
}

# Deterministic Urdu / Roman Urdu -> English medical terminology hints for offline/fallback retrieval.
_MEDICAL_TRANSLATION_MAP: dict[str, str] = {
    # Urdu script
    "کینسر": "cancer oncology malignant tumor",
    "سرطان": "cancer oncology malignant tumor",
    "رسولی": "tumor neoplasm mass",
    "دماغ": "brain neurological",
    "دماغی": "brain neurological",
    "اعصابی": "neurological nervous system",
    "فالج": "stroke cerebrovascular",
    "مرگی": "epilepsy seizure",
    "دورہ": "seizure episode",
    "آدھے سر کا درد": "migraine headache",
    "سر درد": "headache migraine",
    "ذہنی صحت": "mental health",
    "ذہنی": "mental psychological",
    "ڈپریشن": "depression depressive disorder",
    "اداسی": "depression sadness",
    "اضطراب": "anxiety disorder",
    "پریشانی": "anxiety stress",
    "بے چینی": "anxiety restlessness",
    "یادداشت": "memory dementia alzheimer",
    "بھولنے": "memory loss dementia alzheimer",
    "ڈیمنشیا": "dementia alzheimer",
    "پارکنسنز": "parkinsons disease tremor",
    "علامات": "symptoms signs",
    "علاج": "treatment therapy management",
    "وجوہات": "causes risk factors",
    "بچاؤ": "prevention",
    "تشخیص": "diagnosis screening",
    "دوا": "medication drug",
    "کیموتھراپی": "chemotherapy",
    "تابکاری": "radiotherapy radiation therapy",
    "چھاتی کا کینسر": "breast cancer",
    "پھیپھڑوں کا کینسر": "lung cancer",
    "سانس": "breathing shortness of breath",
    "سینے میں درد": "chest pain",
    "بے ہوش": "unconscious fainting",
    "بے ہوشی": "unconsciousness fainting",
    "کمزوری": "weakness fatigue",
    "چکر": "dizziness vertigo",
    "نیند": "sleep insomnia",
    # Roman Urdu
    "kanser": "cancer oncology",
    "sartan": "cancer oncology",
    "rasoli": "tumor neoplasm",
    "tumor": "tumor neoplasm",
    "cancer": "cancer oncology",
    "dimagh": "brain neurological",
    "dimaghi": "brain neurological",
    "dimag": "brain neurological",
    "asabi": "neurological nervous system",
    "falij": "stroke cerebrovascular",
    "stroke": "stroke cerebrovascular",
    "mirgi": "epilepsy seizure",
    "daura": "seizure convulsion",
    "migraine": "migraine headache",
    "sar dard": "headache migraine",
    "dard": "pain ache",
    "zehni": "mental health psychological",
    "depression": "depression depressive disorder",
    "udaasi": "depression sadness",
    "udasi": "depression",
    "ghabrahat": "anxiety panic disorder",
    "bechaini": "anxiety restlessness",
    "pareshani": "anxiety stress",
    "yaddasht": "memory dementia alzheimer",
    "bhool": "memory loss dementia",
    "dementia": "dementia alzheimer",
    "parkinson": "parkinsons disease",
    "alamat": "symptoms signs",
    "alaamat": "symptoms signs",
    "ilaaj": "treatment therapy management",
    "ilaj": "treatment therapy management",
    "wajah": "causes risk factors",
    "waja": "causes",
    "bachao": "prevention",
    "hifazat": "prevention protection",
    "tashkhees": "diagnosis screening",
    "dawai": "medication medicine",
    "dawa": "medication",
    "chemo": "chemotherapy",
    "chhati": "breast",
    "phephron": "lung",
    "saans": "breathing respiratory",
    "seenay": "chest",
    "seena": "chest",
    "behosh": "unconsciousness fainting",
    "behoshi": "unconsciousness fainting",
    "kamzori": "weakness",
    "chakkar": "dizziness vertigo",
    "chakar": "dizziness",
    "neend": "sleep insomnia",
    "thakan": "fatigue tiredness",
    "bukhar": "fever",
}


class QueryTranslator(Protocol):
    """Optional translator interface (for example, implemented by an LLM client)."""

    def translate_query_to_english(self, query: str, source_language: str) -> str:
        """Translate a non-English medical query into concise English search terms."""
        ...


def normalize_language_choice(preferred_language: Optional[str]) -> Optional[str]:
    """Normalize UI/API language preference strings into internal codes or None for auto."""
    if not preferred_language:
        return None
    cleaned = preferred_language.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "auto": None,
        "auto_detect": None,
        "en": "english",
        "english": "english",
        "ur": "urdu",
        "urdu": "urdu",
        "roman": "roman_urdu",
        "roman_urdu": "roman_urdu",
        "romanurdu": "roman_urdu",
    }
    return aliases.get(cleaned)


def detect_language(text: str, preferred_language: Optional[str] = None) -> str:
    """Detect whether text is English, Urdu (Arabic script), or Roman Urdu."""
    explicit = normalize_language_choice(preferred_language)
    if explicit in SUPPORTED_LANGUAGES:
        return explicit

    cleaned = (text or "").strip()
    if not cleaned:
        return "english"

    urdu_chars = len(_URDU_SCRIPT_RE.findall(cleaned))
    if urdu_chars >= 2:
        return "urdu"

    words = [w.lower() for w in _WORD_RE.findall(cleaned)]
    if not words:
        return "english"

    strong_hits = {w for w in words if w in _ROMAN_URDU_STRONG_MARKERS}
    weak_hits = {w for w in words if w in _ROMAN_URDU_WEAK_MARKERS}

    if len(strong_hits) >= 2:
        return "roman_urdu"
    if len(strong_hits) == 1 and (len(words) <= 4 or len(weak_hits) >= 1):
        return "roman_urdu"

    return "english"


def fallback_medical_keywords_to_english(text: str) -> str:
    """Map Urdu / Roman Urdu medical terms to English keywords deterministically."""
    lowered = text.lower()
    matched_terms: list[str] = []
    # Match multi-word phrases first, then single tokens.
    for phrase in sorted(_MEDICAL_TRANSLATION_MAP.keys(), key=len, reverse=True):
        if " " in phrase:
            if phrase in lowered:
                matched_terms.append(_MEDICAL_TRANSLATION_MAP[phrase])
        else:
            if _URDU_SCRIPT_RE.search(phrase):
                if phrase in text:
                    matched_terms.append(_MEDICAL_TRANSLATION_MAP[phrase])
            elif re.search(rf"\b{re.escape(phrase)}\b", lowered):
                matched_terms.append(_MEDICAL_TRANSLATION_MAP[phrase])

    # Preserve any English medical words already embedded in a Roman Urdu / Urdu sentence.
    ascii_words = [
        w for w in _WORD_RE.findall(lowered) if w not in _ROMAN_URDU_STRONG_MARKERS and len(w) > 2
    ]
    combined = " ".join(matched_terms + ascii_words).strip()
    return combined or text.strip()


_DETAIL_RE = re.compile(
    r"\b(?:in\s+depth|in-depth|detail(?:s|ed)?|elaborate|tell\s+me\s+more|explain\s+more|more\s+information|"
    r"taf[sz]ee?l(?:i|an|at)?|wazahat|mazee?d|(?:aur|or)\s+(?:zyada\s+)?bata?o)\b|تفصیل|وضاحت|مزید",
    re.IGNORECASE,
)
# Words that carry no topic of their own in "please explain in more detail" / "thori aur tafseel se batao"
_DETAIL_FILLER = set(
    "please can could you explain tell me more in depth detail details detailed about this that it the a give some "
    "information elaborate on with answer jawab do dein de den "
    "zara thora thori thoda mujhe mujhay mujhko aur or zyada ziada mein me main ma se sa say ke ki ka ko is iss us iski iska "
    "isko isay ise bata batao btao batayein bataen batain batadein bta btaen dijiye karo karein kar samjhao samjhayein samjha "
    "tafseel tafsil tafseeli tafzeel wazahat mazeed mazid plz pls sir g ji "
    "تفصیل تفصیلی سے میں بتائیں بتاؤ بتا دیں مزید وضاحت کریں کرو اور ذرا مجھے اس کی کا کو جواب براہ کرم سمجھائیں".split()
)


def wants_detail(text: str) -> bool:
    """True when the person asks for a long answer. Otherwise answers are short."""
    return bool(_DETAIL_RE.search(text or ""))


def is_only_detail_request(text: str) -> bool:
    """ "Explain in more detail" with no topic: it is about the question before."""
    words = re.findall(r"[^\W\d_]+", (text or "").lower())
    return wants_detail(text) and all(word in _DETAIL_FILLER for word in words)


def prepare_retrieval_query(
    text: str,
    detected_language: str,
    translator: Optional[QueryTranslator] = None,
) -> str:
    """Prepare an English-compatible query for BAAI/bge-small-en-v1.5 retrieval."""
    cleaned = (text or "").strip()
    if not cleaned or detected_language == "english":
        return cleaned

    if translator is not None:
        try:
            translated = (translator.translate_query_to_english(cleaned, detected_language) or "").strip()
            if translated:
                return translated
        except Exception:
            pass

    return fallback_medical_keywords_to_english(cleaned)
