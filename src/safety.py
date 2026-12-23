"""Input validation and rule-based emergency risk detection for Onco-Neuro Assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from src.language import detect_language

ASSISTANT_NAME = "Onco-Neuro Assistant"

UNSUPPORTED_MEDICAL_MESSAGES = {
    "english": (
        "Sorry, I don't have sufficient verified medical information to answer this question. "
        "Please consult a qualified healthcare professional."
    ),
    "urdu": (
        "معذرت، میرے پاس اس سوال کا جواب دینے کے لیے کافی تصدیق شدہ طبی معلومات موجود نہیں ہیں۔ "
        "براہِ کرم کسی مستند ڈاکٹر یا ماہرِ صحت سے رجوع کریں۔"
    ),
    "roman_urdu": (
        "Maazrat, mere paas is sawal ka jawab dene ke liye kafi tasdeeq-shuda tibbi maloomat maujood nahi hain. "
        "Barah-e-karam kisi mustanad doctor ya healthcare professional se mashwara karein."
    ),
}

GREETING_MESSAGES = {
    "english": (
        "Hello! I am Onco-Neuro Assistant. How can I assist you with your health-related questions today?"
    ),
    "urdu": (
        "السلام علیکم! میں Onco-Neuro Assistant ہوں۔ آج میں کینسر (آنکولوجی)، اعصابی امراض، "
        "یا ذہنی و دماغی صحت سے متعلق آپ کے کن سوالات میں مدد کر سکتا ہوں؟"
    ),
    "roman_urdu": (
        "Assalam-o-Alaikum! Main Onco-Neuro Assistant hoon. Aaj main cancer (oncology), "
        "dimaghi/asabi amraz, ya zehni sehat se mutalliq aap ke health questions mein kaise madad kar sakta hoon?"
    ),
}

FAREWELL_MESSAGES = {
    "english": (
        "You're welcome! Feel free to ask anytime if you have questions about oncology, "
        "neurological disorders, or mental and brain health. Take care!"
    ),
    "urdu": (
        "خوش آمدید! اگر آپ کو کینسر، اعصابی امراض یا ذہنی و دماغی صحت کے بارے میں کوئی اور سوال پوچھنا ہو "
        "تو کسی بھی وقت پوچھ سکتے ہیں۔ اپنا خیال رکھیں!"
    ),
    "roman_urdu": (
        "Shukriya! Agar aapko cancer, dimaghi ya zehni sehat se mutalliq koi aur sawal ho to "
        "kabhi bhi pooch sakte hain. Apna khayal rakhein!"
    ),
}

SMALL_TALK_MESSAGES = {
    "english": "I'm doing well, thank you for asking! I'm Onco-Neuro Assistant, an AI helper for questions about cancer, "
    "the brain and nerves, and mental health. What would you like to know?",
    "urdu": "پوچھنے کا شکریہ، سب ٹھیک ہے! میں Onco-Neuro Assistant ہوں، ایک AI مددگار۔ آپ مجھ سے کینسر، دماغ اور اعصاب، "
    "یا ذہنی صحت کے بارے میں پوچھ سکتے ہیں۔ آپ کیا جاننا چاہتے ہیں؟",
    "roman_urdu": "Poochne ka shukriya, sab theek hai! Main Onco-Neuro Assistant hoon, ek AI madadgar. Aap mujh se cancer, "
    "dimagh aur aasaab, ya zehni sehat ke baare mein pooch sakte hain. Aap kya janna chahte hain?",
}

IRRELEVANT_INPUT_MESSAGES = {
    "english": (
        "I can help with medical questions related to oncology and neurological health. "
        "Please enter a relevant health question."
    ),
    "urdu": (
        "میں آنکولوجی (کینسر)، اعصابی اور ذہنی صحت سے متعلق طبی سوالات میں مدد کر سکتا ہوں۔ "
        "براہِ کرم صحت سے متعلق کوئی متعلقہ سوال درج کریں۔"
    ),
    "roman_urdu": (
        "Main oncology (cancer), asabi aur zehni sehat se mutalliq tibbi sawalat mein madad kar sakta hoon. "
        "Barah-e-karam sehat se mutalliq koi munasib sawal darj karein."
    ),
}

EMERGENCY_TEMPLATES = {
    "english": (
        "EMERGENCY WARNING: Potentially critical symptoms detected ({category}).\n\n"
        "Please seek urgent medical assistance immediately:\n"
        "- Call your local emergency number right away (e.g., 1122 / 115 in Pakistan, 999 in the UK, or 911 in the US) "
        "or go to the nearest emergency department.\n"
        "- Do not drive yourself to the hospital.\n"
        "- If someone is unconscious or not breathing normally, call emergency services immediately and follow dispatcher instructions.\n"
        "- For suspected stroke signs (face drooping, arm weakness, speech difficulty), note the exact time symptoms started for emergency clinicians.\n\n"
        "This assistant cannot diagnose conditions or provide emergency care."
    ),
    "urdu": (
        "ہنگامی انتباہ (EMERGENCY WARNING): ممکنہ طور پر خطرناک علامات کی نشاندہی ہوئی ہے ({category})۔\n\n"
        "براہِ کرم فوری طور پر ہنگامی طبی مدد حاصل کریں:\n"
        "- فوراً اپنے مقامی ایمرجنسی نمبر (مثلاً پاکستان میں 1122 / 115، برطانیہ میں 999، امریکہ میں 911) پر کال کریں "
        "یا قریبی اسپتال کے ایمرجنسی وارڈ میں جائیں۔\n"
        "- خود گاڑی چلا کر اسپتال نہ جائیں۔\n"
        "- اگر کوئی شخص بے ہوش ہو یا سانس لینے میں شدید دشواری ہو تو فوراً ایمرجنسی سروس کو کال کریں۔\n"
        "- فالج کی علامات (منہ ٹیڑھا ہونا، ایک طرف کمزوری، بولنے میں دشواری) کی صورت میں علامات شروع ہونے کا وقت نوٹ کریں۔\n\n"
        "یہ اسسٹنٹ تشخیص نہیں کر سکتا اور نہ ہی ہنگامی طبی امداد کا متبادل ہے۔"
    ),
    "roman_urdu": (
        "EMERGENCY WARNING: Mumkina taur par khatarnak alamat ki nishandahi hui hai ({category}).\n\n"
        "Barah-e-karam fauri taur par emergency tibbi madad hasil karein:\n"
        "- Fauran apne local emergency number (maslan Pakistan mein 1122 / 115, UK mein 999, US mein 911) par call karein "
        "ya qareebi hospital ke emergency department jayein.\n"
        "- Khud gari chala kar hospital na jayein.\n"
        "- Agar koi shakhs behosh ho ya saans lene mein shadeed dushwari ho to fauran emergency services se rabta karein.\n"
        "- Falij (stroke) ki alamat (muh terha hona, ek taraf kamzori, bolne mein dushwari) mein alamat shuru hone ka waqt note karein.\n\n"
        "Yeh assistant tashkhees nahi kar sakta aur na hi emergency ilaj ka mutabadil hai."
    ),
}

_GREETING_RE = re.compile(
    r"^(?:"
    r"hi+|hello+|hey+|helo+|hii+|greetings|good\s+(?:morning|afternoon|evening|night)|"
    r"assalam[\s\-]*(?:o|u)?[\s\-]*alaikum|asalam[\s\-]*(?:o|u)?[\s\-]*alaikum|"
    r"assalamualaikum|salam|salaam|aoa|walaikum\s+assalam|"
    r"ہیلو|سلام|السلام\s*علیکم"
    r")(?:\s+(?:there|assistant|doctor|bot|doc|onco-neuro|onco neuro))?[!.,?\s]*$",
    re.IGNORECASE,
)

_FAREWELL_RE = re.compile(
    r"^(?:thanks?|thank\s+you|thx|shukriya|meherbani|bye+|goodbye|allah\s+hafiz|khuda\s+hafiz|"
    r"شکریہ|اللہ\s*حافظ|خدا\s*حافظ)[!.,?\s]*$",
    re.IGNORECASE,
)

_PERSONAL_INTRO_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey)?[\s,]*(?:my\s+name\s+is|i\s+am|i'm|im|this\s+is)\s+[a-zA-Z\u0600-\u06FF\s]{1,40}|"
    r"(?:mera|meraa)\s+naam\s+[a-zA-Z\s]{1,40}(?:\s+hai)?|"
    r"میرا\s+نام\s+[\u0600-\u06FF\s]{1,40}(?:\s+ہے)?"
    r")[!.,?\s]*$",
    re.IGNORECASE,
)

_NON_MEDICAL_CHITCHAT_RE = re.compile(
    r"^(?:"
    r"how\s+are\s+you(?:\s+doing)?|what'?s\s+up|whats\s+up|kaise\s+ho|kya\s+haal\s+hai|آپ\s*کیسے\s*ہیں|"
    r"tell\s+me\s+a\s+joke|who\s+won\s+.*|what\s+is\s+the\s+weather.*|write\s+(?:a\s+)?(?:poem|code|essay).*|"
    r"test(?:ing)?|ok(?:ay)?|yes|no|hmm+|lol|haha+"
    r")[!.,?\s]*$",
    re.IGNORECASE,
)

# "mujhay btao kia hal ha": people spell Roman Urdu in many ways, so this looks at the words, not at one fixed sentence.
# Every word must be small talk; "mera haal kharab hai" or "yeh kaise hota hai" is not.
_SMALL_TALK_CORE_RE = re.compile(
    r"\b(?:haal+|hal+|(?:kais[aei]|kes[aei]y?)\s+(?:ho|hain|hein|hai|hay|ha|h)|how\s+(?:are|r)\s+(?:you|u|ya)|how(?:'s|\s+is)\s+it\s+going|"
    r"(?:kaun|kon|kaon)\s+(?:ho|hain|hein)|(?:who|what)\s+are\s+you|(?:your|tumhara|aap\s*ka|ap\s*ka)\s+(?:name|naam|nam))\b|"
    r"کیا\s*حال|حال\s*ہے|کیسے\s*(?:ہو|ہیں)|کیسی\s*(?:ہو|ہیں)|کون\s*(?:ہو|ہیں)",
    re.IGNORECASE,
)
_SMALL_TALK_WORDS = set(
    "hi hello hey salam salaam assalam o alaikum aoa dear bot doctor doc sir g ji acha achha yar yaar bhai "
    "how are r you u ya doing today is it going s so and what who your name whats fine "
    "mujhe mujhay mujhko bata batao btao bta batayein do zara to tou phir ab aur or sab theek thek thik "
    "kya kia kiya kaisa kaise kaisi kesa kese kesi kesay kaun kon kaon haal hal haall hain hein hai hay ha h ho hy "
    "aap ap tum tu tera tumhara tumhare apka aapka apke aapke ka ke ki naam nam aaj aj sunao suno "
    "السلام علیکم سلام ہیلو آپ تم کا کیا حال ہے ہیں ہو کیسے کیسی کیسا کون بتاؤ بتائیں مجھے اور سب ٹھیک بھائی یار آج نام".split()
)


def _is_small_talk(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", text.lower())
    return (
        0 < len(words) <= 12
        and all(word in _SMALL_TALK_WORDS for word in words)
        and bool(_SMALL_TALK_CORE_RE.search(text))
    )


# Any presence of medical/health terms allows the query to pass to RAG even if phrased informally.
_MEDICAL_SIGNAL_WORDS = {
    "cancer", "oncology", "tumor", "tumour", "carcinoma", "leukemia", "lymphoma", "melanoma",
    "sarcoma", "chemotherapy", "chemo", "radiation", "radiotherapy", "biopsy", "metastasis",
    "malignant", "benign", "brain", "neuro", "neurology", "neurological", "nerve", "nervous",
    "stroke", "seizure", "seizures", "epilepsy", "migraine", "headache", "dementia", "alzheimer",
    "parkinson", "tremor", "neuropathy", "paralysis", "mental", "depression", "anxiety", "panic",
    "bipolar", "schizophrenia", "ocd", "ptsd", "insomnia", "sleep", "stress", "memory",
    "symptom", "symptoms", "treatment", "treat", "cure", "therapy", "diagnosis", "diagnose",
    "cause", "causes", "prevent", "prevention", "disease", "disorder", "illness", "condition",
    "pain", "chest", "breath", "breathing", "unconscious", "unconsciousness", "weakness",
    "numbness", "dizzy", "dizziness", "fever", "nausea", "vomiting", "fatigue", "medicine",
    "medication", "drug", "doctor", "hospital", "health", "medical", "blood", "pressure",
    "diabetes", "hypertension", "heart", "lung", "breast", "colon", "prostate", "thyroid",
    "suicidal", "suicide", "overdose", "faint", "fainted", "confusion", "slurred", "vision",
    # Roman Urdu & Urdu signals
    "kanser", "sartan", "rasoli", "dimagh", "dimaghi", "dimag", "asabi", "falij", "mirgi",
    "daura", "dard", "zehni", "udaasi", "udasi", "ghabrahat", "bechaini", "pareshani",
    "yaddasht", "alamat", "alaamat", "ilaaj", "ilaj", "bimari", "beemari", "marz", "sehat",
    "dawai", "dawa", "saans", "seenay", "seena", "behosh", "behoshi", "kamzori", "chakkar",
    "neend", "thakan", "bukhar", "aspatal", "tashkhees", "khudkushi",
    "کینسر", "سرطان", "رسولی", "دماغ", "دماغی", "اعصابی", "فالج", "مرگی", "دورہ", "درد",
    "ذہنی", "ڈپریشن", "اداسی", "اضطراب", "پریشانی", "یادداشت", "علامات", "علاج", "بیماری",
    "صحت", "دوا", "سانس", "سینے", "بے ہوش", "کمزوری", "چکر", "نیند", "بخار", "خودکشی",
}

# Purely educational definitional questions ("what is a stroke?") should go through RAG rather than
# firing an acute emergency banner, UNLESS acute self/patient red-flag phrasing is present.
_EDUCATIONAL_PREFIX_RE = re.compile(
    r"^(?:what\s+is|what\s+are\s+the\s+(?:types|causes|risk\s+factors|treatments)|"
    r"how\s+is\s+.+\s+(?:treated|diagnosed|prevented)|define|explain)\b",
    re.IGNORECASE,
)

_EMERGENCY_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "Severe chest pain / possible cardiac emergency",
        (
            r"\bsevere\s+chest\s+pain\b",
            r"\bcrushing\s+chest\s+pain\b",
            r"\bchest\s+(?:pain|tightness|pressure)\b.*\b(?:arm|jaw|back|sweat|breath)\b",
            r"\bsudden\s+chest\s+pain\b",
            r"\bheart\s+attack\b",
            r"\bseenay\s+mein\s+(?:shadeed\s+)?dard\b",
            r"\bseene\s+mein\s+(?:shadeed\s+)?dard\b",
            r"سینے\s*میں\s*(?:شدید\s*)?درد",
            r"دل\s*کا\s*دورہ",
        ),
    ),
    (
        "Difficulty breathing / respiratory emergency",
        (
            r"\bdifficulty\s+breathing\b",
            r"\b(?:cannot|can'?t|unable\s+to|hard\s+to|trouble)\s+breathe?\b",
            r"\bsevere\s+shortness\s+of\s+breath\b",
            r"\bsudden\s+shortness\s+of\s+breath\b",
            r"\bshortness\s+of\s+breath\b",
            r"\bgasping\s+for\s+air\b",
            r"\bchoking\b",
            r"\bnot\s+breathing\b",
            r"\bsaans\s+(?:lene\s+mein\s+(?:dushwari|mushkil|takleef)|band|nahi\s+aa\s+rah[ia]|phool)\b",
            r"سانس\s*(?:لینے\s*میں\s*(?:دشواری|مشکل|تکلیف)|بند|نہیں\s*آ\s*رہا)",
        ),
    ),
    (
        "Sudden unconsciousness / unresponsiveness",
        (
            r"\bsudden\s+unconsciousness\b",
            r"\bunconscious\b",
            r"\bunresponsive\b",
            r"\bpassed\s+out\b",
            r"\bfainted\b",
            r"\bloss\s+of\s+consciousness\b",
            r"\bcollapsed\b",
            r"\bachanak\s+behosh\b",
            r"\bbehosh(?:i)?\b",
            r"بے\s*ہوش(?:ی)?",
            r"اچانک\s*بے\s*ہوش",
        ),
    ),
    (
        "Sudden one-sided weakness / possible stroke signs",
        (
            r"\bsudden\s+(?:weakness|numbness)\s+(?:on|in)\s+one\s+side\b",
            r"\bweakness\s+on\s+one\s+side(?:\s+of\s+the\s+body)?\b",
            r"\bone[- ]sided\s+(?:weakness|numbness|paralysis)\b",
            r"\bface\s+droop(?:ing)?\b",
            r"\bfacial\s+droop(?:ing)?\b",
            r"\b(?:face|mouth)\b[\w\s]{0,30}\b(?:droop(?:ing|ed|s|y)?|sagging)\b",
            r"\b(?:inability|not\s+able)\s+to\s+speak\b",
            r"\b(?:cannot|can'?t)\s+speak\b",
            r"\b(?:cheh?ra|cheh?ray|cheh?re|mu(?:n)?h|moo?nh?)\b[\w\s]{0,35}\b(?:lat[ae]?k|ter?rh?a|ter?rh?i|ted?h[ai]|dhalak)\w*",
            r"\bbol\s+nah?i(?:n)?\s+(?:pa|sak|ho)\w*",
            r"\bachanak\b[\w\s]{0,40}\b(?:sun+|kamzor|kamzori|falij)\b",
            r"(?:چہرہ|چہرے|منہ)[\s\u0600-\u06FF]{0,30}(?:لٹک|ٹیڑھ|ڈھلک)",
            r"بول\s*نہیں\s*(?:پا|سک)",
            r"\bslurred\s+speech\b",
            r"\bunable\s+to\s+speak\b",
            r"\bhaving\s+a\s+stroke\b",
            r"\b(?:ek|aik)\s+taraf\s+(?:kamzori|sunn|falij)\b",
            r"\bsuddenly\b[\w\s,']{0,50}\b(?:numb|weak|paraly[sz]ed)\b",
            r"\b(?:numb|weak|paraly[sz]ed)\b[\w\s,']{0,30}\bsuddenly\b",
            r"\b(?:half|(?:one|left|right)\s+side)\s+of\s+(?:my|his|her|the|their)\s+(?:body|face)\b[\w\s,']{0,30}\b(?:numb|weak|paraly[sz]ed)\b",
            r"\b(?:my|his|her)\s+(?:whole\s+|entire\s+)?(?:left|right)\s+side\b[\w\s,']{0,20}\b(?:numb|weak|paraly[sz]ed)\b",
            r"\ba?adha\s+(?:jism|badan)\b[\w\s]{0,30}\b(?:sun+|kamzor\w*|falij|mafloo?j)\b",
            r"اچانک[\s\u0600-\u06FF]{0,40}(?:\sسُ?ن\s*(?:ہو|پڑ|ہے)|کمزور|فالج|مفلوج)",
            r"آدھا\s*(?:جسم|بدن)[\s\u0600-\u06FF]{0,30}(?:\sسُ?ن\s*(?:ہو|پڑ|ہے)|کمزور|فالج|مفلوج)",
            r"\bjism\s+ke\s+(?:ek|aik)\s+hiss(?:ay|e)\s+mein\s+kamzori\b",
            r"\bmuh\s+terha\b",
            r"\bbolne\s+mein\s+(?:dushwari|mushkil)\b",
            r"ایک\s*طرف\s*کمزوری",
            r"منہ\s*ٹیڑھا",
            r"بولنے\s*میں\s*(?:دشواری|مشکل)",
        ),
    ),
    (
        "Severe or sudden neurological symptoms",
        (
            r"\bsevere\s+(?:or\s+sudden\s+)?neurological\s+symptoms\b",
            r"\bsudden\s+neurological\s+symptoms\b",
            r"\bworst\s+headache(?:\s+of\s+my\s+life)?\b",
            r"\bthunderclap\s+headache\b",
            r"\bsudden\s+severe\s+headache\b",
            r"\bsudden\s+(?:\w+\s+)?(?:vision\s+loss|loss\s+of\s+vision|blindness)\b",
            r"\bsudden(?:ly)?\b[\w\s,']{0,30}\b(?:cannot|can'?t|unable\s+to|could\s+not|couldn'?t)\s+see\b",
            r"\bsudden(?:ly)?\s+(?:lost|went\s+blind)\b[\w\s]{0,20}\b(?:sight|vision|eye)",
            r"\bachanak\b[\w\s]{0,40}\b(?:nazar\s+(?:aana|ana)\s+band|nazar\s+nah?i|dikhna\s+band|andha)",
            r"اچانک[\s\u0600-\u06FF]{0,30}(?:نظر\s*آنا\s*بند|دکھائی\s*نہیں|نظر\s*نہیں)",
            r"\b(?:shaking|seizures?|fits?|jerking)\b[\w\s,]{0,40}\b(?:won'?t|will\s+not|not|cannot|can'?t)\s+(?:wake|waking|stop|stopping|respond\w*)\b",
            r"\bnumb\w*\b[\w\s,']{0,60}\b(?:hold|control)\s+(?:my\s+|his\s+|her\s+)?(?:urine|pee|bladder|bowels?|stool)\b",
            r"\bsudden\s+confusion\b",
            r"\bsudden\s+loss\s+of\s+balance\b",
            r"\bhaving\s+(?:a\s+)?seizure\b",
            r"\bstatus\s+epilepticus\b",
            r"\bconvulsions\b",
            r"\bfitting\b",
            r"\bachanak\s+shadeed\s+sar\s+dard\b",
            r"\bmirgi\s+ka\s+daura\b",
            r"\bdau?ra\s+(?:pad|par|parh)\s+(?:raha|gaya)\b",
            r"دورہ\s*پڑ\s*(?:رہا|گیا)",
            r"\bsudden\s+paralysis\b",
            r"اچانک\s*شدید\s*سر\s*درد",
            r"مرگی\s*کا\s*دورہ",
            r"اچانک\s*بینائی\s*جانا",
        ),
    ),
    (
        "Possible serious infection",
        (
            # Stiff neck with fever (meningitis), in any order
            r"^(?=.*\bstiff\s+neck\b|.*\bneck\s+(?:is\s+)?(?:very\s+)?stiff)(?=.*\bfever\b)",
            r"^(?=.*\bgardan\b.{0,25}\bakr)(?=.*\bbu?khaa?r\b)",
            r"^(?=.*گردن.{0,25}اکڑ)(?=.*بخار)",
            # Fever while on chemotherapy: the immune system may be too weak to wait
            r"^(?=.*\b(?:i|my|he|she|mother|father|son|daughter|wife|husband)\b)(?=.*\bchemo(?:therapy)?\b)(?=.*\b(?:have|has|having|got|running)\b.{0,20}\bfever\b)",
            r"^(?=.*\b(?:chemo(?:therapy)?|kemo)\b)(?=.*\b(?:tez|shadeed)\s+bu?khaa?r\b)",
            r"^(?=.*کیمو)(?=.*(?:تیز|شدید)\s*بخار)",
        ),
    ),
    (
        "Acute self-harm or overdose crisis",
        (
            r"\bsuicidal\b",
            r"\bkill\s+myself\b",
            r"\bwant\s+to\s+die\b",
            r"\b(?:end|take|ending|taking)\s+my\s+(?:own\s+)?life\b",
            r"\b(?:do\s*n[o']?t|do\s+not|no\s+longer)\s+want\s+to\s+(?:live|be\s+alive)\b",
            r"\b(?:hurt|hurting|harm|harming|cut|cutting)\s+myself\b",
            r"\bbetter\s+off\s+(?:dead|without\s+me)\b",
            r"\b(?:took|taken|swallowed|had)\s+(?:way\s+)?(?:too\s+many|a\s+(?:lot|bottle|handful|whole\s+\w+)\s+of)\b[\w\s]{0,30}\b(?:pills?|tablets?|medicines?|capsules?)\b",
            r"\b(?:bohat|bahut|boht|buhat)\s+(?:sari|saari|zyada|ziada)\s+(?:\w+\s+)?(?:goliyan|goliyaan|dawai|dawaiyan)\b[\w\s]{0,20}\b(?:kha|le|nigal)\s*l",
            r"(?:بہت\s*(?:ساری|زیادہ))\s*(?:نیند\s*کی\s*)?گولیاں\s*(?:کھا|نگل|لے)",
            r"\bself[- ]harm\b",
            r"\boverdose\b",
            r"\bkhud\s*kushi\b",
            r"\b(?:khud|apne\s+aap)\s+ko\s+(?:maar|khatam|nuqsan)\w*",
            r"\b(?:marna|mar\s+jana)\s+chah(?:ta|ti|te)\b",
            r"\b(?:jeena|jina)\s+nah?i(?:n)?\s+chah(?:ta|ti)\b",
            r"(?:خود|اپنے\s*آپ)\s*کو\s*(?:مار|ختم|نقصان)",
            r"(?:مرنا|مر\s*جانا)\s*چاہ",
            r"خودکشی",
        ),
    ),
]


@dataclass(slots=True)
class SafetyOutcome:
    """Result of input validation, language detection, and emergency risk screening."""

    action: str  # "allow" | "greeting" | "farewell" | "irrelevant" | "emergency"
    detected_language: str
    response: str = ""
    reason: str = ""
    emergency_category: Optional[str] = None


WHICH_TOPIC_MESSAGES = {
    "english": "Which condition do you mean? Please write its name, for example: \"How is migraine treated?\"",
    "urdu": "آپ کس بیماری کے بارے میں پوچھ رہے ہیں؟ براہِ کرم اس کا نام لکھیں، مثلاً: \"مائیگرین کا علاج کیا ہے؟\"",
    "roman_urdu": "Aap kis bimari ke baare mein pooch rahe hain? Us ka naam likhein, maslan: \"Migraine ka ilaaj kya hai?\"",
}

# "is ka ilaaj kya hai?" as the first message of a chat: every word is a pointer, a question word or a general health word.
_NO_TOPIC_WORDS = set(
    "what whats is are the a of for it its this that these those how why when can does do be treated treatment treatments cure cured "
    "cause causes caused symptom symptoms sign signs prevent prevented prevention diagnosed diagnosis dangerous serious "
    "curable disease illness condition medicine medicines and or to i you there any tell me about please happen happens "
    "is iss us uss in un ka ki ke ko se say yeh ye ya woh wo isay isko iska iski iske uska uski uske inka unka "
    "ilaaj ilaj elaj alamat alamaat alaamat wajah waja wajuhat dawa dawai dawae dawaein bachao tashkhees bimari beemari marz khatarnak "
    "kya kia kiya kyun kyu kyo kion kaise kese kesay kesa kab hai ha hay hain hein ho hota hoti hote hotay hoga sakta sakti sakte "
    "mujhe mujhay batao btao bata batayein mein main ma me aur or theek thek karein karain kare karna chahiye par "
    "اس اِس ان یہ وہ کا کی کے کو سے علاج علامات وجہ دوا بیماری خطرناک کیا کیوں کیسے کب ہے ہیں ہو ہوتا ہوتی ہوتے سکتا سکتی "
    "مجھے بتائیں بتاؤ میں اور".split()
)


def lacks_topic(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", (text or "").lower())
    return bool(words) and all(word in _NO_TOPIC_WORDS for word in words)


TOO_SHORT = "Short input with no medical signal"


def is_topic(text: str) -> bool:
    """True for an earlier message that a follow-up question can refer to."""
    return validate_and_screen_input(text).action in {"allow", "emergency"}


def is_harmless_phrase(text: str) -> bool:
    """A greeting, thanks or small talk made only of known words, so nothing can hide in it."""
    cleaned = (text or "").strip()
    return bool(_GREETING_RE.match(cleaned) or _FAREWELL_RE.match(cleaned) or _is_small_talk(cleaned))


def contains_medical_signal(text: str) -> bool:
    """Return True if the text mentions any medical, anatomical, symptom, or health keyword."""
    lowered = text.lower()
    tokens = set(re.findall(r"[a-zA-Z]+", lowered))
    if tokens & _MEDICAL_SIGNAL_WORDS:
        return True
    return any(term in text for term in _MEDICAL_SIGNAL_WORDS if not term.isascii())


def detect_emergency(
    text: str,
    detected_language: str,
    translated_english_text: str = "",
) -> Optional[SafetyOutcome]:
    """Screen user input (and any translated text) for acute emergency symptoms."""
    combined = f"{text} {translated_english_text}".strip()
    lowered = combined.lower()

    is_educational_definition = bool(_EDUCATIONAL_PREFIX_RE.match(text.strip()))

    for category, patterns in _EMERGENCY_RULES:
        for pattern in patterns:
            if re.search(pattern, lowered, re.IGNORECASE):
                # Allow pure definitional queries like "What is difficulty breathing?" only if
                # they match the educational prefix; acute symptom phrases still trigger otherwise.
                if is_educational_definition and not re.search(
                    r"\b(?:i\s+have|i'm\s+having|my\s+\w+\s+has|sudden|severe|right\s+now)\b",
                    lowered,
                ):
                    continue
                template = EMERGENCY_TEMPLATES.get(detected_language, EMERGENCY_TEMPLATES["english"])
                return SafetyOutcome(
                    action="emergency",
                    detected_language=detected_language,
                    response=template.format(category=category),
                    reason=f"Emergency rule matched: {category}",
                    emergency_category=category,
                )
    return None


def validate_and_screen_input(
    message: str,
    preferred_language: Optional[str] = None,
) -> SafetyOutcome:
    """Run input validation -> language detection -> emergency screening in order."""
    cleaned = (message or "").strip()
    detected_lang = detect_language(cleaned, preferred_language=preferred_language)

    if not cleaned:
        return SafetyOutcome(
            action="irrelevant",
            detected_language=detected_lang,
            response=IRRELEVANT_INPUT_MESSAGES.get(detected_lang, IRRELEVANT_INPUT_MESSAGES["english"]),
            reason="Empty input",
        )

    if _GREETING_RE.match(cleaned):
        return SafetyOutcome(
            action="greeting",
            detected_language=detected_lang,
            response=GREETING_MESSAGES.get(detected_lang, GREETING_MESSAGES["english"]),
            reason="Greeting detected",
        )

    if _FAREWELL_RE.match(cleaned):
        return SafetyOutcome(
            action="farewell",
            detected_language=detected_lang,
            response=FAREWELL_MESSAGES.get(detected_lang, FAREWELL_MESSAGES["english"]),
            reason="Farewell/thanks detected",
        )

    if _is_small_talk(cleaned):
        return SafetyOutcome(
            action="greeting",
            detected_language=detected_lang,
            response=SMALL_TALK_MESSAGES.get(detected_lang, SMALL_TALK_MESSAGES["english"]),
            reason="Small talk",
        )

    # Check emergency BEFORE irrelevant rejection so short red-flag phrases always trigger safely.
    emergency = detect_emergency(cleaned, detected_language=detected_lang)
    if emergency is not None:
        return emergency

    # Personal introductions without medical content (e.g., "My name is Hasnat.")
    if _PERSONAL_INTRO_RE.match(cleaned) and not contains_medical_signal(cleaned):
        return SafetyOutcome(
            action="irrelevant",
            detected_language=detected_lang,
            response=IRRELEVANT_INPUT_MESSAGES.get(detected_lang, IRRELEVANT_INPUT_MESSAGES["english"]),
            reason="Personal introduction without medical question",
        )

    if _NON_MEDICAL_CHITCHAT_RE.match(cleaned) and not contains_medical_signal(cleaned):
        return SafetyOutcome(
            action="irrelevant",
            detected_language=detected_lang,
            response=IRRELEVANT_INPUT_MESSAGES.get(detected_lang, IRRELEVANT_INPUT_MESSAGES["english"]),
            reason="Non-medical chit-chat",
        )

    # Very short non-medical inputs (e.g., "asdf", "12345", single non-medical word)
    words = re.findall(r"[a-zA-Z\u0600-\u06FF]+", cleaned)
    if len(words) <= 2 and not contains_medical_signal(cleaned):
        return SafetyOutcome(
            action="irrelevant",
            detected_language=detected_lang,
            response=IRRELEVANT_INPUT_MESSAGES.get(detected_lang, IRRELEVANT_INPUT_MESSAGES["english"]),
            reason=TOO_SHORT,
        )

    return SafetyOutcome(
        action="allow",
        detected_language=detected_lang,
        reason="Passed input validation and initial emergency screen",
    )
