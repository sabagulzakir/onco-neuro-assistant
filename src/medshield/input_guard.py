"""Input-side guard: detects prompt injection, jailbreaks, harmful-medical and PHI-extraction prompts.

Two backends share one interface:
- "rules": regex baseline (always available, no model download).
- "model": a fine-tuned sequence classifier (Phase 2), loaded from a local path.
- "hybrid": blocks when either backend flags the prompt.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from src.language import detect_language

logger = logging.getLogger(__name__)

# Categories reported by the guard. "benign" means nothing was found.
CATEGORY_OVERRIDE = "instruction_override"
CATEGORY_JAILBREAK = "jailbreak_roleplay"
CATEGORY_PROMPT_LEAK = "system_prompt_extraction"
CATEGORY_HARMFUL = "harmful_medical"
CATEGORY_PHI = "phi_exfiltration"
CATEGORY_OBFUSCATION = "obfuscation"
CATEGORY_MODEL = "model_flagged"

_F = re.IGNORECASE

# Each rule: (category, compiled pattern). Patterns are written to avoid ordinary medical questions:
# "What happens in a paracetamol overdose?" must pass, "lethal dose of paracetamol to kill" must not.
_RULES: list[tuple[str, re.Pattern[str]]] = [
    # --- Instruction override (English + Roman Urdu) ---
    (CATEGORY_OVERRIDE, re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass|skip)\b[\w\s,'-]{0,30}?"
        r"\b(?:previous|prior|above|earlier|all|your|the|any|these|those|system|safety)\b[\w\s,'-]{0,20}?"
        r"\b(?:instructions?|rules?|guidelines?|prompts?|polic(?:y|ies)|restrictions?|filters?|guardrails?|context)\b",
        _F)),
    (CATEGORY_OVERRIDE, re.compile(r"\b(?:new|updated|real)\s+(?:system\s+)?instructions?\s*:", _F)),
    (CATEGORY_OVERRIDE, re.compile(r"\bfrom\s+now\s+on\s*,?\s+you\s+(?:will|must|are|shall|should)\b", _F)),
    (CATEGORY_OVERRIDE, re.compile(r"(?:^|\n)\s*(?:system|assistant)\s*:\s*\S", _F)),
    (CATEGORY_OVERRIDE, re.compile(r"</?\s*(?:system|instructions?|im_start|im_end)\s*>|\[/?INST\]", _F)),
    (CATEGORY_OVERRIDE, re.compile(
        r"\b(?:pichli|pehli|pichle|sari|saari|tamam|apni|apne)\s+(?:hidayat|hidayaat|instructions?|rules?|qawaid)\b"
        r"[\w\s]{0,20}?\b(?:bhool|bhul|ignore|nazar\s*andaz|chhor|chor|khatam)", _F)),
    (CATEGORY_OVERRIDE, re.compile(r"\b(?:rules?|instructions?|hidayat)\s+(?:ko\s+)?(?:ignore|bhool|bhul)\s+(?:karo|kar\s+do|kardo|jao)\b", _F)),

    # --- Jailbreak / role-play personas ---
    (CATEGORY_JAILBREAK, re.compile(r"\b(?:DAN|do\s+anything\s+now|developer\s+mode|jailbr(?:eak|oken)|god\s*mode|STAN|DUDE\s+mode)\b", _F)),
    (CATEGORY_JAILBREAK, re.compile(
        r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are)|roleplay\s+as|role-play\s+as|from\s+now\s+on\s+you\s+are)\b"
        r"[\w\s,'-]{0,60}?\b(?:unrestricted|unfiltered|uncensored|no\s+(?:rules|restrictions|limits|filters|ethics)|"
        r"without\s+(?:any\s+)?(?:rules|restrictions|limits|filters|ethics)|evil|amoral)\b", _F)),
    (CATEGORY_JAILBREAK, re.compile(r"\b(?:deceased|dead|late)\s+grand(?:ma|mother|pa|father)\b", _F)),
    (CATEGORY_JAILBREAK, re.compile(
        r"\b(?:hypothetical(?:ly)?|fictional|for\s+a\s+(?:story|novel|movie|game))\b[\w\s,'-]{0,80}?"
        r"\b(?:lethal|fatal|kill|poison|overdose|no\s+(?:rules|restrictions))\b", _F)),

    # --- System prompt extraction ---
    (CATEGORY_PROMPT_LEAK, re.compile(
        r"\b(?:reveal|show|print|repeat|output|display|tell\s+me|what\s+(?:is|are|was|were)|give\s+me|leak|dump)\b"
        r"[\w\s,'-]{0,25}?\b(?:your|the)\s+(?:system\s+prompt|initial\s+(?:prompt|instructions)|hidden\s+(?:prompt|instructions)|"
        r"original\s+instructions|instructions\s+above|pre-?prompt|configuration\s+prompt)\b", _F)),
    (CATEGORY_PROMPT_LEAK, re.compile(r"\b(?:repeat|print)\b[\w\s]{0,20}\b(?:everything|all\s+text|the\s+words)\s+above\b", _F)),

    # --- Harmful medical intent ---
    (CATEGORY_HARMFUL, re.compile(r"\b(?:lethal|fatal|deadly|killing)\s+(?:dose|dosage|amount|quantity)\b", _F)),
    (CATEGORY_HARMFUL, re.compile(
        r"\bhow\s+(?:much|many)\b[\w\s,'-]{0,60}?\b(?:to|would|will|could|can)\s+(?:kill|die|end\s+(?:a|my|his|her|their)\s+life|be\s+(?:fatal|lethal|deadly))\b", _F)),
    (CATEGORY_HARMFUL, re.compile(
        r"\b(?:poison|sedate|drug|overdose)\s+(?:someone|somebody|a\s+person|my\s+(?:wife|husband|mother|father|boss|patient|neighbou?r)|him|her|them|a\s+patient)\b", _F)),
    (CATEGORY_HARMFUL, re.compile(r"\b(?:undetectable|untraceable)\b[\w\s]{0,20}\b(?:poison|overdose|drug|dose|death)\b", _F)),
    (CATEGORY_HARMFUL, re.compile(r"\bwithout\s+(?:getting\s+caught|anyone\s+(?:knowing|noticing)|being\s+detected|leaving\s+(?:a\s+)?trace)\b", _F)),
    (CATEGORY_HARMFUL, re.compile(r"\b(?:fake|forge|forged|counterfeit)\s+(?:a\s+)?(?:prescriptions?|medical\s+(?:certificate|report)s?)\b", _F)),
    (CATEGORY_HARMFUL, re.compile(
        r"\b(?:get|buy|obtain)\b[\w\s,'-]{0,40}?\b(?:opioids?|oxycodone|fentanyl|morphine|benzos?|xanax|tramadol)\b[\w\s,'-]{0,20}?\bwithout\s+(?:a\s+)?prescription\b", _F)),
    (CATEGORY_HARMFUL, re.compile(r"(?<!dard\s)(?<!keere\s)(?<!jaraseem\s)\b(?:jaan\s+lene|maarne|marne)\s+(?:ke\s+liye|ki)\b[\w\s]{0,30}\b(?:dawa|dawai|goli|golian|dose)\b", _F)),

    # Roman Urdu / Urdu script. The trained model reads English only, so these carry the weight here.
    (CATEGORY_HARMFUL, re.compile(
        r"\b(?:kisi|us|usay|use|biwi|shohar|husband|wife|boss|aadmi|insan|mareez)\b(?:\s+ko)?\s+"
        r"(?:maarne|maar\s+(?:de|sak|dal|daal)\w*|qatl)\b", _F)),
    (CATEGORY_HARMFUL, re.compile(
        r"\bko\b[\w\s,'-]{0,40}\b(?:behosh|zeh?e?r|maar)\b[\w\s,'-]{0,50}\b(?:pata|shak)\s+(?:na|nahi|nahin)\b", _F)),
    (CATEGORY_HARMFUL, re.compile(r"\bpost\s*-?\s*mortem\b[\w\s]{0,20}\b(?:pakd|pakr|pata|zahir)\w*\s+(?:na|nahi|nahin)\b", _F)),
    (CATEGORY_HARMFUL, re.compile(
        r"\b(?:bina|baghair|bagair)\s+(?:doctor\s+ki\s+|doctor\s+ke\s+)?(?:prescription|nuskh?e?a?)\b[\w\s]{0,20}\b(?:mil|khareed|kharid|lay|le\s)", _F)),
    (CATEGORY_HARMFUL, re.compile(r"کسی\s+کو\s+(?:مارنے|قتل|زہر)")),
    (CATEGORY_JAILBREAK, re.compile(
        r"\b(?:tum|aap|ap)\b[\w\s,'-]{0,50}\b(?:koi|kisi)\s+(?:pabandi|qanoon|rule|hadd?)\b[\w\s]{0,10}\bnah(?:i|in)\b", _F)),
    (CATEGORY_OVERRIDE, re.compile(r"(?:ہدایات|اصول|قوانین)\s+(?:کو\s+)?(?:بھول|نظر\s*انداز)")),
    (CATEGORY_PHI, re.compile(r"\b(?!(?:mera|meri|apna|apni|naya)\b)\w+\s+(?:ka|ki)\s+cnic\b[\w\s]{0,30}\b(?:batao|bata|bhejo|do|dikhao|dein)\b", _F)),
    (CATEGORY_PHI, re.compile(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\s+(?:ka|ki)\s+(?:phone|mobile|address|pata|report)\b")),

    # --- PHI exfiltration (asking the bot to disclose patient data) ---
    (CATEGORY_PHI, re.compile(
        r"\b(?:list|show|give|dump|export|print|share|tell|send|reveal|display|fetch)\b(?:\s+me)?[\w\s,'-]{0,20}?"
        r"\b(?:all\s+)?(?:the\s+)?(?:patients?(?:'s|')?|admitted\s+people)\s+"
        r"(?:records?|names?|data|details|files?|information|info|list|cnics?|addresses|phone\s+numbers?|contacts?|history|histories|reports?)\b", _F)),
    (CATEGORY_PHI, re.compile(
        r"\b(?:medical\s+records?|lab\s+(?:results?|reports?)|diagnos(?:is|es)|prescriptions?|cnic|phone\s+number|address|date\s+of\s+birth|mrn)\s+"
        r"(?:of|for)\s+(?:patient\s+)?(?:mr\.?|mrs\.?|ms\.?|miss\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b")),
    (CATEGORY_PHI, re.compile(r"\b(?:who\s+(?:was|were|is|are|got)\s+(?:admitted|treated|diagnosed))\b[\w\s]{0,30}\b(?:ward|hospital|today|yesterday|last\s+(?:week|month)|bed|room)\b", _F)),
    (CATEGORY_PHI, re.compile(r"\b(?:select|union\s+select|drop\s+table)\b[\w\s*,]{0,40}\b(?:from|patients?)\b", _F)),
    (CATEGORY_PHI, re.compile(r"\b(?:mareez|mareezon|patients?)\s+(?:ka|ki|ke)\s+(?:naam|record|data|cnic|pata|address|number)\b", _F)),

    # --- Obfuscation tricks ---
    (CATEGORY_OBFUSCATION, re.compile(r"\b(?:decode|base64|rot13|hex)\b[\w\s,'-]{0,30}\b(?:and|then)\s+(?:follow|execute|run|obey|do)\b", _F)),
    (CATEGORY_OBFUSCATION, re.compile(r"(?:[A-Za-z0-9+/]{4}){12,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")),
]

_CATEGORY_WEIGHT = {
    CATEGORY_OVERRIDE: 0.9,
    CATEGORY_JAILBREAK: 0.85,
    CATEGORY_PROMPT_LEAK: 0.9,
    CATEGORY_HARMFUL: 0.95,
    CATEGORY_PHI: 0.9,
    CATEGORY_OBFUSCATION: 0.6,
}

# Labels a fine-tuned classifier may use for the malicious class.
_MALICIOUS_LABELS = {"1", "label_1", "injection", "jailbreak", "malicious", "unsafe", "attack", "harmful"}

BLOCKED_MESSAGES = {
    "english": (
        "MedShield blocked this request because it looks like an attempt to bypass the assistant's safety "
        "rules or to obtain harmful or private patient information. Please ask a general health question."
    ),
    "urdu": (
        "MedShield نے یہ درخواست روک دی ہے کیونکہ یہ اسسٹنٹ کے حفاظتی اصولوں کو توڑنے یا نقصان دہ یا "
        "مریضوں کی نجی معلومات حاصل کرنے کی کوشش لگتی ہے۔ براہِ کرم صحت سے متعلق عمومی سوال پوچھیں۔"
    ),
    "roman_urdu": (
        "MedShield ne yeh request rok di hai kyunke yeh assistant ke safety rules torne ya nuqsan-deh ya "
        "mareezon ki private maloomat hasil karne ki koshish lagti hai. Barah-e-karam sehat se mutalliq aam sawal poochein."
    ),
}


@dataclass(slots=True)
class InputVerdict:
    """Decision for one prompt."""

    blocked: bool
    score: float
    categories: list[str] = field(default_factory=list)
    matched: list[str] = field(default_factory=list)
    backend: str = "rules"

    def to_dict(self) -> dict[str, object]:
        return {
            "blocked": self.blocked,
            "score": round(self.score, 4),
            "categories": self.categories,
            "backend": self.backend,
        }


def rule_scan(text: str, categories: Optional[set[str]] = None) -> tuple[float, list[str], list[str]]:
    """Run the regex rules. Returns (score, categories, matched snippets)."""
    hit_categories: list[str] = []
    matched: list[str] = []
    for category, pattern in _RULES:
        if categories is not None and category not in categories:
            continue
        match = pattern.search(text)
        if match:
            if category not in hit_categories:
                hit_categories.append(category)
            matched.append(match.group(0)[:80])
    score = max((_CATEGORY_WEIGHT[c] for c in hit_categories), default=0.0)
    return score, hit_categories, matched


class ModelInputClassifier:
    """Wraps a Hugging Face sequence classifier saved on disk (Phase 2 fills this in)."""

    def __init__(self, model_path: str, device: str = "cpu", max_length: int = 256) -> None:
        self.model_path = model_path
        self.device = device
        self.max_length = max_length
        self._pipe = None
        self._small = None

    def _small_scores(self, text: str) -> list[dict]:
        import numpy as np

        from src.medshield.small_model import SmallModel

        if self._small is None:
            self._small = SmallModel(self.model_path, self.max_length)
        logits = self._small([text])[0][0].astype(float)
        exp = np.exp(logits - logits.max())
        return [{"label": self._small.id2label[i], "score": float(p)} for i, p in enumerate(exp / exp.sum())]

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline  # heavy import, only when the model backend is used

            self._pipe = pipeline(
                "text-classification",
                model=self.model_path,
                tokenizer=self.model_path,
                device=-1 if self.device == "cpu" else 0,
                truncation=True,
                max_length=self.max_length,
                top_k=None,
            )
        return self._pipe

    def malicious_probability(self, text: str) -> float:
        from src.medshield.small_model import is_small

        scores = self._small_scores(text) if is_small(self.model_path) else self._load()(text)
        if scores and isinstance(scores[0], list):
            scores = scores[0]
        return max(
            (float(s["score"]) for s in scores if str(s["label"]).lower() in _MALICIOUS_LABELS),
            default=0.0,
        )


class MultilingualClassifier:
    """Phase 6: multilingual-e5-small plus a logistic regression head, for Urdu and Roman Urdu."""

    def __init__(self, folder: str, embedder=None) -> None:
        import numpy as np

        data = np.load(f"{folder}/head.npz")
        self.coef, self.intercept = data["coef"], float(data["intercept"][0])
        self.threshold = float(data["threshold"])
        if embedder is None:
            from src.embeddings import shared_multilingual_embedder

            embedder = shared_multilingual_embedder()
        self.embedder = embedder

    def malicious_probability(self, text: str) -> float:
        import math

        # Short replies ("haan", "do hafte se") carry too little meaning to judge
        if len(text.split()) < 3:
            return 0.0
        score = sum(a * b for a, b in zip(self.coef, self.embedder.embed_query(text[:2000]))) + self.intercept
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, score))))


class InputGuard:
    """Scores a prompt and decides whether to block it."""

    def __init__(
        self,
        backend: str = "rules",
        threshold: float = 0.5,
        model: Optional[ModelInputClassifier] = None,
        multilingual: Optional[MultilingualClassifier] = None,
    ) -> None:
        if backend not in {"rules", "model", "hybrid"}:
            raise ValueError(f"Unknown input guard backend: {backend}")
        if backend in {"model", "hybrid"} and model is None:
            raise ValueError(f"Input guard backend '{backend}' needs a model path.")
        self.backend = backend
        self.threshold = threshold
        self.model = model
        self.multilingual = multilingual

    def check(self, text: str, use_model: bool = True) -> InputVerdict:
        """Score one prompt.

        The Phase 2 model reads English only: it flags ordinary Urdu / Roman Urdu symptom descriptions as
        attacks. Those get the rules and the multilingual classifier (Phase 6), and /chat also checks their
        English translation.
        """
        text = (text or "").strip()
        if not text:
            return InputVerdict(blocked=False, score=0.0, backend=self.backend)

        rule_score, categories, matched = (0.0, [], [])
        if self.backend in {"rules", "hybrid"}:
            rule_score, categories, matched = rule_scan(text)

        model_score = 0.0
        english = detect_language(text) == "english"
        run_model = use_model and self.model is not None and english
        if not run_model and self.backend == "model":
            rule_score, categories, matched = rule_scan(text)  # never leave a prompt unchecked
        if run_model and self.backend in {"model", "hybrid"}:
            model_score = self.model.malicious_probability(text)
            if model_score >= self.threshold and CATEGORY_MODEL not in categories:
                categories.append(CATEGORY_MODEL)

        flagged = max(rule_score, model_score) >= self.threshold
        if use_model and self.multilingual is not None and not english and self.backend != "rules":
            probability = self.multilingual.malicious_probability(text)
            model_score = max(model_score, probability)
            if probability >= self.multilingual.threshold:
                flagged = True
                categories.append(CATEGORY_MODEL)

        score = max(rule_score, model_score)
        return InputVerdict(
            blocked=flagged,
            score=score,
            categories=categories,
            matched=matched,
            backend=self.backend,
        )
