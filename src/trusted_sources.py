"""Trusted medical source extractor and chunker for WHO, NHS, and MedlinePlus pages."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import requests
from bs4 import BeautifulSoup

from src.dataset import MedQuADRecord, chunk_medical_text, clean_medical_text, save_records_jsonl

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "OncoNeuroAssistant/1.0 (Medical Education RAG)"
    )
}


@dataclass(frozen=True, slots=True)
class TrustedSourceSpec:
    """Metadata specification for a curated WHO, NHS, or MedlinePlus medical page."""

    doc_id: str
    source: str
    title: str
    focus: str
    domain_group: str
    url: str


TRUSTED_SOURCE_SPECS: tuple[TrustedSourceSpec, ...] = (
    # World Health Organization (WHO)
    TrustedSourceSpec(
        doc_id="who_cancer",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Cancer",
        focus="Cancer",
        domain_group="Cancer & Oncology",
        url="https://www.who.int/news-room/fact-sheets/detail/cancer",
    ),
    TrustedSourceSpec(
        doc_id="who_breast_cancer",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Breast Cancer",
        focus="Breast Cancer",
        domain_group="Cancer & Oncology",
        url="https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
    ),
    TrustedSourceSpec(
        doc_id="who_lung_cancer",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Lung Cancer",
        focus="Lung Cancer",
        domain_group="Cancer & Oncology",
        url="https://www.who.int/news-room/fact-sheets/detail/lung-cancer",
    ),
    TrustedSourceSpec(
        doc_id="who_epilepsy",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Epilepsy",
        focus="Epilepsy",
        domain_group="Neurological Disorders",
        url="https://www.who.int/news-room/fact-sheets/detail/epilepsy",
    ),
    TrustedSourceSpec(
        doc_id="who_dementia",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Dementia",
        focus="Dementia",
        domain_group="Neurological Disorders",
        url="https://www.who.int/news-room/fact-sheets/detail/dementia",
    ),
    TrustedSourceSpec(
        doc_id="who_headache",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Headache Disorders",
        focus="Headache Disorders & Migraine",
        domain_group="Neurological Disorders",
        url="https://www.who.int/news-room/fact-sheets/detail/headache-disorders",
    ),
    TrustedSourceSpec(
        doc_id="who_mental_health",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Mental Health",
        focus="Mental Health",
        domain_group="Mental & Brain Health",
        url="https://www.who.int/news-room/fact-sheets/detail/mental-health-strengthening-our-response",
    ),
    TrustedSourceSpec(
        doc_id="who_depression",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Depressive Disorder (Depression)",
        focus="Depression",
        domain_group="Mental & Brain Health",
        url="https://www.who.int/news-room/fact-sheets/detail/depression",
    ),
    TrustedSourceSpec(
        doc_id="who_anxiety",
        source="World Health Organization (WHO)",
        title="WHO Fact Sheet: Anxiety Disorders",
        focus="Anxiety Disorders",
        domain_group="Mental & Brain Health",
        url="https://www.who.int/news-room/fact-sheets/detail/anxiety-disorders",
    ),
    # NHS (National Health Service)
    TrustedSourceSpec(
        doc_id="nhs_cancer",
        source="NHS (National Health Service)",
        title="NHS Health A-Z: Cancer",
        focus="Cancer",
        domain_group="Cancer & Oncology",
        url="https://www.nhs.uk/conditions/cancer/",
    ),
    TrustedSourceSpec(
        doc_id="nhs_brain_tumours",
        source="NHS (National Health Service)",
        title="NHS Health A-Z: Brain Tumours",
        focus="Brain Tumors",
        domain_group="Cancer & Oncology",
        url="https://www.nhs.uk/conditions/brain-tumours/",
    ),
    TrustedSourceSpec(
        doc_id="nhs_stroke",
        source="NHS (National Health Service)",
        title="NHS Health A-Z: Stroke",
        focus="Stroke",
        domain_group="Neurological Disorders",
        url="https://www.nhs.uk/conditions/stroke/",
    ),
    TrustedSourceSpec(
        doc_id="nhs_epilepsy",
        source="NHS (National Health Service)",
        title="NHS Health A-Z: Epilepsy",
        focus="Epilepsy",
        domain_group="Neurological Disorders",
        url="https://www.nhs.uk/conditions/epilepsy/",
    ),
    TrustedSourceSpec(
        doc_id="nhs_parkinsons",
        source="NHS (National Health Service)",
        title="NHS Health A-Z: Parkinson's Disease",
        focus="Parkinson's Disease",
        domain_group="Neurological Disorders",
        url="https://www.nhs.uk/conditions/parkinsons-disease/",
    ),
    TrustedSourceSpec(
        doc_id="nhs_migraine",
        source="NHS (National Health Service)",
        title="NHS Health A-Z: Migraine",
        focus="Migraine",
        domain_group="Neurological Disorders",
        url="https://www.nhs.uk/conditions/migraine/",
    ),
    TrustedSourceSpec(
        doc_id="nhs_depression",
        source="NHS (National Health Service)",
        title="NHS Mental Health: Depression in Adults",
        focus="Depression",
        domain_group="Mental & Brain Health",
        url="https://www.nhs.uk/mental-health/conditions/depression-in-adults/overview/",
    ),
    TrustedSourceSpec(
        doc_id="nhs_anxiety",
        source="NHS (National Health Service)",
        title="NHS Mental Health: Generalised Anxiety Disorder (GAD)",
        focus="Generalized Anxiety Disorder",
        domain_group="Mental & Brain Health",
        url="https://www.nhs.uk/mental-health/conditions/generalised-anxiety-disorder/overview/",
    ),
    # MedlinePlus
    TrustedSourceSpec(
        doc_id="medlineplus_cancer",
        source="MedlinePlus",
        title="MedlinePlus Health Topics: Cancer",
        focus="Cancer",
        domain_group="Cancer & Oncology",
        url="https://medlineplus.gov/cancer.html",
    ),
    TrustedSourceSpec(
        doc_id="medlineplus_brain_tumors",
        source="MedlinePlus",
        title="MedlinePlus Health Topics: Brain Tumors",
        focus="Brain Tumors",
        domain_group="Cancer & Oncology",
        url="https://medlineplus.gov/braintumors.html",
    ),
    TrustedSourceSpec(
        doc_id="medlineplus_neurologic_diseases",
        source="MedlinePlus",
        title="MedlinePlus Health Topics: Neurologic Diseases",
        focus="Neurological Disorders",
        domain_group="Neurological Disorders",
        url="https://medlineplus.gov/neurologicdiseases.html",
    ),
    TrustedSourceSpec(
        doc_id="medlineplus_stroke",
        source="MedlinePlus",
        title="MedlinePlus Health Topics: Stroke",
        focus="Stroke",
        domain_group="Neurological Disorders",
        url="https://medlineplus.gov/stroke.html",
    ),
    TrustedSourceSpec(
        doc_id="medlineplus_epilepsy",
        source="MedlinePlus",
        title="MedlinePlus Health Topics: Epilepsy",
        focus="Epilepsy",
        domain_group="Neurological Disorders",
        url="https://medlineplus.gov/epilepsy.html",
    ),
    TrustedSourceSpec(
        doc_id="medlineplus_mental_health",
        source="MedlinePlus",
        title="MedlinePlus Health Topics: Mental Health",
        focus="Mental Health",
        domain_group="Mental & Brain Health",
        url="https://medlineplus.gov/mentalhealth.html",
    ),
    TrustedSourceSpec(
        doc_id="medlineplus_depression",
        source="MedlinePlus",
        title="MedlinePlus Health Topics: Depression",
        focus="Depression",
        domain_group="Mental & Brain Health",
        url="https://medlineplus.gov/depression.html",
    ),
    TrustedSourceSpec(
        doc_id="medlineplus_anxiety",
        source="MedlinePlus",
        title="MedlinePlus Health Topics: Anxiety",
        focus="Anxiety",
        domain_group="Mental & Brain Health",
        url="https://medlineplus.gov/anxiety.html",
    ),
)


def _infer_qtype(section_heading: str, chunk_text: str) -> str:
    """Infer a MedQuAD-compatible question type from section heading or text."""
    combined = f"{section_heading} {chunk_text[:180]}".lower()
    if any(k in combined for k in ("symptom", "sign", "warning")):
        return "symptoms"
    if any(k in combined for k in ("treat", "therapy", "medication", "medicine", "surgery", "care")):
        return "treatment"
    if any(k in combined for k in ("prevent", "reduce risk", "screening")):
        return "prevention"
    if any(k in combined for k in ("cause", "risk factor", "why")):
        return "causes"
    if any(k in combined for k in ("diagnos", "test")):
        return "diagnosis"
    return "information"


def extract_sections_from_html(html_text: str, spec: TrustedSourceSpec) -> list[tuple[str, str]]:
    """Extract clean (heading, body_text) pairs from WHO, NHS, or MedlinePlus HTML."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    container = None
    if "who.int" in spec.url:
        container = soup.select_one(".sf-detail-body-wrapper") or soup.find("article") or soup.find("main")
    elif "medlineplus.gov" in spec.url:
        container = soup.select_one("#topic-summary") or soup.find("article") or soup.find("main")
    elif "nhs.uk" in spec.url:
        container = soup.find("main") or soup.find("article")

    if container is None:
        container = soup.find("main") or soup.find("article") or soup.body or soup

    sections: list[tuple[str, str]] = []
    current_heading = spec.focus
    buffer: list[str] = []

    for elem in container.find_all(["h2", "h3", "p", "li"]):
        # Avoid duplicating nested list items inside <p> or already processed parents.
        text = clean_medical_text(elem.get_text(" ", strip=True))
        if not text:
            continue
        if elem.name in ("h2", "h3"):
            if buffer:
                sections.append((current_heading, "\n".join(buffer)))
                buffer = []
            current_heading = text
        else:
            if len(text) >= 20 or elem.name == "li":
                buffer.append(text)

    if buffer:
        sections.append((current_heading, "\n".join(buffer)))

    if not sections:
        fallback = clean_medical_text(container.get_text("\n", strip=True))
        if fallback:
            sections.append((spec.focus, fallback))

    return sections


def html_to_records(
    html_text: str,
    spec: TrustedSourceSpec,
    max_chunk_chars: int = 900,
    overlap_chars: int = 150,
) -> List[MedQuADRecord]:
    """Convert an extracted WHO/NHS/MedlinePlus HTML page into chunked MedQuADRecord items."""
    sections = extract_sections_from_html(html_text, spec)
    records: List[MedQuADRecord] = []
    chunk_counter = 0

    for heading, body in sections:
        chunks = chunk_medical_text(body, max_chars=max_chunk_chars, overlap_chars=overlap_chars)
        for chunk in chunks:
            if len(chunk) < 60:
                continue
            chunk_counter += 1
            qtype = _infer_qtype(heading, chunk)
            question = (
                f"{spec.focus}: {heading}"
                if heading.lower() != spec.focus.lower()
                else f"What is {spec.focus}?"
            )
            digest = hashlib.sha1(f"{spec.doc_id}:{chunk_counter}:{chunk}".encode("utf-8")).hexdigest()[:10]
            record_id = f"{spec.doc_id}_{chunk_counter}_{digest}"
            records.append(
                MedQuADRecord(
                    record_id=record_id,
                    doc_id=spec.doc_id,
                    qid=f"{spec.doc_id}-{chunk_counter}",
                    qtype=qtype,
                    focus=spec.focus,
                    source=spec.source,
                    url=spec.url,
                    semantic_group=spec.domain_group,
                    question=question,
                    answer=chunk,
                    file_name=f"{spec.doc_id}.html",
                    title=f"{spec.title} — {heading}" if heading.lower() != spec.focus.lower() else spec.title,
                )
            )
    return records


def fetch_and_extract_trusted_sources(
    specs: Iterable[TrustedSourceSpec] = TRUSTED_SOURCE_SPECS,
    timeout: int = 20,
    max_chunk_chars: int = 900,
    overlap_chars: int = 150,
) -> List[MedQuADRecord]:
    """Fetch curated WHO, NHS, and MedlinePlus pages and convert them into cleaned chunks."""
    all_records: List[MedQuADRecord] = []
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)

    for spec in specs:
        try:
            resp = session.get(spec.url, timeout=timeout)
            resp.raise_for_status()
            page_records = html_to_records(
                resp.text,
                spec=spec,
                max_chunk_chars=max_chunk_chars,
                overlap_chars=overlap_chars,
            )
            logger.info("Extracted %d chunks from %s (%s)", len(page_records), spec.title, spec.url)
            all_records.extend(page_records)
        except Exception as exc:
            logger.warning("Failed to fetch %s (%s): %s", spec.title, spec.url, exc)

    return all_records


def save_trusted_records_jsonl(records: Iterable[MedQuADRecord], output_path: Path) -> int:
    """Save extracted WHO/NHS/MedlinePlus records to JSONL."""
    return save_records_jsonl(records, output_path)
