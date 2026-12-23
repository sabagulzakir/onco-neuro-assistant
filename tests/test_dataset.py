"""Tests for Phase 2: MedQuAD XML parsing, cleaning, deduplication, and JSONL I/O."""

import json
from pathlib import Path

import pytest

from src.dataset import (
    chunk_medical_text,
    clean_medical_text,
    parse_medquad_xml,
    process_medquad_directory,
    save_records_jsonl,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def test_clean_medical_text_normalizes_html_and_punctuation():
    raw = "  <p>What is &amp;nbsp; <b>Type 2 Diabetes</b>  ?</p>\n\n\n  Extra   spaces . "
    cleaned = clean_medical_text(raw)
    assert cleaned == "What is Type 2 Diabetes?\nExtra spaces."


def test_chunk_medical_text_splits_long_text_with_overlap():
    text = " ".join([f"Sentence {i} describes oncology and neurology evidence." for i in range(40)])
    chunks = chunk_medical_text(text, max_chars=300, overlap_chars=60)
    assert len(chunks) >= 4
    assert all(len(c) <= 300 for c in chunks)


def test_parse_sample_medquad_xml():
    xml_path = SAMPLE_DIR / "niddk_diabetes.xml"
    records = parse_medquad_xml(xml_path, base_dir=SAMPLE_DIR)
    assert len(records) == 3
    first = records[0]
    assert first.source == "NIDDK"
    assert first.focus == "Type 2 Diabetes"
    assert first.semantic_group == "Disorders"
    assert first.question == "What is Type 2 Diabetes?"
    assert first.qtype == "information"
    assert "blood glucose" in first.answer.lower()
    assert first.url.startswith("https://www.niddk.nih.gov")


def test_parse_skips_empty_answers_and_recovers_malformed(tmp_path: Path):
    xml_file = tmp_path / "edge.xml"
    xml_file.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
        <Document id="999" source="CDC">
          <Focus>Asthma</Focus>
          <QAPairs>
            <QAPair pid="1">
              <Question qid="999-1" qtype="causes">What causes asthma ?</Question>
              <Answer></Answer>
            </QAPair>
            <QAPair pid="2">
              <Question qid="999-2" qtype="symptoms">What are asthma symptoms ?</Question>
              <Answer>Wheezing and shortness of breath.</Answer>
            </QAPair>
          </QAPairs>
        </Document>""",
        encoding="utf-8",
    )
    records = parse_medquad_xml(xml_file, base_dir=tmp_path)
    assert len(records) == 1
    assert records[0].question == "What are asthma symptoms?"


def test_process_directory_deduplicates_and_caps(tmp_path: Path):
    xml_content = """<?xml version="1.0" encoding="UTF-8"?>
    <Document id="10" source="NIH">
      <Focus>Flu</Focus>
      <QAPairs>
        <QAPair pid="1">
          <Question qid="10-1" qtype="information">What is flu ?</Question>
          <Answer>Influenza is a contagious respiratory illness.</Answer>
        </QAPair>
        <QAPair pid="2">
          <Question qid="10-2" qtype="information">What is flu ?</Question>
          <Answer>Influenza is a contagious respiratory illness.</Answer>
        </QAPair>
        <QAPair pid="3">
          <Question qid="10-3" qtype="prevention">How to prevent flu ?</Question>
          <Answer>Annual vaccination helps prevent influenza.</Answer>
        </QAPair>
      </QAPairs>
    </Document>"""
    (tmp_path / "flu.xml").write_text(xml_content, encoding="utf-8")

    deduped = process_medquad_directory(tmp_path, deduplicate=True)
    assert len(deduped) == 2

    capped = process_medquad_directory(tmp_path, deduplicate=True, max_records=1)
    assert len(capped) == 1


def test_jsonl_roundtrip(tmp_path: Path):
    records = process_medquad_directory(SAMPLE_DIR)
    out_file = tmp_path / "medquad.jsonl"
    saved = save_records_jsonl(records, out_file)
    loaded = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert saved == len(records) == len(loaded)
    assert loaded[0]["question"] == records[0].question
    assert loaded[0]["record_id"] == records[0].record_id


def test_process_missing_dir_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        process_medquad_directory(tmp_path / "does_not_exist")
