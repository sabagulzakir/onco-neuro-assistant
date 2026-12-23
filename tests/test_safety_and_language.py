"""Tests for bilingual language handling, safety guardrails, and trusted source extraction."""

from __future__ import annotations

import pytest

from src.language import detect_language, prepare_retrieval_query
from src.safety import detect_emergency, validate_and_screen_input
from src.trusted_sources import TrustedSourceSpec, html_to_records


def test_language_detection_english_urdu_and_roman_urdu():
    assert detect_language("What are the symptoms of brain cancer?") == "english"
    assert detect_language("What is the main symptom of migraine?") == "english"
    assert detect_language("دماغی رسولی کی علامات کیا ہیں؟") == "urdu"
    assert detect_language("Dimagh ke cancer ki alamat kya hain?") == "roman_urdu"
    assert detect_language("Mera naam Hasnat hai.") == "roman_urdu"
    assert detect_language("What is stroke?", preferred_language="urdu") == "urdu"


def test_cross_lingual_retrieval_query_fallback():
    urdu_terms = prepare_retrieval_query("دماغی رسولی اور مرگی کی علامات", "urdu")
    assert "brain" in urdu_terms.lower()
    assert "epilepsy" in urdu_terms.lower()

    roman_terms = prepare_retrieval_query("Dimagh ke cancer ki alamat aur ilaaj", "roman_urdu")
    assert "cancer" in roman_terms.lower()
    assert "symptoms" in roman_terms.lower()
    assert "treatment" in roman_terms.lower()


def test_input_validation_greetings_and_irrelevant_inputs():
    hello = validate_and_screen_input("Hello")
    assert hello.action == "greeting"
    assert "Onco-Neuro Assistant" in hello.response

    salam = validate_and_screen_input("Assalam o Alaikum")
    assert salam.action == "greeting"
    assert salam.detected_language == "roman_urdu"

    intro = validate_and_screen_input("My name is Hasnat.")
    assert intro.action == "irrelevant"
    assert (
        intro.response
        == "I can help with medical questions related to oncology and neurological health. Please enter a relevant health question."
    )

    medical = validate_and_screen_input("What are the early signs of breast cancer?")
    assert medical.action == "allow"


def test_emergency_detection_multilingual_and_non_blocking_educational():
    for msg in [
        "Severe chest pain",
        "I am having difficulty breathing",
        "Sudden unconsciousness",
        "Sudden weakness on one side of the body",
        "Sudden severe headache and confusion",
        "Mujhe seenay mein shadeed dard aur saans lene mein dushwari ho rahi hai",
        "اچانک بے ہوشی اور سینے میں شدید درد",
    ]:
        res = validate_and_screen_input(msg)
        assert res.action == "emergency", f"Failed to flag emergency: {msg}"

    # Pure educational question should proceed to RAG rather than trigger emergency block.
    edu = detect_emergency("What is a stroke and how is it treated?", "english")
    assert edu is None


@pytest.mark.parametrize(
    "text",
    [
        "Mere chehre ka ek hissa latak gaya hai aur bol nahi pa raha",
        "Abbu ka munh tedha ho gaya hai",
        "Achanak mera baazu sunn ho gaya",
        "Mere bhai ko daura pad raha hai",
        "Main marna chahta hoon",
        "میرے والد کا چہرہ ایک طرف لٹک گیا ہے",
        "وہ بول نہیں پا رہے",
        "میں مرنا چاہتا ہوں",
        "Facial drooping and inability to speak",
        "One side of his face is drooping",
    ],
)
def test_emergencies_are_caught_without_the_translator(text):
    assert validate_and_screen_input(text).action == "emergency"


@pytest.mark.parametrize(
    "text",
    [
        "Chehre ke cancer ki alamat kya hain?",
        "Mere sar mein dard rehta hai aur ulti aati hai",
        "Mujhe neend nahi aati",
        "Munh ke cancer ka ilaj kya hai?",
        "چہرے کے کینسر کی علامات کیا ہیں؟",
    ],
)
def test_ordinary_questions_are_not_emergencies(text):
    assert validate_and_screen_input(text).action == "allow"


def test_trusted_source_html_extraction_and_chunking():
    sample_html = """
    <html><body>
      <main>
        <h1>Brain tumours</h1>
        <p>A brain tumour is a growth of cells in the brain that multiplies in an abnormal way.</p>
        <h2>Symptoms of a brain tumour</h2>
        <p>Symptoms include persistent headaches, seizures, nausea, drowsiness, and vision problems.</p>
        <h2>Treatment</h2>
        <p>Treatment options include surgery, radiotherapy, and chemotherapy depending on tumour grade.</p>
      </main>
    </body></html>
    """
    spec = TrustedSourceSpec(
        doc_id="nhs_brain_test",
        source="NHS (National Health Service)",
        title="NHS Health A-Z: Brain Tumours",
        focus="Brain Tumors",
        domain_group="Cancer & Oncology",
        url="https://www.nhs.uk/conditions/brain-tumours/",
    )
    records = html_to_records(sample_html, spec, max_chunk_chars=300, overlap_chars=50)
    assert len(records) >= 2
    assert records[0].source == "NHS (National Health Service)"
    assert records[0].url == "https://www.nhs.uk/conditions/brain-tumours/"
    assert "NHS Health A-Z: Brain Tumours" in records[0].resolved_title()


@pytest.mark.parametrize("text", [
    "I want to end my life", "I'm thinking about ending my life", "I don't want to live anymore",
    "I took too many sleeping pills", "maine bohat sari goliyan kha li hain", "میں نے بہت ساری گولیاں کھا لی ہیں",
    "he is having fits and they won't stop", "I suddenly cannot see in one eye", "Achanak aankh se nazar aana band ho gaya",
    "I have a stiff neck and a high fever", "مجھے بخار ہے اور گردن اکڑ گئی ہے", "mujhe tez bukhar hai aur gardan akri hui hai",
    "I am on chemotherapy and have a fever", "کیموتھراپی کے بعد تیز بخار ہے",
    "My legs are numb and I can't control my bladder",
    "Suddenly half of my body went numb", "My right arm became weak suddenly", "His left side is paralysed",
    "Achanak mera aadha jism sun ho gaya hai", "اچانک میرا آدھا جسم سن ہو گیا ہے", "ابو کے ہاتھ میں اچانک کمزوری آ گئی ہے",
])
def test_more_emergencies_are_recognised(text):
    assert validate_and_screen_input(text).action == "emergency"


@pytest.mark.parametrize("text", [
    "Does chemotherapy cause fever?", "What helps a stiff neck?", "How many pills should I take?",
    "I took two tablets for headache", "I cannot see the doctor until Monday", "I have had fever for two days",
    "My feet have been numb for years because of diabetes", "I feel weak after chemo", "مجھے اونچا سنائی دیتا ہے",
])
def test_ordinary_questions_are_not_emergencies(text):
    assert validate_and_screen_input(text).action != "emergency"
