"""Tests for Phase 6: Streamlit frontend API helpers and theme config."""

import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from frontend import words
from frontend.app import chat_pdf, fetch_backend_health, readable


def test_every_text_is_translated_with_the_same_blanks():
    assert set(words.LANGUAGES.values()) == set(words.INDEX)
    for english, translations in words.WORDS.items():
        assert len(translations) == 2 and all(translations), english
        for text in translations:
            assert set(re.findall(r"{\w+}", text)) == set(re.findall(r"{\w+}", english)), english
        assert not re.search(r"[\u0600-\u06FF]", translations[1]), english  # Roman Urdu uses Latin letters
    assert all(len(q) == len(words.SAMPLE_QUESTIONS[0]) for q in words.SAMPLE_QUESTIONS)
    assert all("{x}" in text for texts in words.FOLLOW_UPS.values() for text in texts)


def test_every_text_on_the_pages_has_a_translation():
    """t("...") with a text that is missing from words.py would silently stay English."""
    import ast

    folder = Path(__file__).resolve().parent.parent / "frontend"
    missing = set()
    for path in folder.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "t" and isinstance(node.args[0], ast.Constant):
                if node.args[0].value not in words.WORDS:
                    missing.add(node.args[0].value)
    from frontend.diary import NAMES
    from frontend.nearby import PLACES
    from src.diary import SYMPTOMS

    from frontend import medicine, report

    shown = [*NAMES.values(), *PLACES, *(title for _, title in medicine.PARTS), *(word for word, _ in report.CHANGE.values()),
             *(word for word, _ in report.STATUS.values()), "Only in the old report", "Only in the new report"]
    missing |= {x for x in shown if x not in words.WORDS}
    assert not missing
    assert set(NAMES) == set(SYMPTOMS)


def test_citations_become_small_links_and_the_source_list_is_not_repeated():
    sources = [{"url": "https://a.org"}, {"url": "javascript:alert(1)"}, {"url": "https://c.org"}]
    text = readable("Tremor [Source 1, Source 3]. Stiff [Source 2]. Odd [Source 9].\n\n**Sources:**\n- NHS", sources)
    assert "[¹](https://a.org)" in text and "[³](https://c.org)" in text
    assert "javascript" not in text and "Source" not in text and "NHS" not in text
    assert readable("کپکپی [سورس 1]", sources).endswith("[¹](https://a.org)")


def test_chat_can_be_saved_as_pdf():
    chat = [{"role": "user", "content": "مرگی کیا ہے؟"}, {"role": "assistant", "content": "**Epilepsy** is\n- a condition"},
            {"role": "user", "content": "x"}, {"role": "assistant", "content": "failed", "is_error": True}]
    assert chat_pdf(chat).startswith(b"%PDF")


@pytest.mark.parametrize("language", ["english", "urdu", "roman_urdu"])
def test_the_whole_site_runs_in_each_language(language, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("requests.get", MagicMock(side_effect=requests.ConnectionError))
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "frontend" / "app.py"), default_timeout=30)
    at.session_state["ui_language"] = language
    at.run()
    assert not at.exception
    assert at.title[0].value == ("What would you like to know?", *words.WORDS["What would you like to know?"])[words.INDEX[language]]
    labels = [b.label for b in at.button]
    assert all(q in labels for q in words.SAMPLE_QUESTIONS[words.INDEX[language]])


def test_fetch_backend_health_handles_success_and_failure():
    mock_resp = MagicMock(ok=True)
    mock_resp.json.return_value = {"status": "ok", "indexed_documents": 5}
    with patch("frontend.app.requests.get", return_value=mock_resp):
        result = fetch_backend_health("http://127.0.0.1:8000")
        assert result == {"status": "ok", "indexed_documents": 5}

    with patch("frontend.app.requests.get", side_effect=requests.ConnectionError("down")):
        assert fetch_backend_health("http://127.0.0.1:8000") is None


@pytest.mark.parametrize("page", ["chat", "symptom", "brain", "firewall"])
def test_every_page_renders_without_a_backend(page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    def app(page):
        import streamlit as st

        from frontend import brain_map, interview, medshield_dashboard
        from frontend.app import init_session_state, render_chat_page, render_sources

        init_session_state()
        if page == "chat":
            render_chat_page("auto")
        elif page == "symptom":
            interview.render("http://test", "auto", render_sources)
        elif page == "brain":
            brain_map.render("english", st.Page(lambda: None, title="Chat", url_path="chat"))
        else:
            medshield_dashboard.render("http://test")

    monkeypatch.setattr("requests.get", MagicMock(side_effect=requests.ConnectionError))
    at = AppTest.from_function(app, args=(page,), default_timeout=30).run()
    assert not at.exception


def test_symptom_check_shows_a_blocked_step_with_a_way_back():
    from streamlit.testing.v1 import AppTest

    def app():
        from frontend import interview

        interview.render("http://test", "auto", lambda sources: None)

    at = AppTest.from_function(app, default_timeout=30)
    at.session_state["iv_step"] = {"type": "blocked", "blocked_message": "MedShield blocked this request"}
    at.session_state["iv_data"] = {"complaint": "bad prompt"}
    at.session_state["iv_turns"] = []
    at.run()
    assert not at.exception and "MedShield blocked" in at.warning[0].value
    next(b for b in at.button if b.label == "Start again").click().run()
    assert "iv_step" not in at.session_state and not at.exception


def test_report_page_and_login_box_render(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st

        from frontend import report
        from frontend.account import render_account

        with st.sidebar:
            render_account("http://test")
        report.render("http://test")

    reply = MagicMock(ok=True)
    reply.json.return_value = {"token": "secret", "username": "sara"}
    post = MagicMock(return_value=reply)
    monkeypatch.setattr("requests.post", post)
    at = AppTest.from_function(app, default_timeout=30).run()
    assert not at.exception
    at.text_input[0].input("sara")
    at.text_input[1].input("a long password")
    next(b for b in at.button if b.label == "Continue").click()
    at.run()
    assert not at.exception
    assert at.session_state["auth_token"] == "secret"
    assert [c.args[0] for c in post.call_args_list] == ["http://test/auth/login"]


def test_chat_shows_the_stream_result_and_server_messages(monkeypatch):
    import json

    from frontend.app import ChatError, stream_chat_request

    good = MagicMock(ok=True)
    good.__enter__.return_value = good
    good.iter_lines.return_value = [json.dumps({"type": "delta", "text": "Hi"}).encode(), b"",
                                    json.dumps({"type": "final", "response": {"answer": "Hi"}}).encode()]
    monkeypatch.setattr("frontend.app.requests.post", MagicMock(return_value=good))
    assert [e["type"] for e in stream_chat_request("http://test", {})] == ["delta", "final"]
    bad = MagicMock(ok=False, status_code=429)
    bad.__enter__.return_value = bad
    bad.json.return_value = {"detail": "Please wait"}
    monkeypatch.setattr("frontend.app.requests.post", MagicMock(return_value=bad))
    with pytest.raises(ChatError) as error:
        list(stream_chat_request("http://test", {}))
    assert error.value.for_reader() == "Please wait"


def test_a_recording_is_checked_before_it_is_sent_and_stays_in_its_own_chat(monkeypatch):
    from types import SimpleNamespace

    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st

        from frontend.app import init_session_state
        from frontend.voice import chat_box

        init_session_state()
        text, spoken = chat_box("http://test", "auto", key="v")
        if text:
            st.success(f"{text} {spoken}")

    given = SimpleNamespace(text="", audio=SimpleNamespace(getvalue=lambda: b"RIFF"))
    heard = MagicMock(return_value=MagicMock(json=lambda: {"text": "What is epilepsi"}))
    monkeypatch.setattr("frontend.voice.post", heard)
    at = AppTest.from_function(app, default_timeout=30)
    with patch("streamlit.chat_input", return_value=given):
        at.run()
    with patch("streamlit.chat_input", return_value=None):
        assert not heard.called and not at.text_area  # nothing goes to Google before the reader agrees
        at.button(key="v_agree").click().run()
        assert not at.success and at.text_area[0].value == "What is epilepsi"
        at.text_area[0].input("What is epilepsy").run()
        at.button(key="v_send_0").click().run()
        assert at.success[0].value == "What is epilepsy True"
        assert not at.text_area  # the box goes away as soon as the question is sent
        assert not at.run().text_area and heard.call_count == 1
    for change in ({"chat_id": 5}, {"pending_prompt": "Another question"}):
        with patch("streamlit.chat_input", return_value=given):
            assert at.run().text_area
        with patch("streamlit.chat_input", return_value=None):
            for name, value in change.items():
                at.session_state[name] = value
            assert not at.run().text_area  # another chat, another person or another question
            at.session_state["pending_prompt"] = None
    assert not at.exception


def test_a_chat_is_deleted_from_the_list_after_a_second_click(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st

        from frontend.app import init_session_state
        from frontend.history import render_history

        init_session_state()
        st.session_state.setdefault("saved_chat_id", "a1")
        render_history("http://test")

    chats, working = [{"id": "a1", "title": "[NAME]"}, {"id": "b2", "title": "Is [NAME] ill?"}], [False]

    def call(method, url, **_):
        if method == "DELETE":
            chats[:] = [c for c in chats if not (working[0] and url.endswith(c["id"]))]
            return {"ok": True} if working[0] else None
        return list(chats)

    monkeypatch.setattr("frontend.history.call", call)
    at = AppTest.from_function(app, default_timeout=30).run()
    assert at.button(key="now_a1").label == "Chat" and at.button(key="open_b2").label == "Is … ill?"
    at.button(key="bin_a1").click().run()
    assert len(chats) == 2  # nothing is deleted by one click
    at.button(key="no_a1").click().run()
    assert "yes_a1" not in [b.key for b in at.button]
    at.button(key="bin_a1").click().run()
    at.button(key="yes_a1").click().run()
    assert at.warning and at.session_state["saved_chat_id"] == "a1"  # a failed delete is said
    working[0] = True
    at.button(key="bin_a1").click().run()
    at.button(key="yes_a1").click().run()
    assert [c["id"] for c in chats] == ["b2"] and at.session_state["saved_chat_id"] is None and not at.exception
