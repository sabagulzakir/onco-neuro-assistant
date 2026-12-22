"""Tests for Phase 6: Streamlit frontend API helpers and theme config."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from frontend.app import LANGUAGE_OPTIONS, fetch_backend_health, send_chat_request


def test_streamlit_green_theme_and_language_options_configured():
    config_path = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"
    content = config_path.read_text(encoding="utf-8")
    assert "#1B7F4B" in content
    assert "#F4FAF6" in content
    assert set(LANGUAGE_OPTIONS.values()) == {"auto", "english", "urdu", "roman_urdu"}


def test_fetch_backend_health_handles_success_and_failure():
    mock_resp = MagicMock(ok=True)
    mock_resp.json.return_value = {"status": "ok", "indexed_documents": 5}
    with patch("frontend.app.requests.get", return_value=mock_resp):
        result = fetch_backend_health("http://127.0.0.1:8000")
        assert result == {"status": "ok", "indexed_documents": 5}

    with patch("frontend.app.requests.get", side_effect=requests.ConnectionError("down")):
        assert fetch_backend_health("http://127.0.0.1:8000") is None


def test_send_chat_request_posts_payload_and_raises_on_error():
    mock_resp = MagicMock(ok=True)
    mock_resp.json.return_value = {"answer": "Test answer", "sources": []}
    with patch("frontend.app.requests.post", return_value=mock_resp) as post_mock:
        res = send_chat_request(
            backend_url="http://127.0.0.1:8000",
            message="What is hypertension?",
            history=[],
            top_k=4,
            relevance_threshold=0.5,
            qtype_filter="All",
        )
        assert res["answer"] == "Test answer"
        sent_json = post_mock.call_args.kwargs["json"]
        assert "qtype_filter" not in sent_json

    err_resp = MagicMock(ok=False, status_code=503, text="Service Unavailable")
    err_resp.json.return_value = {"detail": "Missing API key"}
    with patch("frontend.app.requests.post", return_value=err_resp):
        with pytest.raises(RuntimeError, match="Missing API key"):
            send_chat_request("http://127.0.0.1:8000", "Hi", [], 3, 0.45, "symptoms")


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
