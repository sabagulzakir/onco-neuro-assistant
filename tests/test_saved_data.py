"""Accounts, family members, saved records and remembered answers, on SQLite and (when available) on Postgres.

To include Postgres: set TEST_DATABASE_URL to an EMPTY test database. Its tables are deleted.
"""

import os
import sqlite3
from datetime import date

import pytest

from src.answer_cache import AnswerCache, answer_key
from src.chats import ChatStore
from src.database import Database, DatabaseDown
from src.diary import DiaryEntry, DiaryStore
from src.family import MAX_MEMBERS, FamilyStore, NewRecord, RecordStore
from src.security import AuthError, UserStore

POSTGRES = os.environ.get("TEST_DATABASE_URL", "")
TABLES = ("users", "tokens", "members", "records", "diary", "chats", "answers")


@pytest.fixture(params=["sqlite", "postgres"])
def db(request, tmp_path):
    if request.param == "sqlite":
        return Database(tmp_path / "all.db")
    if not POSTGRES:
        pytest.skip("TEST_DATABASE_URL is not set")
    database = Database(POSTGRES)
    with database.transaction() as run:
        for table in TABLES:
            run(f"DROP TABLE IF EXISTS {table}")
    return database


def test_a_forgotten_password_is_replaced_with_the_recovery_code(db):
    users = UserStore(db)
    code = users.register("Sana.K", "first password")
    old = users.login("sana.k", "first password")
    assert users.user_for(old) == "Sana.K"
    with pytest.raises(AuthError):
        users.register("SANA.K", "another password")
    for name, wrong in (("Sana.K", "AAAA-AAAA-AAAA-AAAA"), ("nobody", code), ("Sana.K", "")):
        with pytest.raises(AuthError, match="do not match"):
            users.reset_password(name, wrong, "second password")
    with pytest.raises(AuthError, match="at least"):
        users.reset_password("Sana.K", code, "short")
    new_code = users.reset_password("sana.k", code.lower().replace("-", " "), "دوسرا پاس ورڈ")
    assert users.user_for(old) is None  # logged out everywhere
    with pytest.raises(AuthError):
        users.login("Sana.K", "first password")
    assert users.login("Sana.K", "دوسرا پاس ورڈ")
    with pytest.raises(AuthError):
        users.reset_password("Sana.K", code, "third password")  # a code works once
    assert users.new_recovery_code("Sana.K", "دوسرا پاس ورڈ") not in (code, new_code)


def test_an_old_database_file_keeps_working(tmp_path):
    path = tmp_path / "users.db"
    fresh = UserStore(tmp_path / "x.db")
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE users (name TEXT PRIMARY KEY COLLATE NOCASE, password BLOB)")
    old.execute("INSERT INTO users VALUES (?, ?)", ("ali", fresh._hash("old password")))
    old.commit()
    old.close()
    users = UserStore(path)
    assert users.login("ali", "old password")
    with pytest.raises(AuthError):
        users.reset_password("ali", "", "new password")  # this account has no code yet
    code = users.new_recovery_code("ali", "old password")
    assert users.reset_password("ali", code, "new password")


def test_family_members_have_their_own_data_and_nothing_stays_behind(db):
    family, diary, chats, records = FamilyStore(db), DiaryStore(db), ChatStore(db), RecordStore(db)
    ammi = family.add("ali", "Ammi")
    assert family.list("ali") == [{"id": ammi, "name": "Ammi"}]
    assert family.owns("ali", ammi) and not family.owns("sara", ammi)
    entry = DiaryEntry(day=date(2026, 12, 1), symptom="headache", severity=5, note="a\x00b")
    for owner in ("ali", f"ali/{ammi}", "ali2", "al_"):
        assert diary.add(owner, entry) and chats.save(owner, [{"role": "user", "content": "Hi"}])
        assert records.add(owner, NewRecord(kind="report", day=date(2026, 12, 1), body={"x": owner}))
    assert len(diary.list("ali")) == 1 and records.list(f"ali/{ammi}")[0]["body"] == {"x": f"ali/{ammi}"}
    assert [store.forget("al_") for store in (diary, chats, records)] == [1, 1, 1]  # "_" is not a wildcard
    assert [store.forget("ali") for store in (diary, chats, records)] == [2, 2, 2]
    assert len(diary.list("ali2")) == len(chats.list("ali2")) == len(records.list("ali2")) == 1
    for n in range(MAX_MEMBERS - 1):
        assert family.add("ali", str(n))
    assert family.add("ali", "one too many") is None
    assert family.delete("sara", ammi) == 0 and family.delete("ali", ammi) == 1


def test_order_and_updates(db):
    chats, diary = ChatStore(db), DiaryStore(db)
    first = chats.save("ali", [{"role": "user", "content": "one"}])
    chats.save("ali", [{"role": "user", "content": "two"}])
    assert chats.save("ali", [{"role": "user", "content": "one again"}], first) == first
    assert chats.save("sara", [{"role": "user", "content": "x"}], first) is None
    assert [c["title"] for c in chats.list("ali")] == ["one again", "two"]
    for level in (3, 4):
        diary.add("ali", DiaryEntry(day=date(2026, 12, 1), at="09:00", symptom="pain", severity=level))
    assert [e["severity"] for e in diary.list("ali")] == [4, 3]


def test_answers_are_remembered_for_the_same_words_only(db):
    cache = AnswerCache(db)
    key = answer_key("What is migraine?", "english")
    assert key == answer_key("  what is MIGRAINE", "english") != answer_key("What is migraine?", "urdu")
    assert answer_key("What if it is 38.5") != answer_key("What if it is 385")
    cache.put(key, {"answer": "مائیگرین"})
    cache.put(key, {"answer": "x"})
    assert cache.get(key, 7) == {"answer": "x"} and cache.get(key, 0) is None
    cache.drop(key)
    assert cache.get(key, 7) is None


def test_a_transaction_is_all_or_nothing(db):
    AnswerCache(db)
    with pytest.raises(RuntimeError):
        with db.transaction() as run:
            run("INSERT INTO answers VALUES (?, ?, ?)", ("k", "{}", 1.0))
            raise RuntimeError
    with db.transaction() as run:
        assert run("SELECT count(*) FROM answers").fetchone()[0] == 0


def test_a_dropped_connection_is_opened_again(db, monkeypatch):
    if not db.postgres:
        pytest.skip("only for the online database")
    cache = AnswerCache(db)
    cache.put("k", {"a": 1})
    other = Database(POSTGRES)
    with db.transaction() as run:
        pid = run("SELECT pg_backend_pid()").fetchone()[0]
    with other.transaction() as run:
        run("SELECT pg_terminate_backend(?)", (pid,))  # the free database went to sleep
    with pytest.raises(DatabaseDown):  # too soon to notice: one clear error ...
        cache.get("k", 1)
    assert cache.get("k", 1) == {"a": 1}  # ... and then it works again
    with db.transaction() as run:
        pid = run("SELECT pg_backend_pid()").fetchone()[0]
    with other.transaction() as run:
        run("SELECT pg_terminate_backend(?)", (pid,))
    monkeypatch.setattr("src.database.IDLE_SECONDS", -1)
    assert cache.get("k", 1) == {"a": 1}  # after a pause the connection is checked first


def test_an_unreachable_database_is_a_clear_error_without_the_address():
    store = UserStore(Database("postgresql://someone:secret@127.0.0.1:1/none"))
    with pytest.raises(DatabaseDown) as info:
        store.login("ali", "some password")
    assert "secret" not in str(info.value) and info.value.__cause__ is None


def test_repeated_reads_are_remembered_until_something_changes(db):
    chats, talk = ChatStore(db), [{"role": "user", "content": "x"}]
    first = chats.save("sara", talk)
    chats.list("sara").clear()  # the caller's copy, not the remembered one
    assert [c["id"] for c in chats.list("sara")] == [first]
    reads = []
    original = chats._read_list
    chats._read_list = lambda owner: reads.append(owner) or original(owner)
    chats.list("sara")
    assert len(reads) == (0 if db.postgres else 1)
    second = chats.save("sara", talk)
    assert {c["id"] for c in chats.list("sara")} == {first, second}
    chats.delete("sara")
    assert chats.list("sara") == []
