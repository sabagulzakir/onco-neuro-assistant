"""The cloud entry file must notice new code and new secrets without a manual reboot."""

import ast
import os
import sys
import types
from pathlib import Path

ENTRY = Path(__file__).resolve().parents[1] / "deploy" / "streamlit_cloud" / "streamlit_app.py"


def load(tmp_path, secrets):
    """The functions of the entry file, without starting anything."""
    tree = ast.parse(ENTRY.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))
                 or isinstance(n, ast.Assign) and n.targets[0].__class__ is ast.Name]
    module = types.ModuleType("entry")
    module.__file__ = str(ENTRY)
    exec(compile(tree, str(ENTRY), "exec"), module.__dict__)
    module.ROOT = tmp_path
    module.st = types.SimpleNamespace(secrets=secrets)
    return module


def test_version_changes_with_code_and_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1")
    secrets = {}
    entry = load(tmp_path, secrets)
    first = entry._version()
    assert entry._version() == first
    (tmp_path / "src" / "a.py").write_text("x = 2")
    second = entry._version()
    secrets["DATABASE_URL"] = "postgresql://one"
    third = entry._version()
    secrets["DATABASE_URL"] = '"postgresql://two" '
    assert len({first, second, third, entry._version()}) == 4
    assert os.environ["DATABASE_URL"] == "postgresql://two"


def test_only_the_old_backend_is_stopped_and_old_modules_are_forgotten(tmp_path, monkeypatch):
    entry = load(tmp_path, {})
    for pid, words in (("11", b"python\0-m\0uvicorn\0src.api:app\0"), ("12", b"python\0-m\0streamlit\0run\0"), ("13", b"")):
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "cmdline").write_bytes(words)
    killed = []
    monkeypatch.setattr(entry.os, "kill", lambda pid, sig: killed.append(pid))
    entry._backend_up = lambda: False
    entry._stop_old_backend(tmp_path)
    assert killed == [11]

    fake = {"frontend.zz_old": types.ModuleType("x"), "frontendish": types.ModuleType("y")}
    monkeypatch.setattr(sys, "modules", {**sys.modules, **fake})
    entry._forget_old_code()
    assert "frontend.zz_old" not in sys.modules and "frontendish" in sys.modules and "src.config" not in sys.modules
