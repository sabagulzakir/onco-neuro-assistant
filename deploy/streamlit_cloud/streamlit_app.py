"""Streamlit Community Cloud entrypoint.

Community Cloud runs a single `streamlit run` process, so this file:
1. downloads the prebuilt ChromaDB index from a Hugging Face dataset (it is too big for GitHub),
2. starts the FastAPI backend on localhost:8000 in a subprocess (once per container),
3. runs the normal frontend/app.py UI against it.

Required Streamlit secrets: GEMINI_API_KEY, and HF_TOKEN if the dataset is private.
Optional: GROQ_API_KEY (faster answers) and DATABASE_URL (accounts, chats and diaries survive a restart).
"""

from __future__ import annotations

import hashlib
import os
import runpy
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
BACKEND_URL = "http://127.0.0.1:8000"

os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Torch-free embeddings keep memory inside the free tier
os.environ.setdefault("EMBEDDING_BACKEND", "onnx")
# These need more CPU and memory than the free tier has
os.environ.setdefault("RERANK", "false")
os.environ.setdefault("HYBRID_SEARCH", "false")
# The Urdu attack classifier needs about 400 MB more. Chat messages in Urdu are still checked by the rules and,
# once translated, by the English model.
os.environ.setdefault("MEDSHIELD_MULTILINGUAL_PATH", "off")
# Fingerprints of the passages in the dataset. Replace this file whenever the dataset is uploaded again,
# otherwise the firewall treats the new passages as tampered with.
os.environ.setdefault("MEDSHIELD_KB_MANIFEST_PATH", str(ROOT / "deploy" / "streamlit_cloud" / "kb_manifest.json"))
os.environ["TEMPORARY_STORAGE"] = "true"  # without DATABASE_URL the page says that chats do not last
os.environ["BACKEND_URL"] = BACKEND_URL


def _secret(name: str) -> str:
    """Read a value from the Streamlit secrets first (they can change while the app runs), then from env."""
    try:
        value = str(st.secrets.get(name, ""))
    except Exception:
        value = ""
    value = value or os.environ.get(name, "")
    # Tolerate stray spaces, newlines or extra quotes pasted into the secrets box
    value = value.strip().strip('"').strip("'").strip()
    if value:
        os.environ[name] = value
    return value


def _ensure_index() -> None:
    db_dir = Path(os.environ.get("CHROMA_PERSIST_DIR") or ROOT / "data" / "chroma_db")
    if (db_dir / "chroma.sqlite3").exists():
        return
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=os.environ.get("CHROMA_DB_REPO", "SabaGull/medquad-chatbot-db"),
        repo_type="dataset",
        local_dir=str(db_dir),
        token=_secret("HF_TOKEN") or None,
    )


def _backend_up() -> bool:
    try:
        return requests.get(f"{BACKEND_URL}/health", timeout=2).ok
    except requests.RequestException:
        return False


SECRETS = ("GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER", "GEMINI_MODEL", "DATABASE_URL")


def _version() -> str:
    """Changes when a push brings new code, or when a secret is changed."""
    digest = hashlib.sha256()
    for folder in ("src", "frontend"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            digest.update(path.read_bytes())
    for name in SECRETS:
        digest.update(f"{name}={_secret(name)}".encode("utf-8"))
    return digest.hexdigest()


def _forget_old_code() -> None:
    """Streamlit Cloud pulls a push into the running app, where modules that are already loaded would stay old."""
    for name in [m for m in sys.modules if m.split(".")[0] in ("src", "frontend")]:
        del sys.modules[name]


def _stop_old_backend(proc_dir: Path = Path("/proc")) -> None:
    """Linux only: stop a backend that this app started with older code. Elsewhere there is nothing in /proc."""
    old = []
    for path in proc_dir.glob("[0-9]*/cmdline"):
        try:
            words = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"uvicorn" in words and b"src.api:app" in words:
            old.append(int(path.parent.name))
    for sig in (signal.SIGTERM, getattr(signal, "SIGKILL", signal.SIGTERM)) if old else ():
        for pid in old:
            try:
                os.kill(pid, sig)
            except OSError:  # already gone
                pass
        for _ in range(20):
            if not _backend_up():
                return
            time.sleep(0.5)


@st.cache_resource(show_spinner=False, max_entries=1)
def _start_backend(version: str) -> subprocess.Popen | None:
    """Runs once for each version; other visitors wait here until it is ready."""
    _forget_old_code()
    _stop_old_backend()
    if _backend_up():  # not started by this app
        return None
    _ensure_index()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=ROOT,
        env=os.environ.copy(),
    )
    deadline = time.time() + 300
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Backend exited with code {proc.returncode}")
        if _backend_up():
            break
        time.sleep(1)
    return proc


_start_backend(_version())
runpy.run_path(str(ROOT / "frontend" / "app.py"), run_name="__main__")
