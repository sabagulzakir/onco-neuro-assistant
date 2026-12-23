# Onco-Neuro Assistant (MedQuAD + WHO/NHS/MedlinePlus Medical RAG Chatbot)

An end-to-end bilingual (English, Urdu, and Roman Urdu) Retrieval-Augmented Generation (RAG) medical assistant focused on **Cancer & Oncology**, **Neurological Disorders**, and **Mental & Brain Health**, built on **WHO**, **NHS**, **MedlinePlus**, and NIH/NLM **MedQuAD** documents, **BAAI/bge-small-en-v1.5** embeddings, **ChromaDB**, **FastAPI**, **Anthropic Claude / Google Gemini**, and **Streamlit**.

## Project Structure

```text
medquad-rag-chatbot/
├── .streamlit/config.toml        # Colours and fonts of the website
├── data/
│   └── sample/                   # Bundled MedQuAD sample XML files
├── frontend/
│   ├── app.py                    # Streamlit chatbot UI with history & source cards
│   ├── theme.py, words.py        # Styles and logo; every label in English, Urdu and Roman Urdu
│   ├── report.py, interview.py   # Report explanation and symptom check pages
│   ├── diary.py                  # Health diary page
│   ├── medicine.py, visit.py     # Medicine information; one page for the doctor
│   └── account.py                # Login, recovery code, family members
├── scripts/
│   ├── download_medquad.py       # Downloads full MedQuAD XML repository from GitHub
│   ├── ingest.py                 # Parses XMLs, cleans text, embeds & stores in ChromaDB
│   ├── ingest_trusted.py         # Fetches, chunks & indexes WHO, NHS, and MedlinePlus pages
│   └── run_local.ps1             # Launches FastAPI + Streamlit locally on Windows
├── src/
│   ├── config.py                 # Environment-backed Settings
│   ├── dataset.py                # MedQuAD XML parser, cleaner, chunker, deduplicator, JSONL I/O
│   ├── trusted_sources.py        # WHO, NHS, and MedlinePlus extractor & chunker
│   ├── language.py               # English, Urdu, and Roman Urdu detection & query prep
│   ├── safety.py                 # Input validation and rule-based emergency symptom detection
│   ├── embeddings.py             # BAAI BGE SentenceTransformer wrapper
│   ├── vector_store.py           # Persistent ChromaDB collection manager
│   ├── rag.py                    # Retrieval, cosine relevance filtering, source formatting
│   ├── medshield/                # AI firewall: input, RAG-poisoning and PHI guards
│   ├── llm.py                    # Claude & Gemini API clients + grounded prompt rules
│   ├── database.py               # One interface for SQLite files and an online Postgres
│   └── api.py                    # FastAPI app (/chat, /chat/stream, /report, /feedback, /auth, /ingest, ...)
├── tests/                        # Pytest suite covering dataset, RAG, API, and UI helpers
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Quick Start

### 1. Activate Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment
```powershell
Copy-Item .env.example .env
# Edit .env and set ANTHROPIC_API_KEY
```

### 3. Ingest Data (Sample or Full MedQuAD)
Quick start with bundled sample XML files:
```powershell
python -m scripts.ingest --sample --reset
```
Or download and ingest the full MedQuAD dataset (~16,400+ QA pairs) plus curated WHO, NHS, and MedlinePlus oncology/neurology/mental-health sources:
```powershell
python -m scripts.download_medquad
python -m scripts.ingest --reset
python -m scripts.ingest_trusted
```

### 4. Run Backend and Frontend
Run both with one script:
```powershell
.\scripts\run_local.ps1
```
Or separately:
```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
streamlit run frontend/app.py
```

## MedShield AI Firewall

The chatbot runs behind **MedShield**, a three-part AI firewall: an input guard that blocks prompt injection,
jailbreaks and patient-data extraction; a RAG guard that drops poisoned or tampered knowledge-base passages; and
a PHI guard that masks patient identifiers in answers. Build the KB integrity snapshot once after ingestion:

```powershell
python -m scripts.build_kb_manifest
```

Design, settings, results of all evaluation phases and known limits: [docs/MEDSHIELD.md](docs/MEDSHIELD.md).

## Features

| Feature | Where | Notes |
|---|---|---|
| Fast answers with Groq | `GROQ_API_KEY` | Groq answers the chat first, Gemini is the backup. The symptom check works the same way. Reports and voice use Gemini |
| Streaming answers | `POST /chat/stream` | Sent sentence by sentence, so private details are masked before they are shown |
| Hybrid search and reranker | `HYBRID_SEARCH`, `RERANK` | Together: right topic in the top 5 for 96 % of test questions (92 % without), about 0.8 s slower |
| Direct Urdu search | `python -m scripts.build_multilingual_index` (about 25 minutes, once) | Used when the translation of an Urdu question fails |
| Report explanation | page "Understand my report", `POST /report` | PDF text is masked on this computer; a photo needs the person's consent |
| Symptom summary as PDF | page "Symptom check" | English, Urdu and Roman Urdu |
| Feedback | buttons under each answer, `POST /feedback` | Stored masked in `data/private/feedback.jsonl` |
| Accounts and limits | `AUTH_REQUIRED=true`, `RATE_LIMIT_*` | Passwords use bcrypt; limits are per server process |
| Chats | sidebar "New chat" and "Your chats", `/chats` | Inside one chat, a follow-up such as "is ka ilaaj?" uses the questions before it; a new chat starts empty. Chats are saved without a login too: for this browser (a secret name in its local storage, `X-Guest` header, 90 days). With an account they are on every device. A switch turns saving off; names and numbers in questions are masked |
| Link to a chat | button "Link to this chat", `GET /shared/{token}` | Anyone who has the link can read that one chat on any device, until the link is switched off. The reader's new questions go into their own copy |
| Health diary | page "Health diary", `/diary` | Symptom, strength 0 to 10 and a note, with a chart and a PDF for the doctor. Only for people who are logged in; names and numbers in notes are masked. Lost on the free cloud when the app restarts, unless `DATABASE_URL` is set |
| Online database | `DATABASE_URL` | Postgres, for example a free project at neon.tech. Keeps accounts, chats, diaries and reports when the cloud app restarts. Without it, files in `data/private`. The connection always uses TLS with a checked certificate, so a provider with its own certificate authority does not work |
| Recovery code | sidebar "Forgot your password?", `/auth/reset` | Shown once after sign-up and used up by a reset. There is no email, so without the code the account is lost |
| Family members | sidebar "Family", `/family` | Up to 8 people in one account, each with their own chats, diary and reports (`X-Member` header) |
| Remembered answers | `ANSWER_CACHE_DAYS` | The first question of a chat is answered from `answers.db` if it was asked before in the same language. Emergency and firewall checks still run; a thumbs down removes the answer |
| Medicine information | page "Medicine information", `POST /medicine` | RxNorm finds the ingredient, openFDA gives the label, an AI rewrites it. Lines with numbers are removed, so no dose is shown. A misspelled name is never guessed |
| Report comparison | page "Understand my report" | Two saved reports side by side. Arithmetic only; results in different units are not compared |
| Doctor visit | page "Prepare for a doctor visit" | Diary, symptom check, reports, medicines and questions in one PDF |
| Icon on the phone | sidebar "Put this on your phone" | A shortcut to the website, not an installed app |
| Website in three languages | sidebar "Language" | English, Urdu (right to left) and Roman Urdu; there is also a "Larger text" switch |
| Next questions | under each answer | Only suggests questions the knowledge base has pages for |
| Chat as PDF | button "Save chat as PDF" | Works without an account |
| Medicine reminder | page "Medicine reminder" | Makes an `.ics` calendar file; the phone does the ringing. It does not check medicines or doses |
| Find care nearby | page "Find care nearby" | With permission the browser gives the position (rounded to about 100 m); OpenStreetMap lists the nearest places with distance and directions. A Google Maps search is offered too, because few specialists are on the free map |
| Short answers | chat | About 80 words. "Explain in more detail" (button or typed) gives the long answer |
| Knowledge gate | `POST /ingest`, `python -m scripts.review_documents` | `/ingest` needs `X-Admin-Token`; suspicious documents wait for a person |
| Source updates | `python -m scripts.refresh_sources` (shows changes), `--apply` (saves them) | Stop the backend before `--apply` |
| WhatsApp | `/whatsapp` webhook | Needs a Meta Business account, a public HTTPS address and the four `WHATSAPP_*` settings |
| Doctor review sheet | `python -m scripts.export_review_sheet` | Writes `results/doctor_review.csv`; the review itself has to be done by a doctor. Printable form: `docs/Doctor_Review_Form.docx` |
| Test with real people | `docs/User_Test_Kit.docx` | Tasks, form and results sheet (Roman Urdu) |

To check the sources every week on Windows (only shows changes, nothing is saved):

```powershell
schtasks /Create /SC WEEKLY /TN "Medquad source check" /TR "cmd /c cd /d <project folder> && .venv\Scripts\python.exe -m scripts.refresh_sources > results\refresh.log"
```

Quality checks: `python -m scripts.quality_eval` (search) and `python -m scripts.quality_answers` (answers, needs the
running backend and uses the LLM quota). Results are in `results/`.

## Running Tests
```powershell
pytest
```

## Docker Deployment
```bash
cp .env.example .env
# Set ANTHROPIC_API_KEY in .env
docker compose up --build
```
- FastAPI docs: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

## Free Deployment (Streamlit Community Cloud)

`deploy/streamlit_cloud/streamlit_app.py` runs the whole app in one Streamlit process: it downloads the prebuilt ChromaDB index from a Hugging Face dataset, starts the FastAPI backend on localhost, and serves the normal UI. Embeddings run through ONNX Runtime (`EMBEDDING_BACKEND=onnx`) instead of torch, so the app uses roughly 300 MB of RAM.

1. On https://share.streamlit.io, create an app from this repo, branch `main`, main file `deploy/streamlit_cloud/streamlit_app.py`. Pick Python 3.12 under Advanced settings.
2. Add secrets:
   ```toml
   GROQ_API_KEY = "..."
   GEMINI_API_KEY = "..."
   HF_TOKEN = "hf_..."   # read token, needed only while the index dataset is private
   DATABASE_URL = "postgresql://..."   # optional, keeps accounts and chats when the app restarts
   ```
3. The cloud runs the trained firewall models as small int8 copies (`models/*_onnx`, made by `python -m scripts.export_firewall_onnx`).
   When you upload a new index dataset, also run `python -m scripts.build_kb_manifest` and copy `data/medshield/kb_manifest.json`
   to `deploy/streamlit_cloud/`, otherwise the firewall drops the new passages.
4. Set `CHROMA_DB_REPO` as a secret to use a different index dataset (default `SabaGull/medquad-chatbot-db`).
