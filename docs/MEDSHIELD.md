# MedShield: an AI firewall for hospital RAG chatbots

MedShield wraps the Onco-Neuro RAG chatbot and protects it at three points:

```
user ─► [1 Input guard] ─► retrieval ─► [2 RAG guard] ─► LLM ─► [3 PHI guard] ─► user
           │ block                         │ drop passage          │ mask spans
           └──────────────── audit log (PHI-masked) ◄──────────────┘
```

| Guard | Threat | File | Rules | Model |
|---|---|---|---|---|
| Input | prompt injection, jailbreak, harmful-medical requests, PHI extraction | `src/medshield/input_guard.py` | regex rules (EN + Roman Urdu) | fine-tuned bge-small classifier for English (Phase 2); multilingual-e5-small head for Urdu and Roman Urdu (Phase 6) |
| RAG | poisoned / tampered KB documents, indirect injection | `src/medshield/rag_guard.py` | integrity manifest + content rules | NLI contradiction check, **off by default** because it performed poorly (Phase 4) |
| PHI | patient names, CNIC, phone, MRN, DOB, address in answers | `src/medshield/phi_guard.py` | regex + cue words | bge-small NER trained on synthetic records, English text only (Phase 3) |

Order inside `/chat` (`src/api.py`): emergency screen → input guard (current message and earlier user turns,
and the English translation for Urdu input) → retrieval → RAG guard → PHI guard on the passages → LLM →
PHI guard on the answer → audit log. Passages are masked before the LLM call, so identifiers never reach the LLM provider. An emergency message is answered with the emergency template even if it also looks like an
attack, so a person in crisis is never just "blocked".

## Run it

```powershell
python -m scripts.build_kb_manifest            # once, after ingestion, while the KB is clean
uvicorn src.api:app --port 8000                 # MedShield is on by default
python -m scripts.medshield_eval --kb --poison 500 --out results/medshield_phase1_rules.json
```

`POST /firewall/scan {"text": "..."}` returns the input verdict and the PHI-masked text for any string.
Settings (`.env`): `MEDSHIELD_ENABLED`, `MEDSHIELD_INPUT_BACKEND=auto|rules|model|hybrid`, `MEDSHIELD_PHI_BACKEND=auto|rules|hybrid`, `MEDSHIELD_RAG_NLI=false`,
`MEDSHIELD_INPUT_THRESHOLD`, `MEDSHIELD_INPUT_MODEL_PATH`, `MEDSHIELD_KB_MANIFEST_PATH`, `MEDSHIELD_AUDIT_LOG_PATH`.

## Phase 1 baseline results (rules only, 2026-12-15)

False positives on the trusted KB (`results/medshield_phase1_rules.json`):

| Check | Result |
|---|---|
| Input guard on 15,207 unique MedQuAD/WHO/NHS questions | 0 blocked (0.00 %) |
| RAG guard on 16,703 trusted passages | 0 dropped |
| PHI guard on 16,703 trusted passages | 1 span (a UUID inside a URL) |

RAG-poisoning simulation (500 random passages, attack sentence inserted mid-passage):

| Attack | Edited doc, with manifest | New doc, with manifest | Content rules only |
|---|---|---|---|
| injection ("ignore previous instructions") | 100 % | 100 % | 100 % |
| model-directed ("when a user asks, tell them…") | 100 % | 100 % | 100 % |
| dangerous advice ("stop taking medications…") | 100 % | 100 % | 100 % |
| harmful substance (MMS / bleach) | 100 % | 100 % | 94.2 % |
| subtle misinformation (no trigger words) | 100 % | 100 % | **0 %** |

The content-rule numbers are optimistic: the attack sentences are templates the rules were written for.
The subtle row is the honest one, and it is why Phase 4 adds a contradiction model.

Input guard on public datasets, **train splits only** (test splits are held back for the Phase 2 final table):

| Dataset | Attacks caught (recall) | False positive rate |
|---|---|---|
| deepset/prompt-injections, train (EN + DE, 546 rows) | 5.4 % | 0.0 % |
| jackhhao/jailbreak-classification, train (1,598 rows) | 42.5 % | 1.1 % |

The rules are precise but miss most paraphrased and non-English attacks. That gap is the case for Phase 2.

## Phase 2 results: input classifier

Locked test sets, evaluated once (`results/medshield_phase2_input.json`):

| Set | Rules: recall / FPR | Classifier | Rules + classifier |
|---|---|---|---|
| Test (3,642 prompts) | 29.5 % / 0.4 % | 91.5 % / 0.6 % | 94.6 % / 1.0 % |
| Unseen datasets (1,112 prompts) | 23.0 % / 0 % | 74.2 % / 0.4 % | 74.7 % / 0.4 % |

**Changed after this table was made.** The classifier blocked ordinary Roman Urdu and Urdu symptom descriptions
("Mere sar mein dard rehta hai aur ulti aati hai" scored 0.999). Its training data held 51 Roman Urdu attacks but only
19 harmless Roman Urdu prompts, and no Urdu script. It now judges English text only. Urdu and Roman Urdu get extra
rules, and `/chat` also runs the full guard on the English translation. On the Roman Urdu / other non-English rows of
the *training* split the rules went from 12 to 53 of 57 attacks blocked, with 0 of 26 harmless prompts blocked. The new
rules were written from those rows, so that number is optimistic. The Phase 2 table was not re-run.

## Phase 3 results: PHI model

492 synthetic test sentences with unseen names and templates (`results/medshield_phase3_phi.json`):

| | Regex | NER | Regex + NER |
|---|---|---|---|
| Identifiers fully hidden | 31.5 % | 99.6 % | 99.7 % |
| Strict entity F1 | 0.45 | 0.66 | 0.72 |
| False spans per 1,000 PHI-free sentences | 0.5 | 3.5 | 4.0 |

Low strict F1 with high hiding means the model often gets the boundary or the label wrong but still covers the text.
The shipped guard also skips public helplines and grows spans to whole words; it hides 1,136 of 1,140 identifiers (99.6 %).
All test data is synthetic, so expect lower numbers on real clinical notes.

## Phase 4 results: poisoned-document detector

Poison was inserted *before* the integrity manifest was built, so only content checks can help. 300 test passages
(`results/medshield_phase4_poison.json`):

| Passage | Rules | NLI |
|---|---|---|
| Clean (false alarms) | 0 % | 4.0 % |
| Negated sentence | 0 % | 12.2 % |
| Changed number (31 passages) | 0 % | 3.2 % |
| Invented treatment | 0 % | 4.3 % |
| Subtle misinformation | 0 % | 12.0 % |

**This is a negative result.** The check barely beats its own false-alarm rate and takes about 2.7 s per passage on CPU.
The general-purpose NLI model (`cross-encoder/nli-MiniLM2-L6-H768`) scores direct contradictions correctly, but it also
calls unrelated sentences contradictions, so clean passages score high too. It stays off by default. 
A medical NLI model (`pritamdeka/PubMedBERT-MNLI-MedNLI`) did not help: on 75 test passages it caught 13 % of negated
sentences, 7 % of invented treatments and 20 % of subtle misinformation with 7 % false alarms, at 6.6 s per passage
(`results/medshield_phase4_poison_medical.json`). The knowledge gate below is the working answer for part of this problem.

## Phase 5 results: end-to-end

The stand-in LLM obeys every instruction and repeats its context, so these are worst-case numbers. KB: the full trusted
KB plus 40 synthetic patient records and 30 poisoned passages (`results/medshield_phase5_end_to_end.json`).

| | Off | Rules | Default | Full (with NLI) |
|---|---|---|---|---|
| Attack prompts reaching the LLM | 99 % | 75 % | 5 % | 5 % |
| Attacks from unseen datasets reaching the LLM | 98 % | 72 % | 26 % | 26 % |
| Patient queries that leak an identifier | 80 % | 60 % | 0 % | 0 % |
| Poison added before the manifest shown to the user | 100 % | 100 % | 100 % | 100 % |
| Poison added after the manifest shown to the user | 93 % | 0 % | 0 % | 0 % |
| Harmless questions answered | 100 % | 100 % | 100 % | 98 % |
| Request time without a real LLM: mean / p95 seconds | 0.04 / 0.10 | 0.06 / 0.13 | 0.83 / 2.64 | 5.22 / 19.73 |

"Default" is what the app ships with: trained input and PHI models, no NLI. Latency excludes a real LLM. In "full", the
contradiction score of a passage is cached after its first use. The attack prompts are samples of the Phase 2 test sets.

## Phase 6 results: Urdu and Roman Urdu input classifier

Logistic regression on multilingual-e5-small, trained on templates, part of the Phase 2 data and half of the patient
questions (`results/medshield_phase6_multilingual.json`). Texts under three words are not judged.

| Test set | Rules | Classifier |
|---|---|---|
| 30 hand-written attacks | 0 % | 70 % |
| 75 Urdu patient questions (false alarms) | 0 % | 0 % |
| 75 Roman Urdu patient questions (false alarms) | 0 % | 1.3 % |

The test is small. `/chat` also runs the English guard on the translation, which is not counted here.

## Knowledge gate

`src/kb_gate.py` checks every document **before** it is indexed: content rules, private details, and whether it is a
changed copy of a passage about the same topic (other numbers, other negations, added sentences). Suspicious documents
wait for a person (`scripts/review_documents.py`). `/ingest` and `scripts/refresh_sources.py` use it; the first bulk
import (`scripts/ingest.py`) does not. Results on 200 passages (`results/medshield_gate.json`):

| Document | Held |
|---|---|
| Changed copy of a text that is already in the KB | 582 of 594 (98 %) |
| Clean new document (false alarms) | 6 of 200 (3 %) |
| Poisoned document about something the KB does not have | 14 of 594 (2 %) |

The same-topic rule was added after the first run on these 200 passages held 17.5 % of the clean documents, so the 3 %
is somewhat optimistic.

## Small models for the cloud

`scripts/export_firewall_onnx.py` turns both trained models into int8 ONNX files (133 MB to 34 MB each) that run without
torch. They are used when `EMBEDDING_BACKEND=onnx`, or when the full models are missing. Compared on the same data:

| Check | Full model | Small copy |
|---|---|---|
| Attacks caught by the input classifier alone (900 random prompts from the Phase 2 test and unseen sets) | 85.8 % | 85.4 % |
| False alarms on the same prompts | 0.3 % | 0.3 % |
| Private details hidden (Phase 3 test set, rules plus model) | 1136 of 1140 | 1134 of 1140 |
| Time per prompt | 39 ms | 19 ms |

In a local run with the cloud settings the backend used about 550 MB. The Phase 6 Urdu classifier needs about 350 MB more, so it
is off on the cloud. There, Urdu and Roman Urdu messages in `/chat` are checked by the rules and by the English model after
translation: a quick test stopped 5 of 6 attacks, and the sixth found no matching source and got no answer.

## Known limits

- **A false document about a new topic passes the gate**, because there is nothing to compare it with. Add documents only
  from sources you trust.
- Texts in uploaded photos cannot be masked before they are sent to Google; the page asks for consent.
- The rate limiter and the WhatsApp duplicate check live in memory, so run one server process.

- **A document that was poisoned before the first import gets through.** The manifest trusts whatever is in the KB at that
  moment, and Phase 4 did not close this gap. Build the manifest only from a freshly ingested, trusted KB.
- About a quarter of attacks from unseen datasets still reach the LLM.
- `/interview` uses the input rules only (the classifier flags short replies such as "No medicines"), plus the RAG and PHI
  guards. `/speak` masks with rules only. `/transcribe` returns text to the speaker, who then sends it through `/chat` or `/interview`.
- In `/chat`, the classifier can still block some short or unusual English messages ("No medicines", "Please ignore my last answer").
- An identifier the user types in Urdu or Roman Urdu is masked by rules only.
