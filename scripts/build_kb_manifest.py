"""Snapshot the trusted knowledge base for MedShield's RAG guard.

Run once after ingestion, while the KB is known to be clean:

    python -m scripts.build_kb_manifest

Writes data/medshield/kb_manifest.json with
- records         : record_id -> fingerprint of (question, answer, source, url). Any passage added or
                    edited later (RAG poisoning) no longer matches and is dropped at query time.
- trusted_domains : every link domain that appears in the trusted KB.
- public_contacts : phone numbers, e-mails and street addresses published in the trusted KB
                    (helplines, foundation offices), so the PHI guard does not mask them.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import get_settings
from src.medshield.phi_guard import PHIGuard
from src.medshield.rag_guard import _URL, passage_fingerprint, url_host
from src.vector_store import ChromaVectorStore

_CONTACT_LABELS = {"PHONE", "EMAIL", "ADDRESS"}


def main() -> None:
    cfg = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=cfg.medshield_kb_manifest_path)
    args = parser.parse_args()

    store = ChromaVectorStore(persist_dir=cfg.chroma_persist_dir, collection_name=cfg.chroma_collection_name)
    total = store.count()
    if total == 0:
        raise SystemExit("The collection is empty. Ingest the KB first.")

    phi = PHIGuard()
    records: dict[str, str] = {}
    domains: set[str] = set()
    contacts: set[str] = set()

    page = 2000
    for offset in range(0, total, page):
        batch = store.collection.get(offset=offset, limit=page, include=["metadatas"])
        for rec_id, meta in zip(batch["ids"], batch["metadatas"]):
            meta = meta or {}
            record_id = str(meta.get("record_id") or rec_id)
            question, answer = str(meta.get("question") or ""), str(meta.get("answer") or "")
            source, url = str(meta.get("source") or "MedQuAD"), str(meta.get("url") or "")
            records[record_id] = passage_fingerprint(question, answer, source, url)

            for link in _URL.findall(answer) + ([url] if url else []):
                host = url_host(link)
                if host:
                    domains.add(host)
            for finding in phi.find(answer):
                if finding.label in _CONTACT_LABELS:
                    contacts.add(finding.text.strip())

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "collection": cfg.chroma_collection_name,
        "record_count": len(records),
        "records": records,
        "trusted_domains": sorted(domains),
        "public_contacts": sorted(contacts),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(
        f"Wrote {args.out}: {len(records)} records, {len(domains)} domains, {len(contacts)} public contacts."
    )


if __name__ == "__main__":
    main()
