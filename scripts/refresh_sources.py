"""Update the WHO, NHS and MedlinePlus pages in the knowledge base.

    python -m scripts.refresh_sources             # only shows what would change
    python -m scripts.refresh_sources --apply     # indexes the changes (stop the backend first)

Every new passage goes through the knowledge gate. Suspicious ones wait for a person (scripts/review_documents.py).
Old passages of a page are deleted only when the whole new page was fetched and accepted, so a website that is
down, redesigned or tampered with cannot empty the knowledge base.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import requests

from src.config import get_settings
from src.dataset import MedQuADRecord
from src.kb_gate import HeldDocument, KnowledgeGate, save_held
from src.trusted_sources import DEFAULT_HEADERS, TRUSTED_SOURCE_SPECS, TrustedSourceSpec, html_to_records

MIN_SIZE = 0.5  # a page that lost more than half of its text is probably an error page or a new layout


@dataclass(slots=True)
class PageChange:
    spec: TrustedSourceSpec
    problem: str = ""
    accepted: list[MedQuADRecord] = field(default_factory=list)
    held: list[HeldDocument] = field(default_factory=list)
    stale_ids: list[str] = field(default_factory=list)


def fetch(url: str) -> str:
    resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=20)
    resp.raise_for_status()
    return resp.text


def compare_page(spec: TrustedSourceSpec, html: str, gate: KnowledgeGate) -> PageChange:
    change = PageChange(spec)
    current = gate.store.collection.get(where={"doc_id": spec.doc_id}, include=["metadatas"])
    old = {rec_id: (m["question"], m["answer"]) for rec_id, m in zip(current["ids"], current["metadatas"])}
    records = html_to_records(html, spec)
    if sum(len(r.answer) for r in records) < MIN_SIZE * sum(len(a) for _, a in old.values()) or not records:
        change.problem = "the page lost most of its text, nothing was changed"
        return change
    # Ids contain the position on the page, so compare the text itself
    known = set(old.values())
    result = gate.vet([r for r in records if (r.question, r.answer) not in known])
    change.accepted, change.held = result.accepted, result.held
    if not change.held:
        fresh = {(r.question, r.answer) for r in records}
        change.stale_ids = [rec_id for rec_id, text in old.items() if text not in fresh]
    return change


def plan_refresh(
    gate: KnowledgeGate,
    specs: Sequence[TrustedSourceSpec] = TRUSTED_SOURCE_SPECS,
    get: Callable[[str], str] = fetch,
) -> list[PageChange]:
    def load(spec: TrustedSourceSpec) -> tuple[Optional[str], str]:
        try:
            return get(spec.url), ""
        except requests.RequestException as exc:
            return None, type(exc).__name__

    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(load, specs))
    return [
        PageChange(spec, problem=f"could not be opened ({error})") if html is None else compare_page(spec, html, gate)
        for spec, (html, error) in zip(specs, pages)
    ]


def apply_refresh(changes: Sequence[PageChange], gate: KnowledgeGate, cfg: Any, lexical: Any) -> None:
    stale = [i for c in changes for i in c.stale_ids]
    if stale:
        gate.store.collection.delete(ids=stale)
        if gate.manifest is not None:
            for rec_id in stale:
                gate.manifest.pop(rec_id, None)
    accepted = [r for c in changes for r in c.accepted]
    gate.index(accepted, cfg.medshield_kb_manifest_path)
    if stale and not accepted:
        gate.save_manifest(cfg.medshield_kb_manifest_path)
    save_held([h for c in changes for h in c.held], cfg.kb_review_path)
    if lexical is not None and (accepted or stale):
        lexical.rebuild_from_store(gate.store)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="Write the changes (default: only show them)")
    args = parser.parse_args()

    from src.embeddings import create_embedder
    from src.lexical import LexicalIndex
    from src.medshield import InputGuard, MedShield, PHIGuard
    from src.medshield.firewall import create_firewall
    from src.medshield.rag_guard import RAGGuard
    from src.vector_store import ChromaVectorStore

    cfg = get_settings()
    store = ChromaVectorStore(cfg.chroma_persist_dir, cfg.chroma_collection_name)
    embedder = create_embedder(cfg.embedding_backend, cfg.embedding_model_name, cfg.embedding_device, cfg.embedding_batch_size)
    shield = create_firewall(cfg, vector_store=store, embedder=embedder) or MedShield(InputGuard(), RAGGuard(), PHIGuard())
    gate = KnowledgeGate(store, embedder, shield)
    changes = plan_refresh(gate)
    for c in changes:
        if c.problem:
            print(f"!  {c.spec.title}: {c.problem}")
        elif c.accepted or c.held or c.stale_ids:
            print(f"*  {c.spec.title}: {len(c.accepted)} new, {len(c.stale_ids)} old to remove, {len(c.held)} held for review")
            for h in c.held:
                print(f"     held: {', '.join(h.reasons)}: {h.record.answer[:100]!r}")
    print(f"{len(changes)} pages checked: {sum(len(c.accepted) for c in changes)} new passages, "
          f"{sum(len(c.stale_ids) for c in changes)} old, {sum(len(c.held) for c in changes)} held, "
          f"{sum(bool(c.problem) for c in changes)} pages with a problem.")
    if not args.apply:
        print("Nothing was written. Add --apply to save the changes.")
        return
    apply_refresh(changes, gate, cfg, LexicalIndex(cfg.lexical_index_path))
    if (cfg.multilingual_index_dir / "chroma.sqlite3").exists():
        from scripts.build_multilingual_index import sync

        sync(cfg)
    print("Saved. Start the backend again to use the new passages.")


if __name__ == "__main__":
    main()
