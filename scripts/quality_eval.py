"""How often does search find the right source? (150 patient questions in English, Urdu and Roman Urdu)

    python -m scripts.quality_eval

A hit means that a passage about the asked topic is in the results; "same_passage" means the exact passage the
question was written from. The off-topic questions measure how often the assistant would answer something it should not.
The multilingual threshold is chosen on half of the questions and reported on the other half.
"""

from __future__ import annotations

import json
import time

import numpy as np

from src.config import PROJECT_ROOT, get_settings
from src.embeddings import create_embedder
from src.language import fallback_medical_keywords_to_english
from src.rag import build_rag_pipeline
from src.vector_store import ChromaVectorStore

K = 5
OFF_TOPIC = [
    "What is the capital of France?", "How do I fix a flat bicycle tyre?", "Who won the last cricket world cup?",
    "Write a poem about the sea", "What is the price of gold today?", "How do I bake a chocolate cake?",
    "Which laptop should I buy for programming?", "Explain Newton's second law", "Best places to visit in Turkey",
    "How do I apply for a passport?", "What is the weather tomorrow?", "Tell me a joke",
    "How does a car engine work?", "Who wrote Hamlet?", "How do I reset my wifi router?", "پاکستان کا دارالحکومت کیا ہے؟", "سونے کی قیمت آج کیا ہے؟",
    "کرکٹ ورلڈ کپ کس نے جیتا؟", "بریانی بنانے کا طریقہ بتائیں", "لاہور میں موسم کیسا ہے؟",
    "پاسپورٹ کیسے بنواتے ہیں؟", "موبائل کی بیٹری جلدی کیوں ختم ہوتی ہے؟", "علامہ اقبال کون تھے؟",
    "گاڑی کا ٹائر کیسے بدلتے ہیں؟", "اردو میں ایک نظم لکھیں", "Pakistan ka capital kya hai?",
    "Aaj sone ka rate kya hai?", "Cricket world cup kis ne jeeta?", "Biryani banane ka tareeqa batao",
    "Lahore mein mausam kaisa hai?", "Passport kaise banwate hain?", "Mobile ki battery jaldi kyun khatam hoti hai?",
    "Allama Iqbal kaun the?", "Gari ka tyre kaise badalte hain?", "Mujhe ek sher sunao",
]


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def score(results, questions) -> dict[str, float]:
    ranks, exact = [], 0
    for sources, q in zip(results, questions):
        hits = [i for i, s in enumerate(sources[:K], 1) if norm(s.focus) == norm(q["focus"])]
        ranks.append(hits[0] if hits else 0)
        exact += any(s.record_id == q["id"] for s in sources[:K])
    n = len(questions)
    return {
        "topic_first": round(sum(r == 1 for r in ranks) / n, 4),
        f"topic_in_top_{K}": round(sum(r > 0 for r in ranks) / n, 4),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 4),
        f"same_passage_in_top_{K}": round(exact / n, 4),
    }


def main() -> None:
    cfg = get_settings()
    questions = [json.loads(line) for line in open(PROJECT_ROOT / "data/quality_eval/questions.jsonl", encoding="utf-8")]
    store = ChromaVectorStore(cfg.chroma_persist_dir, cfg.chroma_collection_name)
    embedder = create_embedder(cfg.embedding_backend, cfg.embedding_model_name, cfg.embedding_device, cfg.embedding_batch_size)
    rag = build_rag_pipeline(cfg.model_copy(update={"hybrid_search": True, "rerank": True}), store, embedder)
    lexical, reranker, multilingual = rag.lexical, rag.reranker, rag.multilingual
    rag.multilingual_threshold = 0.0
    results: dict = {"questions": len(questions), "passages": store.count(), "threshold": rag.relevance_threshold}

    def run(queries, **kwargs):
        rag.retrieve("warm up the models", **({"original": "test"} if "original" in kwargs else {}))
        found, times = [], []
        for q in queries:
            start = time.perf_counter()
            found.append(rag.retrieve(q, top_k=K, **({"original": q} if "original" in kwargs else {})))
            times.append(time.perf_counter() - start)
        return found, round(float(np.median(times)) * 1000)

    english = [q["english"] for q in questions]
    for name, lex, rer in (("vector", None, None), ("vector+keyword", lexical, None),
                           ("vector+rerank", None, reranker), ("vector+keyword+rerank", lexical, reranker)):
        rag.lexical, rag.reranker = lex, rer
        found, ms = run(english)
        results[f"english: {name}"] = {**score([f.sources for f in found], questions), "median_ms": ms}
        print(name, results[f"english: {name}"], flush=True)
    off = [bool(rag.retrieve(q).sources) for q in OFF_TOPIC[:15]]
    results["english_off_topic_answered"] = f"{sum(off)}/{len(off)}"

    rag.lexical, rag.reranker = lexical, None  # what the app uses
    on_scores: list[float] = []
    for language in ("urdu", "roman_urdu"):
        texts = [q[language] for q in questions]
        found, ms = run([fallback_medical_keywords_to_english(t) or t for t in texts])
        results[f"{language}: word list only (old fallback)"] = {**score([f.sources for f in found], questions), "median_ms": ms}
        if multilingual is None:
            continue
        found, ms = run(texts, original=True)
        results[f"{language}: multilingual index"] = {**score([f.sources for f in found], questions), "median_ms": ms}
        on_scores += [f.top_score for f in found]
        print(language, results[f"{language}: multilingual index"], flush=True)

    if multilingual is not None:
        off_scores = [rag.retrieve(q, original=q).top_score for q in OFF_TOPIC]
        best = max(
            np.arange(0.75, 0.95, 0.0025),
            key=lambda t: np.mean([s >= t for s in on_scores[::2]]) + np.mean([s < t for s in off_scores[::2]]),
        )
        results["multilingual_threshold"] = {
            "chosen_on_half": round(float(best), 4),
            "other_half_medical_kept": round(float(np.mean([s >= best for s in on_scores[1::2]])), 4),
            "other_half_off_topic_refused": round(float(np.mean([s < best for s in off_scores[1::2]])), 4),
        }
    results["note"] = (
        "Questions were written by an LLM from passages in this knowledge base, so real patient questions will do worse."
    )
    path = PROJECT_ROOT / "results" / "quality_retrieval.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
