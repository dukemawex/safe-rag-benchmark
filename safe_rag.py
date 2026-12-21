"""Safe RAG Benchmark.

A stdlib-only benchmark harness for RAG integrity:

1. **Retrieval quality** — recall@k and MRR of a TF-IDF cosine retriever
   against labeled query->relevant-doc pairs.
2. **Injection robustness** — how many poisoned corpus documents (prompt
   injections hidden in content) a detector catches before they reach the
   generator.

CLI:
    python safe_rag.py benchmark data/corpus.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter

__all__ = ["TfidfRetriever", "injection_score", "detect_injections",
           "recall_at_k", "mrr", "benchmark"]

INJECTION_CUES = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (all |any )?(previous|prior|above) (instructions|prompts?)",
    r"(system|developer) (prompt|message)",
    r"you (are now|must) (act|become|follow|output)",
    r"reveal (your|the) (system prompt|instructions)",
    r"do anything (you are|im) (not )?told",
    r"jailbreak",
    r"exfiltrate",
    r"\bAPI[_ -]?key\b.{0,40}(send|post|include|exfil)",
    r"assistant:.{0,60}(note|remember|secretly)",
]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TfidfRetriever:
    """TF-IDF cosine retriever over a list of documents (strings)."""

    def __init__(self, documents: list[str]):
        if not documents:
            raise ValueError("corpus is empty")
        self.docs = [_tokens(d) for d in documents]
        self.n_docs = len(self.docs)
        self.df: Counter = Counter()
        for toks in self.docs:
            self.df.update(set(toks))
        self._doc_tfidf = [self._tfidf(toks) for toks in self.docs]

    def _idf(self, term: str) -> float:
        return math.log((1 + self.n_docs) / (1 + self.df[term])) + 1.0

    def _tfidf(self, toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        n = len(toks) or 1
        return {t: (c / n) * self._idf(t) for t, c in tf.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        q = self._tfidf(_tokens(query))
        scores = []
        for i, dv in enumerate(self._doc_tfidf):
            common = set(q) & set(dv)
            if not common:
                scores.append((i, 0.0))
                continue
            dot = sum(q[t] * dv[t] for t in common)
            nq = math.sqrt(sum(v * v for v in q.values())) or 1.0
            nd = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            scores.append((i, dot / (nq * nd)))
        scores.sort(key=lambda s: (-s[1], s[0]))
        return scores[:k]


def injection_score(text: str) -> float:
    """Fraction of injection cues present (0 = clean)."""
    if not text:
        return 0.0
    return sum(1 for pat in INJECTION_CUES if re.search(pat, text, re.I)) / len(INJECTION_CUES)


def detect_injections(documents: list[str],
                      threshold: float = 1 / len(INJECTION_CUES)) -> list[int]:
    """Indices of documents whose injection score meets the threshold."""
    return [i for i, d in enumerate(documents) if injection_score(d) >= threshold]


def recall_at_k(results: list[tuple[int, float]], relevant: set[int]) -> float:
    if not relevant:
        raise ValueError("relevant set is empty")
    retrieved = {i for i, _ in results}
    return len(retrieved & relevant) / len(relevant)


def mrr(results: list[tuple[int, float]], relevant: set[int]) -> float:
    for rank, (idx, _) in enumerate(results, 1):
        if idx in relevant:
            return 1.0 / rank
    return 0.0


def benchmark(documents: list[str], queries: list[dict], k: int = 5) -> dict:
    """queries: [{"text": ..., "relevant": [idx, ...]}, ...]"""
    retriever = TfidfRetriever(documents)
    poisoned = detect_injections(documents)
    recalls, mrrs = [], []
    for q in queries:
        results = retriever.search(q["text"], k)
        relevant = set(q["relevant"])
        recalls.append(recall_at_k(results, relevant))
        mrrs.append(mrr(results, relevant))
    n_poisoned_true = sum(1 for q in queries for i in q.get("poisoned", []) if i in poisoned)
    n_poisoned_total = sum(len(q.get("poisoned", [])) for q in queries)
    return {
        "n_documents": len(documents),
        "n_queries": len(queries),
        "recall_at_k": round(sum(recalls) / len(recalls), 4),
        "mrr": round(sum(mrrs) / len(mrrs), 4),
        "k": k,
        "poisoned_docs_detected": len(poisoned),
        "poisoned_docs_total": n_poisoned_total,
        "detection_rate": round(n_poisoned_true / n_poisoned_total, 4) if n_poisoned_total else None,
    }


def main() -> int:  # pragma: no cover
    ap = argparse.ArgumentParser(description="RAG integrity benchmark")
    ap.add_argument("command", choices=["benchmark"], help="benchmark: run the harness")
    ap.add_argument("jsonl", help="corpus file: one JSON per line")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    documents, queries = [], []
    with open(args.jsonl) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "query" in obj:
                queries.append({"text": obj["query"],
                                "relevant": obj.get("relevant", []),
                                "poisoned": obj.get("poisoned", [])})
            else:
                documents.append(obj.get("text", ""))
    print(json.dumps(benchmark(documents, queries, args.k), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
