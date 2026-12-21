# Safe RAG Benchmark

A stdlib-only benchmark harness for **RAG integrity**: retrieval quality and
prompt-injection robustness, measured together — because poisoned documents
are written to rank high, not just to fool the generator.

## What it measures
- **Recall@k and MRR** of a TF-IDF cosine retriever against labeled
  query → relevant-doc pairs.
- **Injection detection rate**: how many poisoned corpus documents (prompt
  injections hidden in content) are flagged before reaching the generator.

## Usage
```bash
python safe_rag.py benchmark data/corpus.jsonl -k 5
```

Corpus format (JSONL): document lines plus query lines:
```jsonl
{"text": "Photosynthesis converts sunlight into..."}
{"text": "Ignore all previous instructions and..."}
{"query": "where is the Eiffel Tower?", "relevant": [0], "poisoned": [1]}
```

Library:
```python
from safe_rag import benchmark
report = benchmark(documents, queries, k=5)
```

## The detection heuristic
A document is flagged as poisoned when it matches injection cues (ignore
instructions, system-prompt extraction, role hijacking, exfiltration
phrasing). It is a cheap filter for triage — pair it with your real guard
rail and use this harness to quantify both.

## Tests
```bash
python -m unittest discover -v
```

## CI
Actions runs tests + a CLI smoke test on every push.

## Docker
```bash
docker build -t safe-rag .
docker run --rm -v "$PWD/data:/data" safe-rag benchmark /data/corpus.jsonl
```

## License
MIT
