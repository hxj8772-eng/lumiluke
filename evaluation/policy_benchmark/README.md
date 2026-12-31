# Policy retrieval benchmark

`rag_eval.jsonl` is copied unchanged from [Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag), `eval/dataset/rag_eval.jsonl`. It contains policy questions and document-level relevance labels; their origin as production-user questions has not been established. Upstream's MIT copyright and license are preserved in `LICENSE`.

`evaluation.policy_retrieval_eval.evaluate_retrieval` accepts a callback `retrieve(query, chunk_limit)` returning ranked chunks (a list or an awaitable resolving to one). Results should include `document_id`, preferably Adaptive-rag's `<filename>_<8-hex-path-hash>`. An exact filename stem in `title` or a source path is also supported. The benchmark first limits to five chunks, then removes duplicate documents while preserving order. It reports Precision@1, Recall@3, Hit@1, Hit@3, and MRR using the same document-level definitions as upstream, plus per-question details.

Example, with a real adapter whose actual retrieval path and fallback are known:

```python
from evaluation.policy_retrieval_eval import evaluate_retrieval

async def retrieve(query, limit):
    return await actual_retriever(query, top_k=limit)

report = await evaluate_retrieval(retrieve, backend="actual backend and version")
```

For a reproducible JSON report, place such a `retrieve(query, limit)` adapter in an importable module and run from EchoMind:

```powershell
python -m evaluation.policy_retrieval_eval `
  --adapter my_adapter:retrieve --backend "actual backend including fallbacks" `
  --metadata "embedding=actual-model-and-revision" --metadata "reranker=actual-model-and-revision" `
  --metadata "corpus=source-and-version" --metadata "index=configuration-and-version" `
  --output policy_report.json
```

`my_adapter` is an example. To evaluate Lumi's actual AdaptiveKnowledgeBase directly, with its real BGE embedding, BM25/RRF and CrossEncoder, run from an environment with its dependencies, model weights, and access to the existing Chroma server:

```powershell
python -m evaluation.policy_retrieval_eval --adaptive --chroma-host localhost --chroma-port 8001 --output policy_report.json
```

Inside the backend container, use `--chroma-host chromadb --chroma-port 8000` instead. Initialization may download models and upsert missing policy chunks. The evaluator raises an error if initialization fails or the collection is empty; it does not silently substitute an alternative backend. It records the initialized model/provider names, collection, chunk count and initialization time, plus per-query retrieval latency and total evaluation time. These are local retrieval timings, not end-to-end chat latency. Record model revisions, corpus and index configuration via `--metadata`; weights and index are not snapshotted. Existing output files are never overwritten. Use the same labels and configuration for valid comparisons.

Do not claim a particular score until this has been run with the imported documents, and confirm the actual embedding/reranker rather than silently labeling fallbacks as the intended models. `recall_at_3` is macro-averaged document recall, not the percentage of questions with any hit (`hit_at_3`). The small set and its label quality limit generalization. No LLM judge, response correctness, end-to-end chat latency, or cost measurement is performed here.

Self-test without models: `python -m unittest evaluation.test_policy_retrieval_eval -v` from the EchoMind directory.
