"""Document-level policy retrieval benchmark adapted from Adaptive-rag.

See policy_benchmark/LICENSE for the upstream license. This module does not
perform indexing, model downloads, API calls, or model/provider selection.
The caller supplies the exact retrieval function and backend label to evaluate.
"""

from __future__ import annotations

import inspect
import json
import re
import argparse
import asyncio
import hashlib
import importlib
import platform
import os
import time
from datetime import datetime, timezone
from importlib import metadata as package_metadata
from pathlib import Path
from typing import Any, Callable, Sequence

DATASET = Path(__file__).parent / "policy_benchmark" / "rag_eval.jsonl"
_HASH_SUFFIX = re.compile(r"_[0-9a-f]{8}$")


def load_cases(path: Path = DATASET) -> list[dict[str, Any]]:
    """Read the upstream document-label dataset without changing the labels."""
    with path.open(encoding="utf-8") as stream:
        cases = [json.loads(line) for line in stream if line.strip()]
    for case in cases:
        if not case.get("query") or not case.get("relevant_doc_ids"):
            raise ValueError(f"Missing query or relevant_doc_ids: {case.get('id')}")
    return cases


def _field(chunk: Any, name: str, default: Any = None) -> Any:
    return chunk.get(name, default) if isinstance(chunk, dict) else getattr(chunk, name, default)


def document_stem(chunk: Any) -> str:
    """Map Adaptive-rag's `<filename>_<8 hex>` document ID to dataset labels.

    If an adapter emits only a title or source path, those may contain the
    filename stem directly. Missing identifiers are errors, not failed hits.
    """
    doc_id = _field(chunk, "document_id")
    if doc_id:
        return _HASH_SUFFIX.sub("", str(doc_id))
    metadata = _field(chunk, "metadata", {}) or {}
    candidate = _field(chunk, "title") or metadata.get("source") or _field(chunk, "source")
    if not candidate:
        raise ValueError("Retrieved chunk has no document_id, title or source")
    name = str(candidate).replace("\\", "/").rsplit("/", 1)[-1]
    return Path(name).stem


def unique_documents(chunks: Sequence[Any]) -> list[str]:
    """Keep the first ranking of each document, as the upstream runner does."""
    result: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        stem = document_stem(chunk)
        if stem not in seen:
            seen.add(stem)
            result.append(stem)
    return result


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    return {key: round(value, 4) for key, value in {
        "mean": sum(values) / len(values), "min": min(values), "max": max(values)
    }.items()}


async def evaluate_retrieval(
    retrieve: Callable[[str, int], Any],
    *,
    backend: str,
    cases: Sequence[dict[str, Any]] | None = None,
    chunk_limit: int = 5,
) -> dict[str, Any]:
    """Evaluate a sync/async `retrieve(query, chunk_limit)` callback.

    Callback returns ranked chunks. Upstream retrieves 5 *chunks*, then
    deduplicates their document IDs before calculating document-level metrics.
    Errors propagate so an outage is not silently reported as a zero score.
    The supplied backend must describe the provider actually used (including
    any fallback), not just the configured provider.
    """
    if not backend.strip():
        raise ValueError("backend must identify the actual retrieval provider")
    if chunk_limit <= 0:
        raise ValueError("chunk_limit must be positive")
    rows = list(cases if cases is not None else load_cases())
    if not rows:
        raise ValueError("Cannot evaluate an empty dataset")
    values = {key: [] for key in ("precision_at_1", "recall_at_3", "hit_at_1", "hit_at_3", "mrr")}
    details = []
    eval_started = time.perf_counter()
    for row in rows:
        relevant = set(row["relevant_doc_ids"])
        if not relevant:
            raise ValueError(f"No relevant documents for {row.get('id')}")
        query_started = time.perf_counter()
        chunks = retrieve(row["query"], chunk_limit)
        if inspect.isawaitable(chunks):
            chunks = await chunks
        latency_ms = (time.perf_counter() - query_started) * 1000
        docs = unique_documents(list(chunks)[:chunk_limit])
        top1, top3 = docs[:1], docs[:3]
        scores = {
            "precision_at_1": sum(doc in relevant for doc in top1) / len(top1) if top1 else 0.0,
            "recall_at_3": sum(doc in relevant for doc in top3) / len(relevant),
            "hit_at_1": float(any(doc in relevant for doc in top1)),
            "hit_at_3": float(any(doc in relevant for doc in top3)),
            "mrr": next((1.0 / rank for rank, doc in enumerate(docs, 1) if doc in relevant), 0.0),
        }
        for key, score in scores.items():
            values[key].append(score)
        details.append({"id": row.get("id"), "query": row["query"],
                        "relevant_doc_ids": sorted(relevant), "retrieved_doc_ids": docs,
                        "latency_ms": round(latency_ms, 2), **scores})
    return {"backend": backend, "n": len(rows), "chunk_limit": chunk_limit,
            "elapsed_seconds": round(time.perf_counter() - eval_started, 3),
            "retrieval_latency_ms": _summary([case["latency_ms"] for case in details]),
            **{key: _summary(scores) for key, scores in values.items()}, "cases": details}


async def evaluate_adaptive(cases: Sequence[dict[str, Any]], chunk_limit: int,
                            host: str, port: int, factory: Any = None) -> tuple[dict, dict]:
    """Initialize and evaluate the actual AdaptiveKnowledgeBase; failures propagate."""
    if factory is None:
        from mcp.adaptive_knowledge_base import AdaptiveKnowledgeBase
        factory = AdaptiveKnowledgeBase
    kb = factory(chroma_host=host, chroma_port=port)
    started = time.perf_counter()
    await asyncio.to_thread(kb.initialize)
    initialization_seconds = round(time.perf_counter() - started, 3)
    status = kb.status()
    if not status.get("ready") or not status.get("total_chunks"):
        raise RuntimeError(f"Adaptive knowledge base is not ready or empty: {status}")

    async def retrieve(query: str, limit: int):
        return await kb.search_async(query, top_k=limit)

    report = await evaluate_retrieval(retrieve, backend="bm25+bge+rrf+cross-encoder",
                                      cases=cases, chunk_limit=chunk_limit)
    actual = {"embedding_model": status["embedding_model"],
              "rerank_model": status["rerank_model"],
              "embedding_provider": type(kb._embedder).__module__ + "." + type(kb._embedder).__name__,
              "rerank_provider": type(kb._reranker).__module__ + "." + type(kb._reranker).__name__,
              "collection": kb.COLLECTION_NAME, "total_chunks": status["total_chunks"],
              "initialization_seconds": initialization_seconds}
    return report, actual


def _adapter(spec: str) -> Callable[[str, int], Any]:
    module_name, separator, attr = spec.partition(":")
    if not separator or not module_name or not attr:
        raise ValueError("--adapter must be module.path:callable")
    fn = getattr(importlib.import_module(module_name), attr)
    if not callable(fn):
        raise TypeError(f"Adapter is not callable: {spec}")
    return fn


def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("chromadb", "sentence-transformers", "torch", "rank-bm25"):
        try:
            versions[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--adapter", help="importable module:function retrieval adapter")
    mode.add_argument("--adaptive", action="store_true", help="evaluate AdaptiveKnowledgeBase directly")
    parser.add_argument("--backend", help="actual backend, required for custom adapters")
    parser.add_argument("--chroma-host", default=os.getenv("CHROMA_HOST", "localhost"))
    parser.add_argument("--chroma-port", type=int, default=int(os.getenv("CHROMA_PORT", "8001")))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--chunk-limit", type=int, default=5)
    parser.add_argument("--metadata", action="append", default=[], metavar="KEY=VALUE",
                        help="record models, index, corpus version and retrieval settings; repeat as needed")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file; existing files are not overwritten")
    args = parser.parse_args(argv)
    if args.adapter and not args.backend:
        parser.error("--backend is required with --adapter")
    if args.adaptive and args.backend:
        parser.error("--backend cannot override the detected adaptive backend")
    extra: dict[str, str] = {}
    for entry in args.metadata:
        key, sep, value = entry.partition("=")
        if not sep or not key:
            parser.error("--metadata must be KEY=VALUE")
        extra[key] = value
    dataset_bytes = args.dataset.read_bytes()
    actual = {}
    cases = load_cases(args.dataset)
    if args.adaptive:
        report, actual = asyncio.run(evaluate_adaptive(cases, args.chunk_limit,
                                                       args.chroma_host, args.chroma_port))
    else:
        report = asyncio.run(evaluate_retrieval(_adapter(args.adapter), backend=args.backend,
                             cases=cases, chunk_limit=args.chunk_limit))
    report["run"] = {
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "adapter": args.adapter or "mcp.adaptive_knowledge_base:AdaptiveKnowledgeBase",
        "dataset": str(args.dataset),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "versions": _versions(),
        "metadata": extra,
        "actual_backend": actual,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Saved {report['n']} cases to {args.output}")


if __name__ == "__main__":
    main()
