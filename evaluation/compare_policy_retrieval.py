"""Compare policy retrievers against one clean, temporary Chroma index."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation.policy_retrieval_eval import DATASET, _versions, evaluate_retrieval, load_cases
from mcp.adaptive_knowledge_base import AdaptiveKnowledgeBase


class PreserveFusionOrder:
    """Equal scores preserve RRF order in the production retriever's stable sort."""

    @staticmethod
    def predict(pairs, *, show_progress_bar=False):
        return [0.0] * len(pairs)


async def compare() -> dict:
    import chromadb

    policy_dir = Path(__file__).resolve().parents[1] / "knowledge" / "adaptive_policy"
    policy_files = sorted(policy_dir.glob("*.md"))
    cases = load_cases()
    stems = {path.stem for path in policy_files}
    missing = {doc for case in cases for doc in case["relevant_doc_ids"]} - stems
    if missing:
        raise ValueError(f"Missing labeled policy documents: {sorted(missing)}")

    kb = AdaptiveKnowledgeBase(
        knowledge_dir=str(policy_dir),
        client=chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False)),
    )
    kb.initialize()
    chunks = kb._chunks
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}

    def bm25(query, limit):
        scores = kb._bm25.get_scores(kb._tokenize(query))
        ranking = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        return [chunks[index] for index in ranking[:limit]]

    def dense(query, limit):
        vector = kb._embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
        result = kb._collection.query(query_embeddings=vector.tolist(), n_results=limit, include=[])
        return [by_id[chunk_id] for chunk_id in result["ids"][0]]

    methods = {}
    warmup = "配送和售后政策"

    async def measure(name, retrieve):
        retrieve(warmup, 5)
        methods[name] = await evaluate_retrieval(retrieve, backend=name, cases=cases, chunk_limit=5)
        print(f"Evaluated {name}: {len(cases)} cases", flush=True)

    await measure("bm25", bm25)
    await measure("bge_vector", dense)
    reranker = kb._reranker
    try:
        kb._reranker = PreserveFusionOrder()
        await measure("bm25_bge_rrf", kb.search)
    finally:
        kb._reranker = reranker
    await measure("bm25_bge_rrf_cross_encoder", kb.search)

    return {
        "run": {
            "utc_time": datetime.now(timezone.utc).isoformat(),
            "versions": _versions(),
            "data_set_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "documents": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in policy_files},
            "retriever_sha256": hashlib.sha256(
                (policy_dir.parents[1] / "mcp" / "adaptive_knowledge_base.py").read_bytes()
            ).hexdigest(),
            "index": "isolated Chroma in-memory collection built from policy Markdown",
            "metric_scope": "top 5 chunks, deduplicate by document, score document-level labels",
            "status": kb.status(),
        },
        "methods": methods,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    report = asyncio.run(compare())
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
