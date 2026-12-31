"""Dependency-free benchmark self-tests; does not call models or Docker."""
import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.policy_retrieval_eval import document_stem, evaluate_adaptive, evaluate_retrieval, load_cases


async def fixture_retriever(query, limit):
    return [{"document_id": "faq_12345678"}]


class PolicyRetrievalEvalTests(unittest.TestCase):
    def test_dataset_and_doc_id(self):
        cases = load_cases()
        self.assertGreater(len(cases), 0)
        self.assertEqual(document_stem({"document_id": "return_policy_deadbeef"}), "return_policy")
        self.assertEqual(document_stem({"title": "shipping.md"}), "shipping")

    def test_metrics_deduplicate_and_limit(self):
        async def retrieve(query, limit):
            self.assertEqual(limit, 5)
            return [{"document_id": s} for s in [
                "shipping_12345678", "shipping_12345678", "faq_12345678",
                "return_policy_12345678", "other_12345678", "late_12345678"]]

        cases = [{"id": "example", "query": "example", "relevant_doc_ids": ["faq", "return_policy"]}]
        result = asyncio.run(evaluate_retrieval(retrieve, backend="test-stub", cases=cases))
        self.assertEqual(result["cases"][0]["retrieved_doc_ids"], ["shipping", "faq", "return_policy", "other"])
        self.assertEqual(result["precision_at_1"]["mean"], 0.0)
        self.assertEqual(result["recall_at_3"]["mean"], 1.0)
        self.assertEqual(result["hit_at_3"]["mean"], 1.0)
        self.assertEqual(result["mrr"]["mean"], 0.5)
        self.assertGreaterEqual(result["cases"][0]["latency_ms"], 0)
        self.assertIn("retrieval_latency_ms", result)

    def test_adaptive_evaluation_uses_initialized_backend(self):
        class FakeKB:
            COLLECTION_NAME = "fixture"
            def __init__(self, chroma_host, chroma_port):
                self._embedder = object()
                self._reranker = object()
                self.ready = False
            def initialize(self):
                self.ready = True
            def status(self):
                return {"ready": self.ready, "total_chunks": 1,
                        "embedding_model": "fixture-embed", "rerank_model": "fixture-rerank"}
            async def search_async(self, query, top_k):
                return [{"document_id": "faq_12345678"}]
        cases = [{"id": "q1", "query": "q", "relevant_doc_ids": ["faq"]}]
        report, actual = asyncio.run(evaluate_adaptive(cases, 5, "localhost", 8001, factory=FakeKB))
        self.assertEqual(report["hit_at_1"]["mean"], 1.0)
        self.assertEqual(actual["embedding_model"], "fixture-embed")
        self.assertEqual(actual["collection"], "fixture")

    def test_adaptive_backend_does_not_hide_initialization_failure(self):
        class BrokenKB:
            def __init__(self, **kwargs):
                pass
            def initialize(self):
                raise RuntimeError("models unavailable")
        with self.assertRaisesRegex(RuntimeError, "models unavailable"):
            asyncio.run(evaluate_adaptive([{"query": "q", "relevant_doc_ids": ["faq"]}],
                                          5, "localhost", 8001, factory=BrokenKB))

    def test_missing_identifiers_and_errors_are_not_silenced(self):
        with self.assertRaises(ValueError):
            document_stem({"content": "no id"})
        def failing(query, limit):
            raise RuntimeError("retrieval unavailable")
        with self.assertRaises(RuntimeError):
            asyncio.run(evaluate_retrieval(failing, backend="test", cases=[{
                "query": "q", "relevant_doc_ids": ["faq"]}]))

    def test_cli_saves_run_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "tiny.jsonl"
            output = root / "report.json"
            dataset.write_text(json.dumps({"id": "t1", "query": "q", "relevant_doc_ids": ["faq"]}), encoding="utf-8")
            subprocess.run([sys.executable, "-m", "evaluation.policy_retrieval_eval",
                "--adapter", "evaluation.test_policy_retrieval_eval:fixture_retriever", "--backend", "stub",
                "--dataset", str(dataset), "--output", str(output), "--metadata", "model=stub"], check=True)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["n"], 1)
            self.assertEqual(report["run"]["metadata"]["model"], "stub")
            self.assertEqual(len(report["run"]["dataset_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
