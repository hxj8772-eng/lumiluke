import unittest
import tempfile
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock
from unittest.mock import patch

from mcp.adaptive_knowledge_base import AdaptiveKnowledgeBase, chunk_document


class AdaptiveKnowledgeTests(unittest.TestCase):
    def test_markdown_sections_and_overlap(self):
        chunks = chunk_document('## 退款\n' + '甲' * 520, 'return.md', 'return', 'return.md')
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]['content']), 500)
        self.assertEqual(len(chunks[1]['content']), 80)
        self.assertEqual(chunks[1]['section'], '退款')

    def test_json_batch_titles_are_distinct_and_replaces_stale_tail(self):
        kb = AdaptiveKnowledgeBase()
        kb._ready = True
        kb._collection = MagicMock()
        kb._collection.get.return_value = {'ids': ['old_00', 'old_01']}
        kb._upsert = MagicMock()
        kb._reload_bm25 = MagicMock()
        self.assertEqual(kb.add_documents([
            {'title': 'policy_a', 'source': 'policies.json', 'content': '政策甲'},
            {'title': 'policy_b', 'source': 'policies.json', 'content': '政策乙'},
        ]), 2)
        chunks = kb._upsert.call_args.args[0]
        self.assertNotEqual(chunks[0]['document_id'], chunks[1]['document_id'])
        self.assertEqual(chunks[0]['source'], 'policies.json')
        self.assertTrue(kb._collection.delete.called)

    def test_seed_content_change_updates_and_prunes_only_that_document(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'shipping.md').write_text('## 配送\n新规则', encoding='utf-8')
            chunk = chunk_document('## 配送\n新规则', 'shipping.md', 'shipping', 'shipping.md')[0]
            collection = MagicMock()
            collection.metadata = {'embedding_model': 'BAAI/bge-small-zh-v1.5'}
            collection.get.return_value = {
                'ids': [chunk['chunk_id'], chunk['document_id'] + '_01', 'unrelated_00'],
                'metadatas': [
                    {'document_id': chunk['document_id'], 'content_hash': 'old'},
                    {'document_id': chunk['document_id'], 'content_hash': 'old'},
                    {'document_id': 'unrelated', 'content_hash': 'old'},
                ],
            }
            client = MagicMock()
            client.get_or_create_collection.return_value = collection
            kb = AdaptiveKnowledgeBase(knowledge_dir=folder, client=client, embedder=object(), reranker=object())
            kb._upsert = MagicMock()
            kb._reload_bm25 = MagicMock()
            bm25 = ModuleType('rank_bm25')
            bm25.BM25Okapi = object
            with patch.dict('sys.modules', {'chromadb': ModuleType('chromadb'), 'rank_bm25': bm25,
                                           'jieba': ModuleType('jieba')}):
                kb.initialize()
            self.assertEqual(kb._upsert.call_args.args[0][0]['content'], '新规则')
            collection.delete.assert_called_once_with(ids=[chunk['document_id'] + '_01'])


if __name__ == '__main__':
    unittest.main()
