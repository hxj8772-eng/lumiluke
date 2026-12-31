"""Adaptive-RAG-inspired policy retrieval behind Lumi's knowledge tool.

The section/window chunking, jieba BM25, RRF and BGE model choices are adapted
from JEen-wang/Adaptive-rag; see knowledge/ADAPTIVE_RAG_LICENSE.txt.
Vectors are stored separately from the original knowledge and memory collections.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)
_HEADING = re.compile(r"^#{1,3}\s+(.*)$")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"), None)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CJK_BREAK = re.compile(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.translate(_ZERO_WIDTH))
    text = _CJK_BREAK.sub("", _CONTROL.sub("", text))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[^\S\n]+", " ", text)).strip()


def _sections(text: str) -> list[tuple[str, str]]:
    sections, buffer, heading = [], [], "body"
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            if buffer:
                sections.append((heading, "\n".join(buffer)))
                buffer = []
            heading = match.group(1).strip()
        else:
            buffer.append(line)
    if buffer:
        sections.append((heading, "\n".join(buffer)))
    return sections or [("body", text)]


def _window(text: str, size: int = 500, overlap: int = 60) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    pieces, start = [], 0
    while start < len(cleaned):
        end = min(len(cleaned), start + size)
        pieces.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return pieces


def _document_id(filename: str) -> str:
    path = Path(filename)
    stem = path.stem.lower().replace(" ", "_")
    digest = hashlib.sha1(path.name.lower().encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}"


def _category(stem: str) -> str:
    prefixes = {
        "return": "return_policy", "exchange": "return_policy", "missing": "return_policy",
        "refund": "return_policy", "shipping": "shipping", "logistics": "shipping",
        "pickup": "shipping", "cross_border": "shipping", "warranty": "warranty",
        "repair": "warranty", "coupon": "coupon", "promo": "coupon", "gift_card": "coupon",
        "live": "coupon", "installment": "payment", "payment": "payment", "invoice": "payment",
        "size": "product", "product": "product", "install": "product", "restock": "product",
        "packaging": "product", "account": "account", "privacy": "account",
        "membership": "account", "points": "account", "complaint": "aftersale",
        "handoff": "aftersale", "aftersale": "aftersale", "price_protect": "aftersale",
    }
    return next((category for prefix, category in prefixes.items() if stem.lower().startswith(prefix)), "faq")


def chunk_document(text: str, filename: str, title: str, source: str) -> list[dict]:
    """Adaptive's deterministic document/chunk IDs and Markdown windows."""
    document_id = _document_id(filename)
    chunks = []
    for section, body in _sections(text):
        for piece in _window(body):
            content = _normalize(piece)
            if not content:
                continue
            index = len(chunks)
            chunks.append({
                "chunk_id": f"{document_id}_{index:02d}", "document_id": document_id,
                "document_stem": Path(filename).stem, "title": title, "content": content,
                "source": source, "section": _normalize(section), "chunk_index": index,
                "category": _category(Path(filename).stem), "policy_version": "v1",
            })
    return chunks


class AdaptiveKnowledgeBase:
    """Persistent BGE vectors + in-process BM25/RRF + CrossEncoder reranking."""

    COLLECTION_NAME = "adaptive_policy_bge"
    handles_full_retrieval = True

    def __init__(self, chroma_host: str = "localhost", chroma_port: int = 8000,
                 chroma_path: str = "./data/chroma", *, knowledge_dir: Optional[str] = None,
                 embedding_model: str = "BAAI/bge-small-zh-v1.5",
                 rerank_model: str = "BAAI/bge-reranker-base", embedder: Any = None,
                 reranker: Any = None, client: Any = None):
        self._host, self._port = chroma_host, chroma_port
        self._path = chroma_path
        self._knowledge_dir = Path(knowledge_dir or Path(__file__).resolve().parents[1] / "knowledge" / "adaptive_policy")
        self._embedding_name, self._rerank_name = embedding_model, rerank_model
        self._embedder, self._reranker, self._client = embedder, reranker, client
        self._collection = None
        self._lock = threading.RLock()
        self._ready = False
        self._error = None
        self._chunks: list[dict] = []
        self._bm25 = None

    def initialize(self) -> None:
        with self._lock:
            if self._ready:
                return
            # Retry after transient downloads or service failures; expose latest error via status().
            self._error = None
            try:
                import chromadb
                from rank_bm25 import BM25Okapi
                import jieba
                if self._embedder is None or self._reranker is None:
                    from sentence_transformers import SentenceTransformer, CrossEncoder
                    if self._embedder is None:
                        self._embedder = SentenceTransformer(self._embedding_name, device="cpu")
                    if self._reranker is None:
                        self._reranker = CrossEncoder(self._rerank_name, device="cpu", max_length=512)
                if self._client is None:
                    # Fail visibly rather than quietly writing to a different local database.
                    self._client = chromadb.HttpClient(host=self._host, port=self._port,
                        settings=chromadb.Settings(anonymized_telemetry=False))
                    self._client.heartbeat()
                self._collection = self._client.get_or_create_collection(
                    name=self.COLLECTION_NAME,
                    metadata={"hnsw:space": "cosine", "embedding_model": self._embedding_name},
                )
                if (self._collection.metadata or {}).get("embedding_model") != self._embedding_name:
                    raise RuntimeError("现有索引的 embedding 模型不匹配，不能混用向量")
                current = self._collection.get(include=['metadatas'])
                metadata_by_id = {key: (meta or {}) for key, meta in zip(current['ids'], current['metadatas'])}
                existing = {key: meta.get('content_hash') for key, meta in metadata_by_id.items()}
                incoming = []
                for path in sorted(self._knowledge_dir.glob("*.md")):
                    incoming.extend(chunk_document(path.read_text(encoding="utf-8"), path.name,
                                                   path.stem, path.name))
                missing = [chunk for chunk in incoming if existing.get(chunk['chunk_id']) != hashlib.sha256(chunk['content'].encode('utf-8')).hexdigest()]
                self._upsert(missing)
                incoming_ids = {chunk['chunk_id'] for chunk in incoming}
                document_ids = {chunk['document_id'] for chunk in incoming}
                stale = [key for key, meta in metadata_by_id.items()
                         if meta.get('document_id') in document_ids and key not in incoming_ids]
                if stale:
                    self._collection.delete(ids=stale)
                self._reload_bm25(BM25Okapi, jieba)
                self._ready = True
                logger.info("Adaptive RAG ready: %s chunks, embedding=%s, rerank=%s",
                            len(self._chunks), self._embedding_name, self._rerank_name)
            except Exception as exc:
                self._error = str(exc)
                logger.exception("Adaptive RAG unavailable")
                raise

    def _upsert(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        # Bounded batches avoid Chroma's maximum request size for larger uploads.
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            vectors = self._embedder.encode([c['content'] for c in batch], normalize_embeddings=True,
                                            show_progress_bar=False)
            if hasattr(vectors, 'tolist'):
                vectors = vectors.tolist()
            self._collection.upsert(ids=[c['chunk_id'] for c in batch],
                documents=[c['content'] for c in batch], embeddings=vectors,
                metadatas=[{**{k: v for k, v in c.items() if k not in ('content', 'chunk_id')},
                            'content_hash': hashlib.sha256(c['content'].encode('utf-8')).hexdigest()} for c in batch])

    def _reload_bm25(self, bm25_class: Any = None, jieba_module: Any = None) -> None:
        if bm25_class is None:
            from rank_bm25 import BM25Okapi as bm25_class
        if jieba_module is None:
            import jieba as jieba_module
        data = self._collection.get(include=['documents', 'metadatas'])
        self._chunks = [dict(meta or {}, chunk_id=chunk_id, content=doc or "")
                        for chunk_id, doc, meta in zip(data['ids'], data['documents'], data['metadatas'])]
        self._bm25 = bm25_class([self._tokenize(c['content'], jieba_module) for c in self._chunks]) if self._chunks else None

    @staticmethod
    def _tokenize(text: str, jieba_module: Any = None) -> list[str]:
        if jieba_module is None:
            import jieba as jieba_module
        return [token for token in jieba_module.lcut(text.strip().lower()) if token.strip()]

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        self.initialize()
        with self._lock:
            if not self._chunks or not query.strip():
                return []
            candidate_k = min(len(self._chunks), max(top_k * 4, 20))
            scores = self._bm25.get_scores(self._tokenize(query))
            lexical = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:candidate_k]
            vector = self._embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
            if hasattr(vector, 'tolist'):
                vector = vector.tolist()
            dense = self._collection.query(query_embeddings=vector, n_results=candidate_k, include=[])
            lookup = {chunk['chunk_id']: chunk for chunk in self._chunks}
            lexical_ids = [self._chunks[i]['chunk_id'] for i in lexical]
            scores_rrf: dict[str, float] = {}
            for ranking in (lexical_ids, dense['ids'][0]):
                for rank, chunk_id in enumerate(ranking, 1):
                    scores_rrf[chunk_id] = scores_rrf.get(chunk_id, 0.0) + 1.0 / (60 + rank)
            candidates = [lookup[cid] for cid in sorted(scores_rrf, key=scores_rrf.get, reverse=True) if cid in lookup][:candidate_k]
            raw = self._reranker.predict([(query, c['content']) for c in candidates], show_progress_bar=False)
            ranked = sorted(zip(candidates, raw), key=lambda pair: float(pair[1]), reverse=True)[:top_k]
            return [dict(c, score=float(score), chunk=c['chunk_index'], chunk_number=c['chunk_index'] + 1,
                         retrieval_method='bm25_bge_rrf_cross_encoder') for c, score in ranked]

    async def search_async(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.search, query, top_k)

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict]:
        return await self.search_async(params.get('query', ''), top_k=max(1, min(int(params.get('top_k', 5)), 50)))

    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        self.initialize()
        with self._lock:
            chunks = []
            for doc in documents:
                title = str(doc.get('title') or 'untitled')
                source = str(doc.get('source') or '').strip()
                source_name = Path(source).name
                # JSON batches and generic provenance can contain many titles;
                # they must not collapse into the same document identifier.
                filename = source_name if source_name.lower().endswith(('.md', '.txt')) else title + '.md'
                chunks.extend(chunk_document(str(doc.get('content') or ''), filename, title, source or filename))
            self._upsert(chunks)
            # Remove stale tails only for explicitly replaced documents, never unrelated uploads.
            for document_id in {chunk['document_id'] for chunk in chunks}:
                existing = self._collection.get(where={'document_id': document_id}, include=[])['ids']
                wanted = {chunk['chunk_id'] for chunk in chunks if chunk['document_id'] == document_id}
                stale = [key for key in existing if key not in wanted]
                if stale:
                    self._collection.delete(ids=stale)
            self._reload_bm25()
            return len(chunks)

    async def add_documents_async(self, documents: List[Dict[str, str]]) -> int:
        return await asyncio.to_thread(self.add_documents, documents)

    @property
    def doc_count(self) -> int:
        return len(self._chunks)

    async def doc_count_async(self) -> int:
        return self.doc_count

    def status(self) -> dict:
        return {'ready': self._ready, 'error': self._error, 'embedding_model': self._embedding_name,
                'rerank_model': self._rerank_name, 'total_chunks': self.doc_count}

    async def initialize_async(self) -> None:
        try:
            await asyncio.to_thread(self.initialize)
        except Exception:
            pass  # status and tool fallback expose failure without taking down chat.
