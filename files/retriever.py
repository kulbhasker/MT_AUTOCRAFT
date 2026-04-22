"""
rag/retriever.py — Layer 5: RAG Retrieval Engine

Hybrid search combining:
  1. Dense vector similarity (cosine, via Pinecone/Chroma)
  2. BM25 keyword search (rank-bm25)
  3. Cross-encoder re-ranking (Cohere Rerank v3)

Returns top-K chunks with source citations ready for context assembly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import structlog
from rank_bm25 import BM25Okapi

from config.settings import get_settings
from ingestion.embedder import EmbeddingService, VectorStore

log = structlog.get_logger(__name__)
settings = get_settings()


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    text: str
    score: float
    page: int
    element_type: str
    summary: str
    metadata: dict = field(default_factory=dict)
    rank: int = 0

    @property
    def citation(self) -> str:
        doc = self.metadata.get("source_filename", self.document_id)
        date = self.metadata.get("ingested_at", "")[:10]
        return f"[{doc}, p.{self.page}, {date}]"

    def format_for_context(self) -> str:
        return (
            f"--- SOURCE {self.rank}: {self.citation} ---\n"
            f"{self.text}\n"
        )


# ── BM25 In-Memory Index ──────────────────────────────────────────────────────

class BM25Index:
    """
    In-memory BM25 index over the current corpus.
    Rebuilt from chunk data on first use; refreshed periodically.
    """

    def __init__(self):
        self._corpus: list[dict] = []       # [{id, text, metadata}]
        self._bm25: Optional[BM25Okapi] = None

    def build(self, corpus: list[dict]):
        """
        corpus: list of {chunk_id, text, metadata} dicts.
        Tokenise and build BM25 index.
        """
        self._corpus = corpus
        tokenised = [doc["text"].lower().split() for doc in corpus]
        self._bm25 = BM25Okapi(tokenised)
        log.info("bm25_index_built", corpus_size=len(corpus))

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        if not self._bm25 or not self._corpus:
            return []
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        # Get top-k indices
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for idx, score in ranked:
            if score > 0:
                results.append({
                    **self._corpus[idx],
                    "bm25_score": float(score),
                })
        return results


# ── Cohere Re-ranker ──────────────────────────────────────────────────────────

class CohereReranker:
    """
    Cross-encoder re-ranker: scores each candidate against the full query.
    Consistently improves precision by 15-25% over embedding-only retrieval.
    """

    def __init__(self):
        self._client = None
        if settings.cohere_api_key:
            import cohere
            self._client = cohere.Client(api_key=settings.cohere_api_key)

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_n: int = 5,
    ) -> list[dict]:
        if not self._client or not candidates:
            # Fallback: return top_n by existing score
            return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)[:top_n]

        documents = [c["text"] for c in candidates]
        try:
            result = self._client.rerank(
                model=settings.reranker_model,
                query=query,
                documents=documents,
                top_n=top_n,
                return_documents=False,
            )
            reranked = []
            for hit in result.results:
                candidate = candidates[hit.index]
                reranked.append({
                    **candidate,
                    "rerank_score": hit.relevance_score,
                    "score": hit.relevance_score,
                })
            return reranked
        except Exception as e:
            log.warning("cohere_rerank_failed", error=str(e))
            return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)[:top_n]


# ── Hybrid Retrieval Engine ───────────────────────────────────────────────────

class HybridRetriever:
    """
    Layer 5 core: combines dense + BM25 search, then re-ranks.

    alpha parameter (0–1) controls the blend:
      alpha=1.0 → pure dense vector search
      alpha=0.0 → pure BM25 keyword search
      alpha=0.7 → recommended (strong dense, BM25 for exact matches)
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        bm25_index: Optional[BM25Index] = None,
    ):
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.bm25_index = bm25_index or BM25Index()
        self.reranker = CohereReranker()

    def retrieve(
        self,
        query: str,
        top_k_final: int = 5,
        filter_meta: Optional[dict] = None,
        alpha: Optional[float] = None,
    ) -> list[RetrievedChunk]:
        """
        Full retrieval pipeline:
          1. Embed query
          2. Dense vector search (top-20)
          3. BM25 keyword search (top-20)
          4. Reciprocal Rank Fusion to merge results
          5. Cross-encoder re-rank to final top-K
        """
        t0 = time.time()
        _alpha = alpha if alpha is not None else settings.hybrid_search_alpha

        # Step 1: Embed query
        query_vector = self.embedding_service.embed_query(query)

        # Step 2: Dense search
        dense_results = self.vector_store.query(
            query_vector=query_vector,
            top_k=settings.vector_top_k,
            filter_meta=filter_meta,
        )

        # Step 3: BM25 keyword search
        bm25_results = self.bm25_index.search(query, top_k=settings.vector_top_k)

        # Step 4: Reciprocal Rank Fusion
        merged = self._reciprocal_rank_fusion(
            dense_results, bm25_results, alpha=_alpha
        )

        # Step 5: Re-rank with cross-encoder
        reranked = self.reranker.rerank(query, merged, top_n=top_k_final)

        # Build RetrievedChunk objects
        chunks = []
        for rank, hit in enumerate(reranked, start=1):
            meta = hit.get("metadata", {})
            chunks.append(RetrievedChunk(
                chunk_id=hit.get("id", ""),
                document_id=meta.get("document_id", ""),
                text=hit.get("text", meta.get("text", "")),
                score=hit.get("score", 0.0),
                page=int(meta.get("page", 1)),
                element_type=meta.get("element_type", "paragraph"),
                summary=meta.get("summary", ""),
                metadata=meta,
                rank=rank,
            ))

        elapsed_ms = int((time.time() - t0) * 1000)
        log.info("retrieval_complete",
                 query=query[:80],
                 dense_candidates=len(dense_results),
                 bm25_candidates=len(bm25_results),
                 final_chunks=len(chunks),
                 latency_ms=elapsed_ms)

        return chunks

    def _reciprocal_rank_fusion(
        self,
        dense: list[dict],
        bm25: list[dict],
        alpha: float = 0.7,
        k: int = 60,
    ) -> list[dict]:
        """
        Merge dense and BM25 results using Reciprocal Rank Fusion.
        RRF score = alpha * (1 / (k + dense_rank)) + (1-alpha) * (1 / (k + bm25_rank))
        """
        scores: dict[str, float] = {}
        id_to_doc: dict[str, dict] = {}

        for rank, hit in enumerate(dense, start=1):
            hit_id = hit.get("id", "")
            scores[hit_id] = scores.get(hit_id, 0.0) + alpha * (1.0 / (k + rank))
            id_to_doc[hit_id] = hit

        for rank, hit in enumerate(bm25, start=1):
            hit_id = hit.get("chunk_id", hit.get("id", ""))
            scores[hit_id] = scores.get(hit_id, 0.0) + (1 - alpha) * (1.0 / (k + rank))
            if hit_id not in id_to_doc:
                id_to_doc[hit_id] = hit

        merged = []
        for hit_id, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            doc = dict(id_to_doc[hit_id])
            doc["score"] = rrf_score
            merged.append(doc)

        return merged[:settings.vector_top_k]
