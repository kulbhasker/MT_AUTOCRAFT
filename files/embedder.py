"""
ingestion/embedder.py — Layer 3 & 4: Embedding + Vector Store + Data Lake

Layer 3: Convert chunk text → dense vectors (OpenAI text-embedding-3-large)
Layer 4: Write vectors + metadata to Pinecone; store raw artefacts in S3
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import get_settings
from ingestion.preprocessor import ChunkRecord

log = structlog.get_logger(__name__)
settings = get_settings()


@dataclass
class EmbeddedChunk:
    chunk_record: ChunkRecord
    vector: list[float]
    model: str
    embedding_ms: int


# ── Embedding (Layer 3) ───────────────────────────────────────────────────────

class EmbeddingService:
    """
    Converts text chunks to dense vectors.
    Uses OpenAI text-embedding-3-large by default (3072 dims).
    Falls back to sentence-transformers for on-premise deployments.
    """

    def __init__(self):
        self._client = None
        self._local_model = None
        self._init_client()

    def _init_client(self):
        if settings.openai_api_key:
            import openai
            self._client = openai.OpenAI(api_key=settings.openai_api_key)
            self._model = settings.embedding_model
            log.info("embedding_client_ready", model=self._model)
        else:
            log.warning("OpenAI key not set — loading local sentence-transformers model")
            from sentence_transformers import SentenceTransformer
            self._local_model = SentenceTransformer("BAAI/bge-m3")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self._client:
            return self._embed_openai(texts)
        return self._embed_local(texts)

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        # Process in batches to stay within API limits
        all_vectors = []
        batch_size = settings.embedding_batch_size
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self._client.embeddings.create(
                model=self._model,
                input=batch,
                dimensions=settings.embedding_dimensions,
            )
            all_vectors.extend([item.embedding for item in response.data])
            if i + batch_size < len(texts):
                time.sleep(0.1)  # gentle rate limiting
        return all_vectors

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        vectors = self._local_model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_chunks(self, chunks: list[ChunkRecord]) -> list[EmbeddedChunk]:
        texts = [chunk.text for chunk in chunks]
        t0 = time.time()
        vectors = self.embed_texts(texts)
        elapsed_ms = int((time.time() - t0) * 1000)
        model_name = self._model if self._client else "bge-m3-local"

        embedded = []
        for chunk, vector in zip(chunks, vectors):
            embedded.append(EmbeddedChunk(
                chunk_record=chunk,
                vector=vector,
                model=model_name,
                embedding_ms=elapsed_ms // len(chunks),
            ))

        log.info("chunks_embedded",
                 count=len(embedded),
                 model=model_name,
                 total_ms=elapsed_ms)
        return embedded

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query at retrieval time."""
        vectors = self.embed_texts([query])
        return vectors[0]


# ── Vector Store (Layer 4a) ───────────────────────────────────────────────────

class VectorStore:
    """
    Pinecone serverless vector store.
    Falls back to ChromaDB for local development when Pinecone key is absent.
    """

    def __init__(self):
        self._pinecone = None
        self._chroma = None
        self._index = None
        self._init_store()

    def _init_store(self):
        if settings.pinecone_api_key:
            self._init_pinecone()
        else:
            log.warning("Pinecone key not set — using ChromaDB for local development")
            self._init_chroma()

    def _init_pinecone(self):
        from pinecone import Pinecone, ServerlessSpec
        pc = Pinecone(api_key=settings.pinecone_api_key)
        index_name = settings.pinecone_index_name

        existing = [idx.name for idx in pc.list_indexes()]
        if index_name not in existing:
            log.info("creating_pinecone_index", name=index_name)
            pc.create_index(
                name=index_name,
                dimension=settings.embedding_dimensions,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=settings.pinecone_environment),
            )
            # Wait for index to be ready
            import time as _time
            for _ in range(20):
                info = pc.describe_index(index_name)
                if info.status.ready:
                    break
                _time.sleep(3)

        self._index = pc.Index(index_name)
        self._pinecone = pc
        log.info("pinecone_ready", index=index_name)

    def _init_chroma(self):
        import chromadb
        self._chroma = chromadb.Client()
        self._chroma_collection = self._chroma.get_or_create_collection(
            name="mta_notes",
            metadata={"hnsw:space": "cosine"},
        )
        log.info("chroma_ready_local_dev")

    def upsert(self, embedded_chunks: list[EmbeddedChunk]) -> int:
        if self._index:
            return self._upsert_pinecone(embedded_chunks)
        return self._upsert_chroma(embedded_chunks)

    def _upsert_pinecone(self, embedded_chunks: list[EmbeddedChunk]) -> int:
        vectors = [
            {
                "id": ec.chunk_record.chunk_id,
                "values": ec.vector,
                "metadata": ec.chunk_record.to_pinecone_metadata(),
            }
            for ec in embedded_chunks
        ]
        # Pinecone upsert in batches of 100
        batch_size = 100
        total = 0
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i : i + batch_size]
            self._index.upsert(vectors=batch)
            total += len(batch)
        log.info("pinecone_upsert_complete", count=total)
        return total

    def _upsert_chroma(self, embedded_chunks: list[EmbeddedChunk]) -> int:
        ids = [ec.chunk_record.chunk_id for ec in embedded_chunks]
        embeddings = [ec.vector for ec in embedded_chunks]
        documents = [ec.chunk_record.text for ec in embedded_chunks]
        metadatas = [ec.chunk_record.to_pinecone_metadata() for ec in embedded_chunks]
        self._chroma_collection.upsert(
            ids=ids, embeddings=embeddings,
            documents=documents, metadatas=metadatas,
        )
        return len(ids)

    def query(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filter_meta: Optional[dict] = None,
    ) -> list[dict]:
        """
        Dense cosine similarity search.
        Returns list of {id, score, metadata, text} dicts.
        """
        if self._index:
            return self._query_pinecone(query_vector, top_k, filter_meta)
        return self._query_chroma(query_vector, top_k)

    def _query_pinecone(self, query_vector, top_k, filter_meta) -> list[dict]:
        kwargs = dict(vector=query_vector, top_k=top_k, include_metadata=True)
        if filter_meta:
            kwargs["filter"] = filter_meta
        result = self._index.query(**kwargs)
        return [
            {
                "id": m.id,
                "score": m.score,
                "metadata": m.metadata,
                "text": m.metadata.get("text", ""),
            }
            for m in result.matches
        ]

    def _query_chroma(self, query_vector, top_k) -> list[dict]:
        result = self._chroma_collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self._chroma_collection.count() or 1),
        )
        hits = []
        for i, doc_id in enumerate(result["ids"][0]):
            hits.append({
                "id": doc_id,
                "score": 1 - result["distances"][0][i],
                "metadata": result["metadatas"][0][i] if result["metadatas"] else {},
                "text": result["documents"][0][i] if result["documents"] else "",
            })
        return hits

    def delete_document(self, document_id: str):
        """Remove all chunks for a given document from the index."""
        if self._index:
            self._index.delete(filter={"document_id": {"$eq": document_id}})
        log.info("document_deleted_from_vector_store", doc_id=document_id)


# ── Data Lake (Layer 4b) ──────────────────────────────────────────────────────

class DataLake:
    """
    S3-backed data lake. Stores:
      - raw_images/  — original captured image files
      - ocr_json/    — full OCR API response JSON
      - chunks_json/ — processed ChunkRecord objects
      - logs/        — processing logs per document
    """

    def __init__(self):
        self._s3 = None
        if settings.aws_access_key_id:
            import boto3
            self._s3 = boto3.client(
                "s3",
                aws_access_key_id=settings.aws_access_key_id,
                aws_secret_access_key=settings.aws_secret_access_key,
                region_name=settings.s3_region,
            )
        else:
            log.warning("AWS credentials not set — data lake writes will be skipped")

    def store_raw_image(self, document_id: str, image_bytes: bytes, extension: str = "jpg"):
        key = f"raw_images/{document_id}.{extension}"
        self._put(settings.s3_bucket_raw, key, image_bytes, f"image/{extension}")

    def store_ocr_result(self, document_id: str, ocr_json: dict):
        key = f"ocr_json/{document_id}.json"
        self._put(
            settings.s3_bucket_processed, key,
            json.dumps(ocr_json, ensure_ascii=False).encode(),
            "application/json",
        )

    def store_chunks(self, document_id: str, chunks: list[ChunkRecord]):
        payload = [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "metadata": c.metadata,
                "summary": c.summary,
            }
            for c in chunks
        ]
        key = f"chunks_json/{document_id}.json"
        self._put(
            settings.s3_bucket_processed, key,
            json.dumps(payload, ensure_ascii=False).encode(),
            "application/json",
        )

    def store_processing_log(self, document_id: str, log_data: dict):
        key = f"logs/{document_id}_processing.json"
        self._put(
            settings.s3_bucket_processed, key,
            json.dumps(log_data, ensure_ascii=False, default=str).encode(),
            "application/json",
        )

    def _put(self, bucket: str, key: str, data: bytes, content_type: str):
        if not self._s3:
            return
        try:
            self._s3.put_object(Bucket=bucket, Key=key, Body=data,
                                ContentType=content_type,
                                ServerSideEncryption="AES256")
            log.debug("s3_put_success", bucket=bucket, key=key)
        except Exception as e:
            log.error("s3_put_failed", bucket=bucket, key=key, error=str(e))
