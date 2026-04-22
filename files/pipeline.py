"""
pipeline.py — End-to-end ingestion + query pipeline orchestrator

This is the high-level entry point that wires all 8 layers together.
Use this directly for batch ingestion or testing outside the API context.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

import structlog

from config.settings import get_settings
from ingestion.ocr_engine import get_ocr_engine
from ingestion.preprocessor import PreprocessingPipeline
from ingestion.embedder import EmbeddingService, VectorStore, DataLake
from rag.retriever import HybridRetriever
from rag.generator import RAGGenerator
from observability.evaluator import ObservabilityLayer

log = structlog.get_logger(__name__)
settings = get_settings()


class MTAGenAIPipeline:
    """
    Complete 8-layer pipeline for MT Autocraft GenAI solution.

    Usage:
        pipeline = MTAGenAIPipeline()

        # Ingest a note image
        doc_id = pipeline.ingest_image(Path("note.jpg"))

        # Query the knowledge base
        answer = pipeline.query("What were the action items from the March meeting?")
        print(answer.format_with_sources())
    """

    def __init__(self):
        # Shared services
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.data_lake = DataLake()
        self.preprocessing = PreprocessingPipeline()
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
        )
        self.generator = RAGGenerator()
        self.observability = ObservabilityLayer()

        log.info("pipeline_initialised", mode=settings.deployment_mode)

    # ── Ingestion (Layers 0-4) ─────────────────────────────────────────────

    def ingest_image(
        self,
        image_path: Path,
        author: str = "",
        subject: str = "",
    ) -> str:
        """
        Full ingestion pipeline for a single image file.
        Returns the document_id assigned to the ingested note.
        """
        image_bytes = image_path.read_bytes()
        document_id = str(uuid.uuid4())

        doc_meta = {
            "document_id": document_id,
            "source_filename": image_path.name,
            "author": author,
            "subject": subject,
        }

        # Layer 1: OCR
        ocr_engine = get_ocr_engine()
        ocr_result = ocr_engine.process(image_bytes, document_id)
        log.info("ocr_complete",
                 doc_id=document_id,
                 confidence=round(ocr_result.overall_confidence, 3),
                 engine=ocr_result.engine_used)

        # Layer 2: Pre-process + chunk
        chunks = self.preprocessing.process(ocr_result, doc_meta)

        # Layer 4 (data lake): store raw artefacts
        ext = image_path.suffix.lstrip(".")
        self.data_lake.store_raw_image(document_id, image_bytes, ext)
        self.data_lake.store_chunks(document_id, chunks)

        # Layers 3+4 (vector store): embed + index
        embedded = self.embedding_service.embed_chunks(chunks)
        self.vector_store.upsert(embedded)

        log.info("ingest_complete",
                 doc_id=document_id,
                 chunks=len(chunks),
                 file=image_path.name)

        return document_id

    def ingest_bytes(
        self,
        image_bytes: bytes,
        filename: str = "untitled.jpg",
        author: str = "",
        subject: str = "",
    ) -> str:
        """Ingest raw bytes (e.g. from API upload)."""
        document_id = str(uuid.uuid4())
        doc_meta = {
            "document_id": document_id,
            "source_filename": filename,
            "author": author,
            "subject": subject,
        }

        ocr_engine = get_ocr_engine()
        ocr_result = ocr_engine.process(image_bytes, document_id)
        chunks = self.preprocessing.process(ocr_result, doc_meta)
        embedded = self.embedding_service.embed_chunks(chunks)
        self.vector_store.upsert(embedded)

        return document_id

    # ── Query (Layers 5-8) ─────────────────────────────────────────────────

    def query(
        self,
        question: str,
        top_k: int = 5,
        filter_document_id: Optional[str] = None,
        filter_subject: Optional[str] = None,
    ):
        """
        Full RAG query pipeline.
        Returns a GenerationResult with answer + source citations.
        """
        filter_meta = {}
        if filter_document_id:
            filter_meta["document_id"] = {"$eq": filter_document_id}
        if filter_subject:
            filter_meta["subject_category"] = {"$eq": filter_subject}

        # Layers 5: Retrieve
        chunks = self.retriever.retrieve(
            query=question,
            top_k_final=top_k,
            filter_meta=filter_meta or None,
        )

        # Layer 6: Generate
        result = self.generator.generate(question=question, retrieved_chunks=chunks)

        # Layer 8: Observe + evaluate
        self.observability.record(question, result, chunks)

        return result

    # ── Batch ingestion ────────────────────────────────────────────────────

    def ingest_directory(self, directory: Path, glob: str = "*.jpg") -> list[str]:
        """
        Batch-ingest all matching images from a directory.
        Returns list of document_ids.
        """
        paths = list(directory.glob(glob))
        log.info("batch_ingest_start", count=len(paths), directory=str(directory))
        doc_ids = []
        for path in paths:
            try:
                doc_id = self.ingest_image(path)
                doc_ids.append(doc_id)
            except Exception as e:
                log.error("batch_ingest_item_failed", path=str(path), error=str(e))
        log.info("batch_ingest_complete",
                 total=len(paths),
                 succeeded=len(doc_ids),
                 failed=len(paths) - len(doc_ids))
        return doc_ids
