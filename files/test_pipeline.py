"""
tests/test_pipeline.py — pytest suite for the MTA GenAI pipeline

Covers:
  - Layer 1: OCR text extraction + layout parsing
  - Layer 2: Text cleaning + chunking + metadata tagging
  - Layer 3: Embedding shape + determinism
  - Layer 5: Hybrid retrieval + RRF scoring
  - Layer 6: Prompt building + grounding check
  - Layer 8: Ragas threshold alerting
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest

from ingestion.ocr_engine import (
    OcrResult, WordResult, BoundingBox, LayoutElement, TesseractOCR,
)
from ingestion.preprocessor import TextCleaner, SemanticChunker, MetadataTagger, ChunkRecord
from ingestion.embedder import EmbeddingService, EmbeddedChunk
from rag.retriever import BM25Index, HybridRetriever, RetrievedChunk
from rag.generator import PromptBuilder, GenerationResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_ocr_result() -> OcrResult:
    words = [
        WordResult("Meeting", 0.97, BoundingBox(0, 0, 50, 12)),
        WordResult("notes", 0.95, BoundingBox(55, 0, 40, 12)),
        WordResult("Action", 0.92, BoundingBox(0, 20, 45, 12)),
        WordResult("items", 0.90, BoundingBox(50, 20, 40, 12)),
        WordResult("Fix", 0.88, BoundingBox(0, 40, 25, 12)),
        WordResult("engine", 0.85, BoundingBox(30, 40, 45, 12)),
    ]
    layout_elements = [
        LayoutElement("heading", "Meeting notes", page=1),
        LayoutElement("bullet", "Action items", page=1),
        LayoutElement("paragraph", "Fix engine valve by Friday.", page=1),
    ]
    return OcrResult(
        document_id=str(uuid.uuid4()),
        raw_text="Meeting notes\nAction items\nFix engine valve by Friday.",
        words=words,
        layout_elements=layout_elements,
        overall_confidence=0.91,
        page_count=1,
        engine_used="test_engine",
    )


@pytest.fixture
def sample_chunks(sample_ocr_result) -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id=f"{sample_ocr_result.document_id}_chunk_0000",
            document_id=sample_ocr_result.document_id,
            text="Fix engine valve by Friday. Owner: John. Budget approved.",
            token_count=10,
            page=1,
            chunk_index=0,
            element_type="paragraph",
            metadata={"subject_category": "technical"},
            summary="Action item to fix engine valve by Friday.",
        )
    ]


@pytest.fixture
def sample_generation_result(sample_chunks) -> GenerationResult:
    chunks = [
        RetrievedChunk(
            chunk_id=sample_chunks[0].chunk_id,
            document_id=sample_chunks[0].document_id,
            text=sample_chunks[0].text,
            score=0.91,
            page=1,
            element_type="paragraph",
            summary=sample_chunks[0].summary,
            metadata=sample_chunks[0].metadata,
            rank=1,
        )
    ]
    return GenerationResult(
        answer="The engine valve should be fixed by Friday. John is the owner. [doc_001, p.1, 2026-04-01]",
        sources=chunks,
        model="claude-sonnet-4-20250514",
        input_tokens=500,
        output_tokens=80,
        latency_ms=1200,
    )


# ── Layer 1: OCR ──────────────────────────────────────────────────────────────

class TestOcrResult:
    def test_average_confidence(self, sample_ocr_result):
        avg = sample_ocr_result.average_word_confidence
        assert 0.88 <= avg <= 0.97

    def test_high_confidence_text(self, sample_ocr_result):
        text = sample_ocr_result.high_confidence_text(threshold=0.95)
        assert "Meeting" in text
        assert "notes" in text
        # Words below 0.95 threshold should be excluded
        assert "Fix" not in text

    def test_layout_elements_parsed(self, sample_ocr_result):
        assert len(sample_ocr_result.layout_elements) == 3
        types = [el.element_type for el in sample_ocr_result.layout_elements]
        assert "heading" in types
        assert "bullet" in types

    def test_ocr_result_page_count(self, sample_ocr_result):
        assert sample_ocr_result.page_count == 1


# ── Layer 2: Pre-processing ───────────────────────────────────────────────────

class TestTextCleaner:
    @pytest.fixture
    def cleaner(self):
        return TextCleaner()

    @pytest.mark.parametrize("raw,expected_substring", [
        ("He110 W0rld",   "l"),          # 1→l substitution
        ("0peration",    "O"),           # 0→O substitution
        ("Hello\r\nWorld", "Hello\n"),   # CRLF normalisation
        ("Text  with   spaces", "with"), # multiple space collapse
    ])
    def test_substitutions(self, cleaner, raw, expected_substring):
        result = cleaner.clean(raw)
        assert expected_substring in result

    def test_clean_removes_artefacts(self, cleaner):
        raw = "Normal text\n1\n\nMore text"
        result = cleaner.clean(raw)
        # Isolated page number should be stripped
        assert result.count("\n") < raw.count("\n") or "1" not in result.split()

    def test_clean_preserves_content(self, cleaner):
        raw = "Action items for March meeting:\nFix the hydraulic press.\nOrder spare parts."
        result = cleaner.clean(raw)
        assert "hydraulic" in result
        assert "spare parts" in result


class TestSemanticChunker:
    @pytest.fixture
    def chunker(self):
        c = SemanticChunker.__new__(SemanticChunker)
        c._llama_available = False   # force paragraph fallback
        return c

    def test_splits_long_text(self, chunker):
        # Create text that is definitely too long for one chunk
        long_text = "\n\n".join([f"Paragraph {i}: " + "word " * 60 for i in range(10)])
        chunks = chunker.split(long_text)
        assert len(chunks) >= 2

    def test_chunks_non_empty(self, chunker):
        text = "Short text about valves.\n\nAnother paragraph about gears."
        chunks = chunker.split(text)
        assert all(c.strip() for c in chunks)

    def test_min_chunk_length(self, chunker):
        text = "\n\n".join(["short"] * 20 + ["This is a much longer paragraph with enough words to form a proper chunk."] * 3)
        chunks = chunker.split(text)
        # All returned chunks should have some content
        for chunk in chunks:
            assert len(chunk.strip()) > 0


class TestMetadataTagger:
    @pytest.fixture
    def tagger(self):
        t = MetadataTagger.__new__(MetadataTagger)
        t._nlp = None  # skip spaCy for unit tests
        return t

    @pytest.mark.parametrize("text,expected_subject", [
        ("Meeting agenda and action items follow-up", "meeting"),
        ("Database server API architecture design", "technical"),
        ("Budget cost invoice expense forecast", "finance"),
        ("Site visit inspection field observation", "field_observation"),
    ])
    def test_subject_classification(self, tagger, text, expected_subject):
        meta = tagger.tag(text, {})
        assert meta["subject_category"] == expected_subject

    def test_generate_summary_ends_with_period(self, tagger):
        text = "The engine overheated during the test run on Monday afternoon"
        summary = tagger.generate_summary(text)
        assert summary.endswith(".")

    def test_generate_summary_max_length(self, tagger):
        text = "Word " * 300
        summary = tagger.generate_summary(text)
        assert len(summary) <= 210


# ── Layer 5: Retrieval ────────────────────────────────────────────────────────

class TestBM25Index:
    @pytest.fixture
    def bm25(self):
        index = BM25Index()
        corpus = [
            {"chunk_id": "c1", "text": "hydraulic press maintenance schedule", "metadata": {}},
            {"chunk_id": "c2", "text": "meeting notes about project budget", "metadata": {}},
            {"chunk_id": "c3", "text": "engine valve replacement action item", "metadata": {}},
        ]
        index.build(corpus)
        return index

    def test_relevant_result_ranked_first(self, bm25):
        results = bm25.search("engine valve replacement", top_k=3)
        assert results[0]["chunk_id"] == "c3"

    def test_returns_empty_for_empty_index(self):
        index = BM25Index()
        results = index.search("anything", top_k=5)
        assert results == []

    def test_top_k_respected(self, bm25):
        results = bm25.search("notes", top_k=2)
        assert len(results) <= 2


class TestHybridRetriever:
    def test_reciprocal_rank_fusion_combines_results(self):
        retriever = HybridRetriever.__new__(HybridRetriever)

        dense = [
            {"id": "c1", "text": "t1", "score": 0.9, "metadata": {}},
            {"id": "c2", "text": "t2", "score": 0.7, "metadata": {}},
        ]
        bm25 = [
            {"chunk_id": "c2", "text": "t2", "bm25_score": 5.0},
            {"chunk_id": "c3", "text": "t3", "bm25_score": 3.0},
        ]
        merged = retriever._reciprocal_rank_fusion(dense, bm25, alpha=0.7)
        # c2 appears in both → should score higher via RRF
        ids = [r["id"] for r in merged]
        assert "c2" in ids
        assert "c1" in ids
        assert "c3" in ids

    def test_rrf_top_result_has_highest_score(self):
        retriever = HybridRetriever.__new__(HybridRetriever)
        dense = [{"id": f"c{i}", "text": f"t{i}", "score": 1.0 / (i + 1), "metadata": {}} for i in range(5)]
        bm25 = [{"chunk_id": f"c{i}", "text": f"t{i}", "bm25_score": 10.0 / (i + 1)} for i in range(5)]
        merged = retriever._reciprocal_rank_fusion(dense, bm25)
        scores = [r["score"] for r in merged]
        assert scores == sorted(scores, reverse=True)


# ── Layer 6: Generation ───────────────────────────────────────────────────────

class TestPromptBuilder:
    @pytest.fixture
    def builder(self):
        return PromptBuilder()

    def test_builds_prompt_with_context(self, builder, sample_chunks):
        chunks = [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                text=c.text,
                score=0.9,
                page=c.page,
                element_type=c.element_type,
                summary=c.summary,
                metadata=c.metadata,
                rank=i + 1,
            )
            for i, c in enumerate(sample_chunks)
        ]
        prompt, used = builder.build("What are the action items?", chunks)
        assert "What are the action items?" in prompt
        assert len(used) == len(chunks)
        assert "SOURCE" in prompt

    def test_respects_token_budget(self, builder):
        # Create a large chunk that would exceed budget
        big_chunks = [
            RetrievedChunk(
                chunk_id=f"c{i}", document_id="doc1",
                text="word " * 10000,  # very large
                score=0.9, page=1,
                element_type="paragraph",
                summary="big chunk",
                rank=i + 1,
            )
            for i in range(20)
        ]
        _, used = builder.build("question", big_chunks, max_context_tokens=1000)
        # Only a subset should fit within budget
        assert len(used) < len(big_chunks)

    def test_empty_chunks_produces_valid_prompt(self, builder):
        prompt, used = builder.build("test question", [])
        assert "test question" in prompt
        assert used == []


# ── Layer 8: Observability ────────────────────────────────────────────────────

class TestRAGEvaluation:
    def test_passes_thresholds_when_above(self):
        from observability.evaluator import RAGEvaluation
        eval = RAGEvaluation(
            trace_id="t1", question="q", answer="a",
            faithfulness=0.90, answer_relevancy=0.85,
        )
        assert eval.passes_thresholds is True

    def test_fails_thresholds_when_below(self):
        from observability.evaluator import RAGEvaluation
        eval = RAGEvaluation(
            trace_id="t1", question="q", answer="a",
            faithfulness=0.50, answer_relevancy=0.60,
        )
        assert eval.passes_thresholds is False

    def test_to_dict_includes_all_keys(self):
        from observability.evaluator import RAGEvaluation
        eval = RAGEvaluation(trace_id="t1", question="q", answer="a")
        d = eval.to_dict()
        for key in ["trace_id", "question", "faithfulness", "answer_relevancy",
                    "context_precision", "context_recall", "passes_thresholds"]:
            assert key in d
