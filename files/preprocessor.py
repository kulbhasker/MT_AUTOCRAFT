"""
ingestion/preprocessor.py — Layer 2: Text Pre-Processing & Semantic Chunking

Steps:
  1. Text cleaning  — fix OCR artefacts, encoding errors, character substitutions
  2. Semantic chunking — LlamaIndex SemanticSplitterNodeParser (200-600 tokens)
  3. Metadata tagging — spaCy NER + subject classifier per chunk

Each chunk becomes a ChunkRecord ready for embedding in Layer 3.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import ftfy
import structlog
from spellchecker import SpellChecker

from config.settings import get_settings
from ingestion.ocr_engine import OcrResult, LayoutElement

log = structlog.get_logger(__name__)
settings = get_settings()

# Common OCR character substitution errors in handwriting
_OCR_SUBSTITUTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b0(?=[a-zA-Z])"), "O"),       # 0 → O before letters
    (re.compile(r"(?<=[a-zA-Z])0\b"), "o"),       # 0 → o after letters
    (re.compile(r"\b1(?=[a-zA-Z])"), "l"),        # 1 → l before letters
    (re.compile(r"(?<=[a-zA-Z])1\b"), "l"),       # 1 → l after letters
    (re.compile(r"(?<=[a-z])5(?=[a-z])"), "s"),   # 5 → s between lowercase
    (re.compile(r"\brn\b"), "m"),                 # rn → m (cursive merge)
    (re.compile(r"[|]{1}"), "I"),                  # pipe → I
    (re.compile(r"\s{2,}"), " "),                 # collapse multiple spaces
    (re.compile(r"\.{3,}"), "..."),               # normalise ellipsis
]


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class ChunkRecord:
    """A single text chunk ready for embedding."""
    chunk_id: str
    document_id: str
    text: str
    token_count: int
    page: int
    chunk_index: int
    element_type: str                          # heading / bullet / paragraph / table
    metadata: dict = field(default_factory=dict)
    summary: str = ""

    def to_pinecone_metadata(self) -> dict:
        """Flat dict for Pinecone metadata (no nested objects)."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "element_type": self.element_type,
            "summary": self.summary,
            **{k: str(v) for k, v in self.metadata.items()},
        }


# ── Text Cleaner ──────────────────────────────────────────────────────────────

class TextCleaner:
    """
    Normalises raw OCR text:
      - Fix Unicode/encoding issues with ftfy
      - Apply handwriting-specific character substitution rules
      - Remove scanning artefacts (page numbers, headers, watermarks)
      - Standardise whitespace and line endings
    """

    def __init__(self):
        self._spell = SpellChecker()

    def clean(self, raw_text: str) -> str:
        # 1. Fix mojibake, smart quotes, invisible chars
        text = ftfy.fix_text(raw_text)

        # 2. Normalise line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Apply OCR substitution rules
        for pattern, replacement in _OCR_SUBSTITUTIONS:
            text = pattern.sub(replacement, text)

        # 4. Remove isolated single characters that are likely artefacts
        text = re.sub(r"(?<!\w)[^a-zA-Z0-9\s]{2,}(?!\w)", " ", text)

        # 5. Strip page headers/footers (lines that are purely numeric or very short)
        lines = text.split("\n")
        cleaned_lines = [
            line for line in lines
            if not (len(line.strip()) <= 3 and line.strip().isdigit())
        ]
        text = "\n".join(cleaned_lines)

        # 6. Final whitespace normalisation
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def correct_spelling(self, text: str, max_corrections: int = 50) -> str:
        """
        Lightly correct likely OCR spelling errors.
        Capped to avoid over-correcting technical/proper nouns.
        """
        words = text.split()
        corrected = []
        corrections_made = 0
        for word in words:
            if corrections_made >= max_corrections:
                corrected.append(word)
                continue
            # Only attempt correction on likely regular words
            clean_word = re.sub(r"[^a-zA-Z]", "", word)
            if len(clean_word) > 3 and clean_word.lower() in self._spell.unknown([clean_word]):
                suggestion = self._spell.correction(clean_word)
                if suggestion and suggestion != clean_word.lower():
                    corrected.append(word.replace(clean_word, suggestion))
                    corrections_made += 1
                else:
                    corrected.append(word)
            else:
                corrected.append(word)
        return " ".join(corrected)


# ── Semantic Chunker ──────────────────────────────────────────────────────────

class SemanticChunker:
    """
    Uses LlamaIndex SemanticSplitterNodeParser to split text at natural
    topic boundaries rather than fixed token counts.

    Chunks range from 200–600 tokens and represent coherent ideas.
    Falls back to paragraph-based splitting if LlamaIndex is unavailable.
    """

    def __init__(self):
        self._llama_available = self._try_init_llama()

    def _try_init_llama(self) -> bool:
        try:
            from llama_index.core.node_parser import SemanticSplitterNodeParser
            from llama_index.embeddings.openai import OpenAIEmbedding
            embed_model = OpenAIEmbedding(
                model="text-embedding-3-large",
                api_key=settings.openai_api_key,
            )
            self._splitter = SemanticSplitterNodeParser(
                buffer_size=1,
                breakpoint_percentile_threshold=int(
                    settings.chunk_breakpoint_threshold * 100
                ),
                embed_model=embed_model,
            )
            return True
        except Exception as e:
            log.warning("LlamaIndex not available — using paragraph chunker", error=str(e))
            return False

    def split(self, text: str) -> list[str]:
        if self._llama_available:
            return self._semantic_split(text)
        return self._paragraph_split(text)

    def _semantic_split(self, text: str) -> list[str]:
        from llama_index.core import Document as LlamaDocument
        docs = [LlamaDocument(text=text)]
        nodes = self._splitter.get_nodes_from_documents(docs)
        chunks = [node.get_content() for node in nodes]
        # Enforce min/max token bounds
        result = []
        buffer = ""
        for chunk in chunks:
            token_estimate = len(chunk.split())
            if token_estimate < settings.chunk_min_tokens:
                buffer += " " + chunk
            else:
                if buffer:
                    result.append(buffer.strip())
                    buffer = ""
                # Split oversized chunks at sentence boundaries
                if token_estimate > settings.chunk_max_tokens:
                    result.extend(self._split_by_sentences(chunk))
                else:
                    result.append(chunk)
        if buffer.strip():
            result.append(buffer.strip())
        return [c for c in result if c.strip()]

    def _paragraph_split(self, text: str) -> list[str]:
        """Fallback: split on double newlines and merge small paragraphs."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks, buffer, buf_tokens = [], "", 0
        for para in paragraphs:
            tokens = len(para.split())
            if buf_tokens + tokens > settings.chunk_max_tokens and buffer:
                chunks.append(buffer.strip())
                buffer, buf_tokens = "", 0
            buffer += "\n\n" + para
            buf_tokens += tokens
        if buffer.strip():
            chunks.append(buffer.strip())
        return chunks

    def _split_by_sentences(self, text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks, current, current_tokens = [], "", 0
        for sent in sentences:
            t = len(sent.split())
            if current_tokens + t > settings.chunk_max_tokens and current:
                chunks.append(current.strip())
                current, current_tokens = "", 0
            current += " " + sent
            current_tokens += t
        if current.strip():
            chunks.append(current.strip())
        return chunks


# ── Metadata Tagger ───────────────────────────────────────────────────────────

SUBJECT_KEYWORDS: dict[str, list[str]] = {
    "meeting": ["meeting", "agenda", "minutes", "attendees", "action items", "follow-up"],
    "technical": ["design", "architecture", "system", "code", "api", "database", "server"],
    "finance": ["budget", "cost", "invoice", "revenue", "expense", "forecast"],
    "project": ["project", "milestone", "deadline", "sprint", "backlog", "roadmap"],
    "field_observation": ["site", "visit", "inspection", "observation", "field", "factory"],
    "brainstorm": ["idea", "brainstorm", "concept", "proposal", "suggestion"],
}


class MetadataTagger:
    """
    Tags each chunk with:
      - Detected entities (persons, orgs, dates) via spaCy
      - Inferred subject category via keyword matching
      - One-sentence summary (lightweight LLM call)
    """

    def __init__(self):
        self._nlp = None
        self._load_spacy()

    def _load_spacy(self):
        try:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
        except Exception:
            log.warning("spaCy model not found. Run: python -m spacy download en_core_web_sm")

    def tag(self, chunk_text: str, document_meta: dict) -> dict:
        metadata = {**document_meta}

        # Subject classification
        text_lower = chunk_text.lower()
        scores = {
            subject: sum(1 for kw in keywords if kw in text_lower)
            for subject, keywords in SUBJECT_KEYWORDS.items()
        }
        best_subject = max(scores, key=scores.get)
        metadata["subject_category"] = best_subject if scores[best_subject] > 0 else "general"

        # NER
        if self._nlp:
            doc = self._nlp(chunk_text[:1000])  # limit for speed
            entities = {
                "persons": list({e.text for e in doc.ents if e.label_ == "PERSON"}),
                "organisations": list({e.text for e in doc.ents if e.label_ == "ORG"}),
                "dates": list({e.text for e in doc.ents if e.label_ == "DATE"}),
                "locations": list({e.text for e in doc.ents if e.label_ == "GPE"}),
            }
            for key, vals in entities.items():
                metadata[key] = ", ".join(vals[:5])  # cap at 5 per type

        return metadata

    def generate_summary(self, chunk_text: str) -> str:
        """
        Lightweight single-sentence summary using the first meaningful sentence.
        In production this would call a lightweight LLM (e.g. claude-haiku).
        """
        sentences = re.split(r"(?<=[.!?])\s+", chunk_text.strip())
        if sentences:
            summary = sentences[0][:200]
            return summary if summary.endswith(".") else summary + "."
        return chunk_text[:100] + "..."


# ── Pipeline Orchestrator ─────────────────────────────────────────────────────

class PreprocessingPipeline:
    """
    Full Layer 2 pipeline: clean → chunk → tag → produce ChunkRecords.
    """

    def __init__(self):
        self.cleaner = TextCleaner()
        self.chunker = SemanticChunker()
        self.tagger = MetadataTagger()

    def process(
        self,
        ocr_result: OcrResult,
        document_meta: Optional[dict] = None,
    ) -> list[ChunkRecord]:
        meta = document_meta or {}
        meta.setdefault("ingested_at", datetime.utcnow().isoformat())
        meta.setdefault("ocr_engine", ocr_result.engine_used)
        meta.setdefault("ocr_confidence", round(ocr_result.overall_confidence, 3))
        meta.setdefault("detected_language", ocr_result.detected_language)

        # Step 1 — Clean
        cleaned_text = self.cleaner.clean(ocr_result.raw_text)
        log.info("text_cleaned",
                 doc_id=ocr_result.document_id,
                 original_chars=len(ocr_result.raw_text),
                 cleaned_chars=len(cleaned_text))

        # Step 2 — Chunk
        raw_chunks = self.chunker.split(cleaned_text)
        log.info("text_chunked", doc_id=ocr_result.document_id, num_chunks=len(raw_chunks))

        # Step 3 — Tag & build ChunkRecords
        chunk_records: list[ChunkRecord] = []
        for idx, chunk_text in enumerate(raw_chunks):
            chunk_meta = self.tagger.tag(chunk_text, {**meta})
            summary = self.tagger.generate_summary(chunk_text)

            # Infer element_type from layout elements
            el_type = "paragraph"
            for layout_el in ocr_result.layout_elements:
                if layout_el.content and layout_el.content[:50] in chunk_text[:100]:
                    el_type = layout_el.element_type
                    chunk_meta["page"] = chunk_meta.get("page", layout_el.page)
                    break

            record = ChunkRecord(
                chunk_id=f"{ocr_result.document_id}_chunk_{idx:04d}",
                document_id=ocr_result.document_id,
                text=chunk_text,
                token_count=len(chunk_text.split()),
                page=int(chunk_meta.get("page", 1)),
                chunk_index=idx,
                element_type=el_type,
                metadata=chunk_meta,
                summary=summary,
            )
            chunk_records.append(record)

        log.info("preprocessing_complete",
                 doc_id=ocr_result.document_id,
                 chunks=len(chunk_records))
        return chunk_records
