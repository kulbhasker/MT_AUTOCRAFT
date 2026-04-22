"""
ingestion/ocr_engine.py — Layer 1: OCR & Document Intelligence

Supports:
  - Google Cloud Vision API  (primary — best for handwriting)
  - Azure Document Intelligence  (fallback — best for tables/forms)
  - Tesseract  (on-premise / air-gapped)

Returns a structured OcrResult with per-word confidence, bounding boxes,
detected language, and a layout-parsed JSON block.
"""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import get_settings

log = structlog.get_logger(__name__)
settings = get_settings()


# ── Data models ──────────────────────────────────────────────────────────────

@dataclass
class BoundingBox:
    x: float
    y: float
    width: float
    height: float


@dataclass
class WordResult:
    text: str
    confidence: float
    bounding_box: BoundingBox
    language: str = "en"


@dataclass
class LayoutElement:
    element_type: str          # "heading" | "bullet" | "table" | "paragraph" | "diagram"
    content: str
    page: int
    bounding_box: Optional[BoundingBox] = None
    table_data: Optional[list[list[str]]] = None  # for table elements


@dataclass
class OcrResult:
    document_id: str
    raw_text: str
    words: list[WordResult] = field(default_factory=list)
    layout_elements: list[LayoutElement] = field(default_factory=list)
    detected_language: str = "en"
    overall_confidence: float = 0.0
    page_count: int = 1
    engine_used: str = "google_vision"
    raw_json: dict = field(default_factory=dict)

    @property
    def average_word_confidence(self) -> float:
        if not self.words:
            return 0.0
        return sum(w.confidence for w in self.words) / len(self.words)

    def high_confidence_text(self, threshold: float = 0.7) -> str:
        """Return only text from words that meet the confidence threshold."""
        confident = [w.text for w in self.words if w.confidence >= threshold]
        return " ".join(confident)


# ── Google Vision OCR ─────────────────────────────────────────────────────────

class GoogleVisionOCR:
    """
    Uses DOCUMENT_TEXT_DETECT mode — specifically trained for handwriting.
    Returns per-word bounding boxes, confidence scores, and language codes.
    """

    def __init__(self):
        from google.cloud import vision
        self.client = vision.ImageAnnotatorClient()
        self._vision = vision

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def process(self, image_bytes: bytes, document_id: str) -> OcrResult:
        image = self._vision.Image(content=image_bytes)
        response = self.client.document_text_detection(image=image)

        if response.error.message:
            raise RuntimeError(f"Vision API error: {response.error.message}")

        full_text = response.full_text_annotation
        words: list[WordResult] = []
        languages: list[str] = []

        for page in full_text.pages:
            for block in page.blocks:
                for paragraph in block.paragraphs:
                    for word in paragraph.words:
                        text = "".join(s.text for s in word.symbols)
                        confidence = word.confidence
                        verts = word.bounding_box.vertices
                        xs = [v.x for v in verts]
                        ys = [v.y for v in verts]
                        bbox = BoundingBox(
                            x=min(xs), y=min(ys),
                            width=max(xs) - min(xs),
                            height=max(ys) - min(ys),
                        )
                        lang = ""
                        if word.property.detected_languages:
                            lang = word.property.detected_languages[0].language_code
                            languages.append(lang)
                        words.append(WordResult(text=text, confidence=confidence,
                                                bounding_box=bbox, language=lang))

        detected_lang = max(set(languages), key=languages.count) if languages else "en"
        layout_elements = _parse_layout_from_google(full_text)

        return OcrResult(
            document_id=document_id,
            raw_text=full_text.text,
            words=words,
            layout_elements=layout_elements,
            detected_language=detected_lang,
            overall_confidence=sum(w.confidence for w in words) / max(len(words), 1),
            page_count=len(full_text.pages),
            engine_used="google_vision",
        )


def _parse_layout_from_google(full_text_annotation) -> list[LayoutElement]:
    """
    Infer heading / bullet / paragraph structure from bounding box
    position and relative font-size heuristics.
    """
    elements: list[LayoutElement] = []
    for page_num, page in enumerate(full_text_annotation.pages, start=1):
        for block in page.blocks:
            block_text = ""
            avg_height = 0.0
            word_count = 0
            for para in block.paragraphs:
                for word in para.words:
                    block_text += "".join(s.text for s in word.symbols) + " "
                    verts = word.bounding_box.vertices
                    ys = [v.y for v in verts]
                    avg_height += max(ys) - min(ys)
                    word_count += 1

            block_text = block_text.strip()
            avg_height = avg_height / max(word_count, 1)

            # Heuristic: large chars → heading, starts with bullet chars → bullet
            if avg_height > 24:
                el_type = "heading"
            elif block_text.startswith(("•", "-", "*", "–", "○")):
                el_type = "bullet"
            else:
                el_type = "paragraph"

            if block_text:
                elements.append(LayoutElement(
                    element_type=el_type,
                    content=block_text,
                    page=page_num,
                ))
    return elements


# ── Azure Document Intelligence ───────────────────────────────────────────────

class AzureDocumentOCR:
    """
    Best for structured notes with tables and forms.
    Uses the Layout model which returns table cells as JSON.
    """

    def __init__(self):
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.core.credentials import AzureKeyCredential
        self.client = DocumentIntelligenceClient(
            endpoint=settings.azure_doc_intelligence_endpoint,
            credential=AzureKeyCredential(settings.azure_doc_intelligence_key),
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=15))
    def process(self, image_bytes: bytes, document_id: str) -> OcrResult:
        from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
        b64 = base64.b64encode(image_bytes).decode()
        poller = self.client.begin_analyze_document(
            "prebuilt-layout",
            AnalyzeDocumentRequest(bytes_source=image_bytes),
        )
        result = poller.result()

        words: list[WordResult] = []
        layout_elements: list[LayoutElement] = []
        full_text_parts: list[str] = []

        for page in result.pages:
            for word in (page.words or []):
                bbox = BoundingBox(
                    x=word.polygon[0] if word.polygon else 0,
                    y=word.polygon[1] if word.polygon else 0,
                    width=0, height=0,
                )
                words.append(WordResult(
                    text=word.content,
                    confidence=word.confidence or 0.0,
                    bounding_box=bbox,
                ))
            full_text_parts.append(page.content or "")

        # Extract tables as LayoutElement
        for table in (result.tables or []):
            rows: list[list[str]] = []
            current_row: list[str] = []
            last_row = -1
            for cell in sorted(table.cells, key=lambda c: (c.row_index, c.column_index)):
                if cell.row_index != last_row:
                    if current_row:
                        rows.append(current_row)
                    current_row = []
                    last_row = cell.row_index
                current_row.append(cell.content)
            if current_row:
                rows.append(current_row)

            layout_elements.append(LayoutElement(
                element_type="table",
                content="\n".join(" | ".join(row) for row in rows),
                page=table.bounding_regions[0].page_number if table.bounding_regions else 1,
                table_data=rows,
            ))

        raw_text = "\n".join(full_text_parts)
        return OcrResult(
            document_id=document_id,
            raw_text=raw_text,
            words=words,
            layout_elements=layout_elements,
            overall_confidence=sum(w.confidence for w in words) / max(len(words), 1),
            page_count=len(result.pages or []),
            engine_used="azure_document_intelligence",
        )


# ── On-premise Tesseract ──────────────────────────────────────────────────────

class TesseractOCR:
    """
    Fully on-premise OCR. No data leaves the corporate network.
    Requires: apt install tesseract-ocr  +  pip install pytesseract Pillow
    """

    def process(self, image_bytes: bytes, document_id: str) -> OcrResult:
        import pytesseract
        from PIL import Image
        import io

        image = Image.open(io.BytesIO(image_bytes))
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        raw_text = pytesseract.image_to_string(image)

        words: list[WordResult] = []
        for i, text in enumerate(data["text"]):
            if not text.strip():
                continue
            conf = float(data["conf"][i]) / 100.0
            bbox = BoundingBox(
                x=data["left"][i], y=data["top"][i],
                width=data["width"][i], height=data["height"][i],
            )
            words.append(WordResult(text=text, confidence=conf, bounding_box=bbox))

        return OcrResult(
            document_id=document_id,
            raw_text=raw_text,
            words=words,
            overall_confidence=sum(w.confidence for w in words) / max(len(words), 1),
            engine_used="tesseract",
        )


# ── Factory ───────────────────────────────────────────────────────────────────

def get_ocr_engine(engine: str | None = None):
    """
    Return the appropriate OCR engine based on settings or explicit override.
    Falls back gracefully if credentials are missing.
    """
    target = engine or settings.ocr_engine
    if target == "google_vision":
        if not settings.google_vision_api_key:
            log.warning("Google Vision key not set — falling back to Tesseract")
            return TesseractOCR()
        return GoogleVisionOCR()
    elif target == "azure":
        if not settings.azure_doc_intelligence_key:
            log.warning("Azure key not set — falling back to Tesseract")
            return TesseractOCR()
        return AzureDocumentOCR()
    else:
        return TesseractOCR()
