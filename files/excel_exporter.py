"""
output/excel_exporter.py — Layer 7 output: export RAG answer to .xlsx
"""

from __future__ import annotations

import io
import re
from datetime import datetime

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

from rag.generator import GenerationResult


_HEADER_FILL = PatternFill("solid", fgColor="1F497D")
_ALT_FILL = PatternFill("solid", fgColor="DCE6F1")
_THIN = Border(
    left=Side(style="thin", color="CCCCCC"),
    right=Side(style="thin", color="CCCCCC"),
    top=Side(style="thin", color="CCCCCC"),
    bottom=Side(style="thin", color="CCCCCC"),
)


class ExcelExporter:
    """
    Exports RAG results as a structured .xlsx workbook with:
      Sheet 1 — Summary (question, answer, metadata)
      Sheet 2 — Action Items (bullet points parsed from answer)
      Sheet 3 — Sources (all retrieved chunks with metadata)
    """

    def export(self, question: str, result: GenerationResult) -> bytes:
        wb = openpyxl.Workbook()

        self._write_summary_sheet(wb.active, question, result)
        self._write_action_items_sheet(wb.create_sheet("Action Items"), result)
        self._write_sources_sheet(wb.create_sheet("Sources"), result)

        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def _write_summary_sheet(self, ws, question: str, result: GenerationResult):
        ws.title = "Summary"
        ws.column_dimensions["A"].width = 22
        ws.column_dimensions["B"].width = 80

        rows = [
            ("Generated", datetime.utcnow().strftime("%d %B %Y, %H:%M UTC")),
            ("Model", result.model),
            ("Latency (ms)", str(result.latency_ms)),
            ("Sources used", str(len(result.sources))),
            ("", ""),
            ("Question", question),
            ("", ""),
            ("Answer", result.answer),
        ]
        for r_idx, (label, value) in enumerate(rows, start=1):
            ws.cell(r_idx, 1, label).font = Font(bold=True, size=10, color="1F497D")
            cell = ws.cell(r_idx, 2, value)
            cell.font = Font(size=10)
            cell.alignment = Alignment(wrap_text=True)
            if label == "Answer":
                ws.row_dimensions[r_idx].height = 120

    def _write_action_items_sheet(self, ws, result: GenerationResult):
        ws.title = "Action Items"
        ws.column_dimensions["A"].width = 6
        ws.column_dimensions["B"].width = 70
        ws.column_dimensions["C"].width = 20

        # Header
        for col, text in enumerate(["#", "Action Item", "Source"], start=1):
            cell = ws.cell(1, col, text)
            cell.font = Font(bold=True, color="FFFFFF", size=10)
            cell.fill = _HEADER_FILL
            cell.border = _THIN

        # Parse bullet points / numbered items from answer
        action_items = self._extract_action_items(result.answer)
        for i, (item, source) in enumerate(action_items, start=2):
            fill = _ALT_FILL if i % 2 == 0 else PatternFill()
            ws.cell(i, 1, i - 1).fill = fill
            ws.cell(i, 2, item).fill = fill
            ws.cell(i, 3, source).fill = fill
            ws.cell(i, 2).alignment = Alignment(wrap_text=True)
            for col in range(1, 4):
                ws.cell(i, col).border = _THIN
                ws.cell(i, col).font = Font(size=10)

    def _extract_action_items(self, text: str) -> list[tuple[str, str]]:
        items = []
        lines = text.split("\n")
        citation_pattern = re.compile(r"\[([^\]]+)\]")
        for line in lines:
            line = line.strip()
            if line.startswith(("- ", "• ", "* ", "→ ")):
                content = line.lstrip("-•*→ ").strip()
                citations = citation_pattern.findall(content)
                clean = citation_pattern.sub("", content).strip()
                source = "; ".join(citations) if citations else ""
                if clean:
                    items.append((clean, source))
            elif re.match(r"^\d+\.", line):
                content = re.sub(r"^\d+\.\s*", "", line).strip()
                citations = citation_pattern.findall(content)
                clean = citation_pattern.sub("", content).strip()
                source = "; ".join(citations) if citations else ""
                if clean:
                    items.append((clean, source))
        return items or [("See Summary sheet for full answer", "")]

    def _write_sources_sheet(self, ws, result: GenerationResult):
        ws.title = "Sources"
        headers = ["Rank", "Document ID", "Page", "Subject", "Date Ingested", "Score", "Summary"]
        col_widths = [6, 36, 6, 16, 14, 8, 60]
        for col, (h, w) in enumerate(zip(headers, col_widths), start=1):
            ws.column_dimensions[ws.cell(1, col).column_letter].width = w
            cell = ws.cell(1, col, h)
            cell.font = Font(bold=True, color="FFFFFF", size=10)
            cell.fill = _HEADER_FILL
            cell.border = _THIN

        for r, chunk in enumerate(result.sources, start=2):
            fill = _ALT_FILL if r % 2 == 0 else PatternFill()
            row_data = [
                chunk.rank,
                chunk.document_id,
                chunk.page,
                chunk.metadata.get("subject_category", ""),
                chunk.metadata.get("ingested_at", "")[:10],
                round(chunk.score, 4),
                chunk.summary,
            ]
            for col, val in enumerate(row_data, start=1):
                cell = ws.cell(r, col, val)
                cell.font = Font(size=10)
                cell.fill = fill
                cell.border = _THIN
            ws.cell(r, 7).alignment = Alignment(wrap_text=True)
