"""
rag/generator.py — Layer 6: LLM-Based Response Generation

Builds a three-part prompt:
  1. System message  — role, grounding instructions, output format
  2. Context window  — top-K retrieved chunks with source citations
  3. User question   — original natural language query

Uses Claude Sonnet 4 as the primary LLM.
Falls back to GPT-4o if Anthropic key is unavailable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import structlog

from config.settings import get_settings
from rag.retriever import RetrievedChunk

log = structlog.get_logger(__name__)
settings = get_settings()


SYSTEM_PROMPT = """You are an AI assistant for MT Autocraft that answers questions \
about handwritten notes that have been digitised and indexed.

STRICT GROUNDING RULES:
- Answer ONLY from the retrieved note excerpts provided in the context below.
- If the context does not contain enough information to answer, say:
  "I could not find sufficient information in the indexed notes to answer this question."
- Do NOT draw on general knowledge or training data to fill gaps.
- Every factual claim in your response must be supported by a specific source citation.
- Use the citation format: [DOC_ID, p.PAGE, DATE] immediately after each supported claim.

OUTPUT GUIDELINES:
- Be concise and direct — use bullet points for lists of facts.
- If asked for a summary, structure it with: Key Points, Action Items, Decisions.
- If asked for an export (Word/Excel), confirm the structure you will export.
- Maintain a professional, neutral tone suitable for internal business use.

You are grounded. You are accurate. You cite your sources."""


CONTEXT_TEMPLATE = """
=== RETRIEVED NOTE EXCERPTS ===
{context_blocks}
=== END OF CONTEXT ===

USER QUESTION: {question}
"""


@dataclass
class GenerationResult:
    answer: str
    sources: list[RetrievedChunk]
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    faithfulness_score: Optional[float] = None

    def format_with_sources(self) -> str:
        sources_section = "\n\n**Sources consulted:**\n"
        for chunk in self.sources:
            sources_section += f"- {chunk.citation}: {chunk.summary}\n"
        return self.answer + sources_section


# ── Prompt Builder ────────────────────────────────────────────────────────────

class PromptBuilder:
    """
    Assembles the final prompt within the LLM's context window budget.
    Trims context if needed, prioritising highest-ranked chunks.
    """

    MAX_CONTEXT_TOKENS = 150_000        # conservative limit for Claude Sonnet 4
    APPROX_CHARS_PER_TOKEN = 4

    def build(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        max_context_tokens: Optional[int] = None,
    ) -> tuple[str, list[RetrievedChunk]]:
        """
        Returns (user_message, chunks_used).
        Chunks are included in rank order until token budget is exhausted.
        """
        budget = (max_context_tokens or self.MAX_CONTEXT_TOKENS) * self.APPROX_CHARS_PER_TOKEN
        context_blocks = []
        chunks_used = []
        chars_used = len(question) + 500  # base prompt overhead

        for chunk in retrieved_chunks:
            block = chunk.format_for_context()
            if chars_used + len(block) > budget:
                log.debug("context_budget_reached",
                          chunks_included=len(chunks_used),
                          chunks_skipped=len(retrieved_chunks) - len(chunks_used))
                break
            context_blocks.append(block)
            chunks_used.append(chunk)
            chars_used += len(block)

        user_message = CONTEXT_TEMPLATE.format(
            context_blocks="\n".join(context_blocks),
            question=question,
        )
        return user_message, chunks_used


# ── LLM Clients ───────────────────────────────────────────────────────────────

class AnthropicGenerator:
    """Claude Sonnet 4 — primary LLM for MT Autocraft pipeline."""

    def __init__(self):
        import anthropic
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.llm_model

    def generate(self, user_message: str) -> tuple[str, int, int]:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        text = response.content[0].text
        return text, response.usage.input_tokens, response.usage.output_tokens


class OpenAIGenerator:
    """GPT-4o fallback."""

    def __init__(self):
        import openai
        self._client = openai.OpenAI(api_key=settings.openai_api_key)

    def generate(self, user_message: str) -> tuple[str, int, int]:
        response = self._client.chat.completions.create(
            model="gpt-4o",
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        msg = response.choices[0].message.content
        usage = response.usage
        return msg, usage.prompt_tokens, usage.completion_tokens


# ── Generation Pipeline ───────────────────────────────────────────────────────

class RAGGenerator:
    """
    Layer 6: Takes retrieved chunks and a question, produces a grounded answer.
    """

    def __init__(self):
        self.prompt_builder = PromptBuilder()
        self._llm = self._init_llm()

    def _init_llm(self):
        if settings.anthropic_api_key:
            log.info("llm_ready", model=settings.llm_model, provider="anthropic")
            return AnthropicGenerator()
        elif settings.openai_api_key:
            log.warning("Anthropic key not set — falling back to GPT-4o")
            return OpenAIGenerator()
        else:
            raise RuntimeError("No LLM API key configured. Set ANTHROPIC_API_KEY or OPENAI_API_KEY.")

    def generate(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> GenerationResult:
        t0 = time.time()

        # Build prompt
        user_message, chunks_used = self.prompt_builder.build(question, retrieved_chunks)

        # Call LLM
        answer, input_tokens, output_tokens = self._llm.generate(user_message)

        elapsed_ms = int((time.time() - t0) * 1000)

        log.info("generation_complete",
                 question=question[:80],
                 chunks_in_context=len(chunks_used),
                 input_tokens=input_tokens,
                 output_tokens=output_tokens,
                 latency_ms=elapsed_ms)

        return GenerationResult(
            answer=answer,
            sources=chunks_used,
            model=settings.llm_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed_ms,
        )
