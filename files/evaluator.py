"""
observability/evaluator.py — Layer 8: Observability, Evaluation & Feedback Loop

Tracks every RAG call with:
  - LangSmith tracing  (full call lineage, latency histograms)
  - Ragas evaluation  (faithfulness, relevancy, context precision, recall)
  - Feedback capture  (thumbs up/down + text corrections → re-index trigger)
  - Alert thresholds  (metric drops trigger structured log warnings)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import structlog

from config.settings import get_settings
from rag.generator import GenerationResult
from rag.retriever import RetrievedChunk

log = structlog.get_logger(__name__)
settings = get_settings()


# ── Ragas Evaluation ──────────────────────────────────────────────────────────

@dataclass
class RAGEvaluation:
    trace_id: str
    question: str
    answer: str
    faithfulness: Optional[float] = None          # answer supported by context?
    answer_relevancy: Optional[float] = None      # does answer address question?
    context_precision: Optional[float] = None     # are retrieved chunks relevant?
    context_recall: Optional[float] = None        # did we find all needed info?
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    @property
    def passes_thresholds(self) -> bool:
        f = self.faithfulness or 1.0
        r = self.answer_relevancy or 1.0
        return (
            f >= settings.ragas_faithfulness_threshold
            and r >= settings.ragas_relevancy_threshold
        )

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "question": self.question,
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
            "timestamp": self.timestamp,
            "passes_thresholds": self.passes_thresholds,
        }


class RagasEvaluator:
    """
    Computes RAGAS metrics for a completed RAG call.
    Runs asynchronously post-response to avoid adding latency.
    """

    def __init__(self):
        self._available = self._try_init()

    def _try_init(self) -> bool:
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            self._evaluate = evaluate
            self._metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
            return True
        except ImportError:
            log.warning("ragas not installed — evaluation will be skipped")
            return False

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: Optional[str] = None,
    ) -> dict[str, float]:
        if not self._available:
            return {}

        try:
            from datasets import Dataset
            data = {
                "question": [question],
                "answer": [answer],
                "contexts": [contexts],
            }
            if ground_truth:
                data["ground_truth"] = [ground_truth]

            dataset = Dataset.from_dict(data)
            result = self._evaluate(dataset, metrics=self._metrics)
            scores = result.to_pandas().iloc[0].to_dict()
            log.info("ragas_eval_complete",
                     faithfulness=round(scores.get("faithfulness", 0), 3),
                     relevancy=round(scores.get("answer_relevancy", 0), 3))
            return scores
        except Exception as e:
            log.warning("ragas_eval_failed", error=str(e))
            return {}


# ── LangSmith Tracer ──────────────────────────────────────────────────────────

class LangSmithTracer:
    """
    Wraps LangSmith tracing. Records full pipeline lineage:
    query → retrieval → re-rank → generation → response.
    """

    def __init__(self):
        self._client = None
        if settings.langsmith_api_key:
            try:
                import langsmith
                self._client = langsmith.Client(
                    api_key=settings.langsmith_api_key
                )
                log.info("langsmith_tracer_ready", project=settings.langsmith_project)
            except Exception as e:
                log.warning("langsmith_init_failed", error=str(e))

    def log_run(
        self,
        trace_id: str,
        question: str,
        result: GenerationResult,
        retrieved_chunks: list[RetrievedChunk],
        eval_scores: dict[str, float],
    ):
        if not self._client:
            return
        try:
            self._client.create_run(
                name="mta_rag_query",
                run_type="chain",
                project_name=settings.langsmith_project,
                inputs={"question": question},
                outputs={
                    "answer": result.answer,
                    "sources": [c.chunk_id for c in result.sources],
                },
                extra={
                    "trace_id": trace_id,
                    "latency_ms": result.latency_ms,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "model": result.model,
                    "num_chunks_retrieved": len(retrieved_chunks),
                    "eval_faithfulness": eval_scores.get("faithfulness"),
                    "eval_relevancy": eval_scores.get("answer_relevancy"),
                },
            )
        except Exception as e:
            log.warning("langsmith_log_failed", error=str(e))


# ── Feedback Handler ──────────────────────────────────────────────────────────

@dataclass
class UserFeedback:
    trace_id: str
    document_id: str
    question: str
    rating: int                    # 1 = thumbs up, -1 = thumbs down
    correction: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class FeedbackHandler:
    """
    Captures user feedback and triggers re-indexing when corrections are provided.
    A correction means the answer was wrong → the chunk should be re-chunked
    with the correction as a hint, then re-embedded.
    """

    def __init__(self):
        self._feedback_store: list[UserFeedback] = []

    def record(self, feedback: UserFeedback):
        self._feedback_store.append(feedback)
        log.info("feedback_recorded",
                 trace_id=feedback.trace_id,
                 rating=feedback.rating,
                 has_correction=bool(feedback.correction))

        if feedback.rating == -1 and feedback.correction:
            self._trigger_reindex(feedback)

    def _trigger_reindex(self, feedback: UserFeedback):
        """
        Queue the document for re-chunking with the correction as additional context.
        In production, this pushes to an SQS queue or Celery task.
        """
        log.warning("reindex_triggered",
                    doc_id=feedback.document_id,
                    correction=feedback.correction[:100])
        # TODO: Push to async queue
        # from tasks import reindex_document
        # reindex_document.delay(feedback.document_id, hint=feedback.correction)

    def summary(self) -> dict:
        total = len(self._feedback_store)
        positive = sum(1 for f in self._feedback_store if f.rating == 1)
        negative = sum(1 for f in self._feedback_store if f.rating == -1)
        corrections = sum(1 for f in self._feedback_store if f.correction)
        return {
            "total_feedback": total,
            "positive": positive,
            "negative": negative,
            "corrections_submitted": corrections,
            "satisfaction_rate": round(positive / max(total, 1), 3),
        }


# ── Observability Orchestrator ────────────────────────────────────────────────

class ObservabilityLayer:
    """
    Single entry point for all Layer 8 concerns.
    Call .record() after every RAG query completes.
    """

    def __init__(self):
        self.ragas = RagasEvaluator()
        self.tracer = LangSmithTracer()
        self.feedback = FeedbackHandler()

    def record(
        self,
        question: str,
        result: GenerationResult,
        retrieved_chunks: list[RetrievedChunk],
    ) -> RAGEvaluation:
        trace_id = str(uuid.uuid4())

        # Evaluate with Ragas
        contexts = [c.text for c in retrieved_chunks]
        eval_scores = self.ragas.evaluate(question, result.answer, contexts)

        evaluation = RAGEvaluation(
            trace_id=trace_id,
            question=question,
            answer=result.answer,
            faithfulness=eval_scores.get("faithfulness"),
            answer_relevancy=eval_scores.get("answer_relevancy"),
            context_precision=eval_scores.get("context_precision"),
            context_recall=eval_scores.get("context_recall"),
        )

        # Attach score to result for downstream use
        result.faithfulness_score = evaluation.faithfulness

        # LangSmith trace
        self.tracer.log_run(trace_id, question, result, retrieved_chunks, eval_scores)

        # Alert if metrics fall below thresholds
        if not evaluation.passes_thresholds:
            log.warning("rag_quality_alert",
                        trace_id=trace_id,
                        faithfulness=evaluation.faithfulness,
                        relevancy=evaluation.answer_relevancy,
                        threshold_faithfulness=settings.ragas_faithfulness_threshold,
                        threshold_relevancy=settings.ragas_relevancy_threshold)

        log.info("observability_recorded",
                 trace_id=trace_id,
                 passes=evaluation.passes_thresholds,
                 **evaluation.to_dict())

        return evaluation
