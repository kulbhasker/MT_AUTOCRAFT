"""
config/settings.py — Central configuration for the MTA GenAI pipeline.
All secrets are loaded from environment variables / .env file.
"""

from __future__ import annotations
from enum import Enum
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings


class DeploymentMode(str, Enum):
    CLOUD = "cloud"
    HYBRID = "hybrid"
    ON_PREMISE = "on_premise"


class Settings(BaseSettings):
    # ── Deployment mode ──────────────────────────────────────────────────────
    deployment_mode: DeploymentMode = DeploymentMode.CLOUD

    # ── OCR (Layer 1) ────────────────────────────────────────────────────────
    google_vision_api_key: str = Field(default="", env="GOOGLE_VISION_API_KEY")
    azure_doc_intelligence_endpoint: str = Field(default="", env="AZURE_DOC_INTEL_ENDPOINT")
    azure_doc_intelligence_key: str = Field(default="", env="AZURE_DOC_INTEL_KEY")
    ocr_confidence_threshold: float = 0.70          # discard words below this
    ocr_engine: str = "google_vision"               # "google_vision" | "azure" | "tesseract"

    # ── Chunking (Layer 2) ───────────────────────────────────────────────────
    chunk_min_tokens: int = 200
    chunk_max_tokens: int = 600
    chunk_breakpoint_threshold: float = 0.85        # semantic similarity cutoff

    # ── Embedding (Layer 3) ──────────────────────────────────────────────────
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 3072
    embedding_batch_size: int = 100

    # ── Vector Store (Layer 4) ───────────────────────────────────────────────
    pinecone_api_key: str = Field(default="", env="PINECONE_API_KEY")
    pinecone_index_name: str = "mta-notes"
    pinecone_environment: str = "us-east-1"
    vector_top_k: int = 20                          # candidates before re-ranking

    # ── Data Lake ────────────────────────────────────────────────────────────
    aws_access_key_id: str = Field(default="", env="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = Field(default="", env="AWS_SECRET_ACCESS_KEY")
    s3_bucket_raw: str = "mta-notes-raw"
    s3_bucket_processed: str = "mta-notes-processed"
    s3_region: str = "ap-south-1"

    # ── RAG (Layer 5) ────────────────────────────────────────────────────────
    retrieval_top_k_final: int = 5                  # chunks sent to LLM
    reranker_model: str = "rerank-english-v3.0"     # Cohere re-ranker
    cohere_api_key: str = Field(default="", env="COHERE_API_KEY")
    hybrid_search_alpha: float = 0.7                # 0 = BM25 only, 1 = dense only

    # ── LLM (Layer 6) ────────────────────────────────────────────────────────
    anthropic_api_key: str = Field(default="", env="ANTHROPIC_API_KEY")
    llm_model: str = "claude-sonnet-4-20250514"
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.1                    # low for factual grounding

    # ── API (Layer 7) ────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    jwt_secret_key: str = Field(default="change-me-in-production", env="JWT_SECRET_KEY")
    jwt_algorithm: str = "HS256"
    jwt_expiry_hours: int = 8
    api_rate_limit_per_minute: int = 60

    # ── Observability (Layer 8) ──────────────────────────────────────────────
    langsmith_api_key: str = Field(default="", env="LANGSMITH_API_KEY")
    langsmith_project: str = "mta-genai-pipeline"
    ragas_faithfulness_threshold: float = 0.80
    ragas_relevancy_threshold: float = 0.75
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
