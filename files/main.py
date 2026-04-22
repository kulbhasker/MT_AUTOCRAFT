"""
api/main.py — Layer 7: FastAPI REST API + Word/Excel Export

Endpoints:
  POST /api/v1/ingest         — Upload image or PDF for ingestion
  POST /api/v1/query          — Ask a question; returns grounded answer + citations
  POST /api/v1/export/word    — Export query answer as .docx
  POST /api/v1/export/excel   — Export structured data as .xlsx
  GET  /api/v1/health         — Liveness check

Auth: JWT Bearer tokens (HS256)
"""

from __future__ import annotations

import io
import os
import uuid
from datetime import datetime, timedelta
from typing import Annotated, Optional

import structlog
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel, Field

from config.settings import get_settings
from ingestion.embedder import DataLake, EmbeddingService, VectorStore
from ingestion.ocr_engine import get_ocr_engine
from ingestion.preprocessor import PreprocessingPipeline
from output.word_exporter import WordExporter
from output.excel_exporter import ExcelExporter
from rag.generator import RAGGenerator
from rag.retriever import HybridRetriever

log = structlog.get_logger(__name__)
settings = get_settings()

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="MT Autocraft GenAI API",
    description="RAG-based AI assistant for handwritten notes",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared services (singleton-ish, initialised at startup) ───────────────────

_services: dict = {}


@app.on_event("startup")
async def startup():
    log.info("api_startup", mode=settings.deployment_mode)
    _services["vector_store"] = VectorStore()
    _services["embedding_service"] = EmbeddingService()
    _services["retriever"] = HybridRetriever(
        vector_store=_services["vector_store"],
        embedding_service=_services["embedding_service"],
    )
    _services["generator"] = RAGGenerator()
    _services["preprocessing"] = PreprocessingPipeline()
    _services["data_lake"] = DataLake()
    _services["word_exporter"] = WordExporter()
    _services["excel_exporter"] = ExcelExporter()


# ── JWT Auth ──────────────────────────────────────────────────────────────────

security = HTTPBearer()


def create_access_token(subject: str) -> str:
    expire = datetime.utcnow() + timedelta(hours=settings.jwt_expiry_hours)
    payload = {"sub": subject, "exp": expire, "iat": datetime.utcnow()}
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
        user = payload.get("sub")
        if not user:
            raise HTTPException(status_code=401, detail="Invalid token")
        return user
    except JWTError as e:
        raise HTTPException(status_code=401, detail=f"Token error: {e}")


AuthUser = Annotated[str, Depends(verify_token)]


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    filter_document_id: Optional[str] = None
    filter_subject: Optional[str] = None
    export_format: Optional[str] = None  # "word" | "excel" | None


class SourceCitation(BaseModel):
    chunk_id: str
    document_id: str
    page: int
    summary: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    model: str
    latency_ms: int
    faithfulness_score: Optional[float] = None


class IngestResponse(BaseModel):
    document_id: str
    chunks_created: int
    ocr_confidence: float
    engine_used: str
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    deployment_mode: str
    timestamp: str


# ── Auth endpoint ─────────────────────────────────────────────────────────────

@app.post("/api/v1/token", response_model=TokenResponse, tags=["Auth"])
async def get_token(request: TokenRequest):
    """
    Issue a JWT token. In production, validate against your IdP / LDAP.
    This stub accepts any non-empty credentials for development.
    """
    if not request.username or not request.password:
        raise HTTPException(status_code=400, detail="Username and password required")
    # TODO: Replace with real credential validation
    token = create_access_token(subject=request.username)
    return TokenResponse(access_token=token)


# ── Ingest endpoint ───────────────────────────────────────────────────────────

@app.post("/api/v1/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_document(
    user: AuthUser,
    file: UploadFile = File(...),
    source_filename: str = Form(default=""),
    author: str = Form(default=""),
    subject: str = Form(default=""),
):
    """
    Layer 0-4: Upload an image or PDF, run OCR, chunk, embed, and store.
    Accepts: JPEG, PNG, PDF, TIFF (up to 50 MB).
    """
    MAX_SIZE = 50 * 1024 * 1024
    image_bytes = await file.read()
    if len(image_bytes) > MAX_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit")

    allowed_types = {"image/jpeg", "image/png", "image/tiff", "application/pdf"}
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}")

    document_id = str(uuid.uuid4())
    doc_meta = {
        "document_id": document_id,
        "source_filename": source_filename or file.filename or document_id,
        "author": author,
        "subject": subject,
        "uploaded_by": user,
    }

    try:
        # Layer 1: OCR
        ocr_engine = get_ocr_engine()
        ocr_result = ocr_engine.process(image_bytes, document_id)

        # Store raw image + OCR JSON in data lake
        dl: DataLake = _services["data_lake"]
        ext = file.content_type.split("/")[-1]
        dl.store_raw_image(document_id, image_bytes, ext)
        dl.store_ocr_result(document_id, ocr_result.raw_json)

        # Layer 2: Pre-process + chunk
        pipeline: PreprocessingPipeline = _services["preprocessing"]
        chunks = pipeline.process(ocr_result, doc_meta)
        dl.store_chunks(document_id, chunks)

        # Layers 3+4: Embed + store
        emb_service: EmbeddingService = _services["embedding_service"]
        vs: VectorStore = _services["vector_store"]
        embedded = emb_service.embed_chunks(chunks)
        vs.upsert(embedded)

        # Log to data lake
        dl.store_processing_log(document_id, {
            "document_id": document_id,
            "chunks": len(chunks),
            "ocr_confidence": ocr_result.overall_confidence,
            "ocr_engine": ocr_result.engine_used,
        })

        log.info("ingest_success",
                 doc_id=document_id,
                 chunks=len(chunks),
                 confidence=round(ocr_result.overall_confidence, 3))

        return IngestResponse(
            document_id=document_id,
            chunks_created=len(chunks),
            ocr_confidence=round(ocr_result.overall_confidence, 3),
            engine_used=ocr_result.engine_used,
            message=f"Document ingested successfully. {len(chunks)} chunks indexed.",
        )

    except Exception as e:
        log.error("ingest_failed", doc_id=document_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")


# ── Query endpoint ────────────────────────────────────────────────────────────

@app.post("/api/v1/query", response_model=QueryResponse, tags=["Query"])
async def query_notes(request: QueryRequest, user: AuthUser):
    """
    Layers 5-6: Retrieve relevant chunks and generate a grounded answer.
    Target latency: < 3 seconds for typical queries.
    """
    filter_meta = {}
    if request.filter_document_id:
        filter_meta["document_id"] = {"$eq": request.filter_document_id}
    if request.filter_subject:
        filter_meta["subject_category"] = {"$eq": request.filter_subject}

    try:
        retriever: HybridRetriever = _services["retriever"]
        generator: RAGGenerator = _services["generator"]

        chunks = retriever.retrieve(
            query=request.question,
            top_k_final=request.top_k,
            filter_meta=filter_meta or None,
        )

        result = generator.generate(question=request.question, retrieved_chunks=chunks)

        return QueryResponse(
            answer=result.answer,
            sources=[
                SourceCitation(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    page=c.page,
                    summary=c.summary,
                    score=round(c.score, 4),
                )
                for c in result.sources
            ],
            model=result.model,
            latency_ms=result.latency_ms,
            faithfulness_score=result.faithfulness_score,
        )

    except Exception as e:
        log.error("query_failed", question=request.question[:80], error=str(e))
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")


# ── Export endpoints ──────────────────────────────────────────────────────────

@app.post("/api/v1/export/word", tags=["Export"])
async def export_word(request: QueryRequest, user: AuthUser):
    """Retrieve answer and export it as a formatted .docx file."""
    retriever: HybridRetriever = _services["retriever"]
    generator: RAGGenerator = _services["generator"]
    exporter: WordExporter = _services["word_exporter"]

    chunks = retriever.retrieve(query=request.question, top_k_final=request.top_k)
    result = generator.generate(question=request.question, retrieved_chunks=chunks)
    doc_bytes = exporter.export(question=request.question, result=result)

    filename = f"mta_notes_export_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.docx"
    return StreamingResponse(
        io.BytesIO(doc_bytes),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/v1/export/excel", tags=["Export"])
async def export_excel(request: QueryRequest, user: AuthUser):
    """Retrieve answer and export structured data as .xlsx."""
    retriever: HybridRetriever = _services["retriever"]
    generator: RAGGenerator = _services["generator"]
    exporter: ExcelExporter = _services["excel_exporter"]

    chunks = retriever.retrieve(query=request.question, top_k_final=request.top_k)
    result = generator.generate(question=request.question, retrieved_chunks=chunks)
    wb_bytes = exporter.export(question=request.question, result=result)

    filename = f"mta_notes_export_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return StreamingResponse(
        io.BytesIO(wb_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/api/v1/health", response_model=HealthResponse, tags=["Meta"])
async def health():
    return HealthResponse(
        status="ok",
        version="1.0.0",
        deployment_mode=settings.deployment_mode,
        timestamp=datetime.utcnow().isoformat(),
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=settings.api_host, port=settings.api_port, reload=True)
