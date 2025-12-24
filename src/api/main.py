"""FastAPI application for Healthcare Hybrid RAG."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import health_plan, ingest, query
from src.api.schemas import ErrorResponse, StatsResponse
from src.config import settings

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting Healthcare Hybrid RAG API")
    settings.ensure_directories()
    
    yield
    
    # Shutdown
    logger.info("Shutting down Healthcare Hybrid RAG API")


# Create FastAPI app
app = FastAPI(
    title="Healthcare Hybrid RAG API",
    description="""
    A hybrid RAG system for healthcare that combines:
    - **Research Papers**: Semantic search over medical literature
    - **Biobank Data**: Text-to-SQL queries over patient data
    - **Health Plans**: Personalized recommendations with citations
    
    ## Features
    - Parent-document retrieval for full research context
    - Hybrid search (BM25 + Dense) with cross-encoder reranking
    - Text-to-SQL for structured data queries
    - Citation enforcement for verifiable claims
    - Privacy filtering and confidence scoring
    """,
    version="0.1.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Error handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc) if settings.debug else None,
            code="INTERNAL_ERROR",
        ).model_dump(),
    )


# Include routers
app.include_router(ingest.router)
app.include_router(query.router)
app.include_router(health_plan.router)


# Health check
@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "0.1.0"}


# Statistics
@app.get("/stats", response_model=StatsResponse, tags=["System"])
async def get_stats():
    """Get system statistics."""
    from src.api.routes.ingest import get_biobank_rag, get_paper_rag
    
    paper_rag = get_paper_rag()
    biobank_rag = get_biobank_rag()
    
    return StatsResponse(
        paper_rag=paper_rag.get_stats(),
        biobank_rag=biobank_rag.get_stats(),
    )


# Root endpoint
@app.get("/", tags=["System"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Healthcare Hybrid RAG API",
        "version": "0.1.0",
        "endpoints": {
            "health": "/health",
            "stats": "/stats",
            "ingest_papers": "POST /ingest/papers",
            "ingest_biobank": "POST /ingest/biobank",
            "query": "POST /query/",
            "query_papers": "POST /query/papers",
            "query_biobank": "POST /query/biobank",
            "generate_plan": "POST /health-plan/generate",
            "docs": "/docs",
        },
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )

