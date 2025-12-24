"""Ingestion endpoints for papers and biobank data."""

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from src.api.schemas import (
    IngestBiobankRequest,
    IngestPapersRequest,
    IngestResponse,
)
from src.retrieval.biobank_rag import BiobankRAG
from src.retrieval.paper_rag import PaperRAG

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion"])

# Shared instances (initialized on first use)
_paper_rag: PaperRAG | None = None
_biobank_rag: BiobankRAG | None = None


def get_paper_rag() -> PaperRAG:
    """Get or create Paper RAG instance."""
    global _paper_rag
    if _paper_rag is None:
        _paper_rag = PaperRAG()
    return _paper_rag


def get_biobank_rag() -> BiobankRAG:
    """Get or create Biobank RAG instance."""
    global _biobank_rag
    if _biobank_rag is None:
        _biobank_rag = BiobankRAG()
    return _biobank_rag


@router.post("/papers", response_model=IngestResponse)
async def ingest_papers(request: IngestPapersRequest) -> IngestResponse:
    """Ingest PDF papers into the RAG system.
    
    This endpoint processes PDF files, extracts content, creates
    parent-child chunks, and indexes them for retrieval.
    """
    paper_rag = get_paper_rag()
    errors = []
    total_chunks = 0
    processed = 0
    
    for path_str in request.pdf_paths:
        path = Path(path_str)
        
        if not path.exists():
            errors.append(f"File not found: {path_str}")
            continue
        
        if not path.suffix.lower() == ".pdf":
            errors.append(f"Not a PDF file: {path_str}")
            continue
        
        try:
            chunks = paper_rag.ingest_pdf(path)
            total_chunks += chunks
            processed += 1
            logger.info(f"Ingested {path_str}: {chunks} chunks")
        except Exception as e:
            logger.error(f"Failed to ingest {path_str}: {e}")
            errors.append(f"Error processing {path_str}: {str(e)}")
    
    return IngestResponse(
        success=processed > 0,
        message=f"Processed {processed} of {len(request.pdf_paths)} files",
        documents_processed=processed,
        chunks_created=total_chunks,
        errors=errors,
    )


@router.post("/biobank", response_model=IngestResponse)
async def ingest_biobank(request: IngestBiobankRequest) -> IngestResponse:
    """Ingest biobank data from CSV file.
    
    This endpoint loads structured patient data into the SQL database
    and builds a schema index for Text-to-SQL queries.
    """
    biobank_rag = get_biobank_rag()
    
    path = Path(request.csv_path)
    
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found: {request.csv_path}",
        )
    
    if not path.suffix.lower() == ".csv":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be a CSV",
        )
    
    try:
        row_count = biobank_rag.load_biobank_data(
            csv_path=path,
            column_descriptions=request.column_descriptions,
        )
        
        return IngestResponse(
            success=True,
            message=f"Loaded {row_count} rows from biobank data",
            documents_processed=1,
            chunks_created=row_count,
            errors=[],
        )
    except Exception as e:
        logger.error(f"Failed to ingest biobank data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.delete("/papers", response_model=IngestResponse)
async def clear_papers() -> IngestResponse:
    """Clear all ingested papers from the system."""
    paper_rag = get_paper_rag()
    
    try:
        paper_rag.vector_store.clear()
        paper_rag.parent_store.clear()
        
        return IngestResponse(
            success=True,
            message="All papers cleared from the system",
            documents_processed=0,
            chunks_created=0,
            errors=[],
        )
    except Exception as e:
        logger.error(f"Failed to clear papers: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

