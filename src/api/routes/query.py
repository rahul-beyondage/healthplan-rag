"""Direct RAG query endpoints."""

import logging

from fastapi import APIRouter, HTTPException, status

from src.agents.router import DataSource, QueryRouter
from src.api.schemas import (
    PatientComparisonRequest,
    PatientComparisonResponse,
    QueryRequest,
    QueryResponse,
)
from src.retrieval.biobank_rag import BiobankRAG
from src.retrieval.paper_rag import PaperRAG

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Query"])

# Shared instances
_paper_rag: PaperRAG | None = None
_biobank_rag: BiobankRAG | None = None
_router: QueryRouter | None = None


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


def get_router() -> QueryRouter:
    """Get or create Query Router instance."""
    global _router
    if _router is None:
        _router = QueryRouter()
    return _router


@router.post("/", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Execute a RAG query against papers or biobank.
    
    This endpoint can automatically route to the appropriate
    data source, or you can specify one explicitly.
    """
    query_router = get_router()
    
    # Determine data source
    if request.data_source:
        if request.data_source == "papers":
            data_sources = [DataSource.PAPERS]
        elif request.data_source == "biobank":
            data_sources = [DataSource.BIOBANK]
        else:
            data_sources = [DataSource.BOTH]
    else:
        # Auto-route
        routed = query_router.route(request.query)
        data_sources = routed.data_sources
    
    results = []
    summary = None
    sql = None
    
    try:
        # Query papers
        if DataSource.PAPERS in data_sources or DataSource.BOTH in data_sources:
            paper_rag = get_paper_rag()
            paper_results = paper_rag.retrieve(
                query=request.query,
                top_k=request.top_k,
                metadata_filter=request.metadata_filter,
            )
            
            for r in paper_results:
                results.append({
                    "type": "paper",
                    "content": r.parent_content,
                    "paper_title": r.paper_title,
                    "section": r.section_title,
                    "doi": r.doi,
                    "pages": r.page_numbers,
                    "score": r.relevance_score,
                })
        
        # Query biobank
        if DataSource.BIOBANK in data_sources or DataSource.BOTH in data_sources:
            biobank_rag = get_biobank_rag()
            biobank_result = biobank_rag.query(
                question=request.query,
                generate_summary=True,
            )
            
            if biobank_result.success:
                sql = biobank_result.sql
                summary = biobank_result.summary
                
                # Add data rows as results
                for _, row in biobank_result.data.head(10).iterrows():
                    results.append({
                        "type": "biobank",
                        "data": row.to_dict(),
                    })
        
        return QueryResponse(
            query=request.query,
            data_source=str(data_sources[0].value) if data_sources else "unknown",
            results=results,
            summary=summary,
            sql=sql,
        )
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.post("/papers")
async def query_papers(request: QueryRequest) -> QueryResponse:
    """Query only the research papers."""
    request.data_source = "papers"
    return await query(request)


@router.post("/biobank")
async def query_biobank(request: QueryRequest) -> QueryResponse:
    """Query only the biobank data."""
    request.data_source = "biobank"
    return await query(request)


@router.post("/patient-comparison", response_model=PatientComparisonResponse)
async def compare_patient(request: PatientComparisonRequest) -> PatientComparisonResponse:
    """Compare a patient's markers to the population.
    
    Returns percentile rankings and population statistics
    for the specified markers.
    """
    biobank_rag = get_biobank_rag()
    
    try:
        result = biobank_rag.compare_to_population(
            patient_id=request.patient_id,
            markers=request.markers,
        )
        
        if "error" in result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=result["error"],
            )
        
        return PatientComparisonResponse(
            patient_id=result["patient_id"],
            comparisons=result["comparisons"],
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Patient comparison failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/patient/{patient_id}")
async def get_patient(patient_id: str) -> dict:
    """Get summary of a patient's data."""
    biobank_rag = get_biobank_rag()
    
    try:
        summary = biobank_rag.get_patient_summary(patient_id)
        
        if not summary:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient {patient_id} not found",
            )
        
        return summary
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get patient data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

