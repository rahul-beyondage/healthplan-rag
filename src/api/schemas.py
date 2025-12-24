"""Pydantic schemas for API request/response validation."""

from typing import Any, Optional

from pydantic import BaseModel, Field


# ============== Request Schemas ==============

class IngestPapersRequest(BaseModel):
    """Request to ingest PDF papers."""
    
    pdf_paths: list[str] = Field(
        ...,
        description="List of paths to PDF files to ingest",
    )


class IngestBiobankRequest(BaseModel):
    """Request to ingest biobank data."""
    
    csv_path: str = Field(
        ...,
        description="Path to CSV file containing biobank data",
    )
    column_descriptions: Optional[dict[str, dict]] = Field(
        default=None,
        description="Optional mapping of column names to descriptions",
    )


class QueryRequest(BaseModel):
    """Request for direct RAG query."""
    
    query: str = Field(
        ...,
        description="Natural language query",
        min_length=3,
        max_length=2000,
    )
    data_source: Optional[str] = Field(
        default=None,
        description="Force specific data source: 'papers', 'biobank', or 'both'",
    )
    top_k: int = Field(
        default=5,
        description="Number of results to return",
        ge=1,
        le=20,
    )
    metadata_filter: Optional[dict[str, Any]] = Field(
        default=None,
        description="Metadata filter for paper search",
    )


class HealthPlanRequest(BaseModel):
    """Request to generate a health plan."""
    
    query: str = Field(
        ...,
        description="Health-related query or question",
        min_length=10,
        max_length=2000,
    )
    patient_id: Optional[str] = Field(
        default=None,
        description="Patient identifier for personalized recommendations",
    )
    include_citations: bool = Field(
        default=True,
        description="Whether to include detailed citations",
    )
    include_confidence: bool = Field(
        default=True,
        description="Whether to include confidence scoring",
    )


class PatientComparisonRequest(BaseModel):
    """Request to compare patient data to population."""
    
    patient_id: str = Field(
        ...,
        description="Patient identifier",
    )
    markers: list[str] = Field(
        ...,
        description="List of marker column names to compare",
    )


# ============== Response Schemas ==============

class Citation(BaseModel):
    """Citation for a health claim."""
    
    source_number: int
    paper_title: Optional[str] = None
    doi: Optional[str] = None
    section: Optional[str] = None
    page_numbers: Optional[list[int]] = None
    data_source: str = "paper"


class ConfidenceScore(BaseModel):
    """Confidence assessment for a response."""
    
    overall_score: float
    evidence_score: float
    citation_score: float
    recommendation: str
    flags: list[str] = []


class IngestResponse(BaseModel):
    """Response from ingestion endpoint."""
    
    success: bool
    message: str
    documents_processed: int = 0
    chunks_created: int = 0
    errors: list[str] = []


class QueryResponse(BaseModel):
    """Response from direct query endpoint."""
    
    query: str
    data_source: str
    results: list[dict[str, Any]]
    summary: Optional[str] = None
    sql: Optional[str] = None  # For biobank queries


class HealthPlanResponse(BaseModel):
    """Response from health plan generation."""
    
    health_plan: str
    citations: list[Citation] = []
    confidence: Optional[ConfidenceScore] = None
    patient_context: Optional[dict[str, Any]] = None
    warnings: list[str] = []


class PatientComparisonResponse(BaseModel):
    """Response from patient comparison endpoint."""
    
    patient_id: str
    comparisons: dict[str, dict[str, Any]]


class StatsResponse(BaseModel):
    """Response with pipeline statistics."""
    
    paper_rag: dict[str, Any]
    biobank_rag: dict[str, Any]


class ErrorResponse(BaseModel):
    """Standard error response."""
    
    error: str
    detail: Optional[str] = None
    code: str = "INTERNAL_ERROR"

