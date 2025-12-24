"""Health plan generation endpoint."""

import logging

from fastapi import APIRouter, HTTPException, status

from src.agents.synthesizer import HealthPlanSynthesizer
from src.api.schemas import (
    Citation,
    ConfidenceScore,
    HealthPlanRequest,
    HealthPlanResponse,
)
from src.guardrails.citations import CitationEnforcer
from src.guardrails.confidence import ConfidenceScorer
from src.guardrails.privacy import PrivacyFilter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health-plan", tags=["Health Plan"])

# Shared instances
_synthesizer: HealthPlanSynthesizer | None = None
_citation_enforcer: CitationEnforcer | None = None
_confidence_scorer: ConfidenceScorer | None = None
_privacy_filter: PrivacyFilter | None = None


def get_synthesizer() -> HealthPlanSynthesizer:
    """Get or create synthesizer instance."""
    global _synthesizer
    if _synthesizer is None:
        _synthesizer = HealthPlanSynthesizer()
    return _synthesizer


def get_citation_enforcer() -> CitationEnforcer:
    """Get or create citation enforcer instance."""
    global _citation_enforcer
    if _citation_enforcer is None:
        _citation_enforcer = CitationEnforcer()
    return _citation_enforcer


def get_confidence_scorer() -> ConfidenceScorer:
    """Get or create confidence scorer instance."""
    global _confidence_scorer
    if _confidence_scorer is None:
        _confidence_scorer = ConfidenceScorer()
    return _confidence_scorer


def get_privacy_filter() -> PrivacyFilter:
    """Get or create privacy filter instance."""
    global _privacy_filter
    if _privacy_filter is None:
        _privacy_filter = PrivacyFilter()
    return _privacy_filter


@router.post("/generate", response_model=HealthPlanResponse)
async def generate_health_plan(request: HealthPlanRequest) -> HealthPlanResponse:
    """Generate a personalized health plan.
    
    This endpoint combines research evidence from papers with
    patient data from the biobank to create a comprehensive,
    evidence-based health plan.
    
    Features:
    - Automatic query routing to appropriate data sources
    - Parent-document retrieval for full research context
    - Text-to-SQL for population comparisons
    - Citation enforcement for every claim
    - Confidence scoring and hallucination detection
    - Privacy filtering for patient data
    """
    synthesizer = get_synthesizer()
    privacy_filter = get_privacy_filter()
    
    # Filter query for privacy
    filtered_query, _ = privacy_filter.filter_text(request.query)
    
    try:
        # Generate health plan
        result = await synthesizer.generate_health_plan(
            query=filtered_query,
            patient_id=request.patient_id,
        )
        
        # Build response citations
        citations = []
        if request.include_citations:
            for cit in result.citations:
                citations.append(Citation(
                    source_number=cit.source_number,
                    paper_title=cit.paper_title,
                    doi=cit.doi,
                    section=cit.section,
                    page_numbers=cit.page_numbers,
                    data_source=cit.data_source,
                ))
        
        # Calculate confidence
        confidence = None
        if request.include_confidence:
            confidence_scorer = get_confidence_scorer()
            
            # Calculate citation coverage
            citation_enforcer = get_citation_enforcer()
            citation_report = citation_enforcer.verify_citations(
                result.health_plan,
                [{"paper_title": c.paper_title, "doi": c.doi} for c in result.citations],
            )
            
            assessment = confidence_scorer.score(
                response_text=result.health_plan,
                num_sources=len(result.citations),
                citation_coverage=citation_report.verification_rate,
                has_patient_data=result.patient_context is not None,
            )
            
            confidence = ConfidenceScore(
                overall_score=assessment.overall_score,
                evidence_score=assessment.evidence_score,
                citation_score=assessment.citation_score,
                recommendation=assessment.recommendation,
                flags=assessment.flags,
            )
        
        # Filter patient context for privacy
        patient_context = None
        if result.patient_context:
            patient_context, _ = privacy_filter.filter_dict(result.patient_context)
        
        return HealthPlanResponse(
            health_plan=result.health_plan,
            citations=citations,
            confidence=confidence,
            patient_context=patient_context,
            warnings=result.warnings,
        )
        
    except Exception as e:
        logger.error(f"Health plan generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.post("/quick", response_model=HealthPlanResponse)
async def quick_health_plan(request: HealthPlanRequest) -> HealthPlanResponse:
    """Generate a quick health plan without full confidence analysis.
    
    This is a faster endpoint that skips detailed citation
    verification and confidence scoring.
    """
    request.include_confidence = False
    return await generate_health_plan(request)

