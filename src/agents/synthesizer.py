"""Health plan synthesizer with citation enforcement."""

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from llama_index.llms.openai import OpenAI

from src.agents.router import DataSource, QueryRouter, RoutedQuery
from src.config import settings
from src.retrieval.biobank_rag import BiobankRAG, SQLQueryResult
from src.retrieval.paper_rag import PaperRAG, RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """A citation for a health plan claim."""
    
    source_number: int
    paper_title: Optional[str] = None
    doi: Optional[str] = None
    section: Optional[str] = None
    page_numbers: Optional[list[int]] = None
    data_source: str = "paper"  # "paper" or "biobank"


@dataclass
class HealthPlanResponse:
    """Complete health plan response with citations."""
    
    health_plan: str
    citations: list[Citation]
    patient_context: Optional[dict] = None
    research_context: Optional[str] = None
    confidence_score: float = 0.0
    warnings: list[str] = field(default_factory=list)
    raw_data: Optional[dict] = None


SYNTHESIS_PROMPT = """You are a healthcare AI assistant generating a personalized health plan.

## Instructions
1. Synthesize information from research papers AND patient data
2. Every medical claim MUST reference a source using [Source X] notation
3. Be specific and actionable in recommendations
4. Acknowledge limitations and uncertainties
5. Do NOT make recommendations without supporting evidence

## Patient Context
{patient_context}

## Research Evidence
{research_context}

## User Query
{query}

## Response Format
Generate a structured health plan with the following sections:

### Summary
Brief overview of key findings relevant to the patient.

### Evidence-Based Insights
What the research says about the patient's condition/markers. Use [Source X] citations.

### Personalized Recommendations
Specific, actionable recommendations based on the evidence. Each recommendation must cite sources.

### Important Considerations
Limitations, when to consult a doctor, potential risks.

### Next Steps
Concrete actions the patient should consider.

Remember: Every factual claim must include a [Source X] citation referring to the provided research evidence."""


CONFIDENCE_PROMPT = """Evaluate the confidence level of this health plan response.

Health Plan:
{health_plan}

Available Evidence:
- Number of research sources: {num_sources}
- Patient data available: {has_patient_data}
- Query complexity: {query}

Rate confidence from 0.0 to 1.0 based on:
- Evidence quality and quantity
- How well the evidence matches the query
- Presence of verifiable citations
- Absence of unsupported claims

Respond with only a number between 0.0 and 1.0."""


class HealthPlanSynthesizer:
    """Synthesizes health plans from multiple data sources.
    
    Combines:
    - Research paper evidence (PaperRAG)
    - Patient biobank data (BiobankRAG)
    - Intelligent query routing
    - Citation enforcement
    """
    
    def __init__(
        self,
        paper_rag: Optional[PaperRAG] = None,
        biobank_rag: Optional[BiobankRAG] = None,
        router: Optional[QueryRouter] = None,
        llm: Optional[OpenAI] = None,
    ):
        """Initialize the synthesizer.
        
        Args:
            paper_rag: Paper RAG pipeline
            biobank_rag: Biobank RAG pipeline
            router: Query router
            llm: OpenAI LLM
        """
        self.paper_rag = paper_rag or PaperRAG()
        self.biobank_rag = biobank_rag or BiobankRAG()
        self.router = router or QueryRouter()
        
        self.llm = llm or OpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.3,  # Slight creativity for health plans
        )
    
    async def generate_health_plan(
        self,
        query: str,
        patient_id: Optional[str] = None,
    ) -> HealthPlanResponse:
        """Generate a personalized health plan.
        
        Args:
            query: User's health query
            patient_id: Optional patient identifier
            
        Returns:
            HealthPlanResponse with plan and citations
        """
        # Route query
        routed = self.router.route(query)
        
        # Override patient_id if provided
        if patient_id:
            routed.patient_id = patient_id
        
        # Gather context from relevant sources
        patient_context = None
        research_context = ""
        citations = []
        
        # Get patient data if needed
        if DataSource.BIOBANK in routed.data_sources or DataSource.BOTH in routed.data_sources:
            patient_context = await self._get_patient_context(routed)
        
        # Get research evidence if needed
        if DataSource.PAPERS in routed.data_sources or DataSource.BOTH in routed.data_sources:
            research_context, citations = await self._get_research_context(routed)
        
        # Generate health plan
        health_plan = await self._synthesize_plan(
            query=query,
            patient_context=patient_context,
            research_context=research_context,
        )
        
        # Calculate confidence
        confidence = await self._calculate_confidence(
            health_plan=health_plan,
            num_sources=len(citations),
            has_patient_data=patient_context is not None,
            query=query,
        )
        
        # Check for warnings
        warnings = self._generate_warnings(
            health_plan=health_plan,
            citations=citations,
            patient_context=patient_context,
        )
        
        return HealthPlanResponse(
            health_plan=health_plan,
            citations=citations,
            patient_context=patient_context,
            research_context=research_context,
            confidence_score=confidence,
            warnings=warnings,
            raw_data={
                "routed_query": {
                    "original": routed.original_query,
                    "paper_query": routed.paper_query,
                    "biobank_query": routed.biobank_query,
                    "reasoning": routed.reasoning,
                }
            },
        )
    
    def generate_health_plan_sync(
        self,
        query: str,
        patient_id: Optional[str] = None,
    ) -> HealthPlanResponse:
        """Synchronous version of generate_health_plan."""
        import asyncio
        return asyncio.run(self.generate_health_plan(query, patient_id))
    
    async def _get_patient_context(
        self,
        routed: RoutedQuery,
    ) -> Optional[dict]:
        """Get patient context from biobank.
        
        Args:
            routed: Routed query
            
        Returns:
            Patient context dictionary
        """
        if not routed.patient_id:
            # Try to get aggregate statistics instead
            if routed.biobank_query:
                result = self.biobank_rag.query(routed.biobank_query)
                if result.success:
                    return {
                        "type": "aggregate",
                        "query": routed.biobank_query,
                        "sql": result.sql,
                        "summary": result.summary,
                        "data": result.data.to_dict() if not result.data.empty else {},
                    }
            return None
        
        # Get patient-specific data
        patient_summary = self.biobank_rag.get_patient_summary(routed.patient_id)
        
        if not patient_summary:
            return {"error": f"Patient {routed.patient_id} not found"}
        
        return {
            "type": "patient",
            "patient_id": routed.patient_id,
            "markers": patient_summary.get("markers", {}),
        }
    
    async def _get_research_context(
        self,
        routed: RoutedQuery,
    ) -> tuple[str, list[Citation]]:
        """Get research context from papers.
        
        Args:
            routed: Routed query
            
        Returns:
            Tuple of (formatted_context, citations)
        """
        query = routed.paper_query or routed.original_query
        
        context, source_info = self.paper_rag.retrieve_for_context(
            query=query,
            top_k=5,
        )
        
        citations = [
            Citation(
                source_number=info["source_number"],
                paper_title=info["paper_title"],
                doi=info["doi"],
                section=info["section"],
                page_numbers=info.get("pages"),
                data_source="paper",
            )
            for info in source_info
        ]
        
        return context, citations
    
    async def _synthesize_plan(
        self,
        query: str,
        patient_context: Optional[dict],
        research_context: str,
    ) -> str:
        """Synthesize the health plan using LLM.
        
        Args:
            query: Original query
            patient_context: Patient data context
            research_context: Research evidence context
            
        Returns:
            Generated health plan text
        """
        # Format patient context
        if patient_context:
            if patient_context.get("type") == "patient":
                patient_text = f"Patient ID: {patient_context.get('patient_id')}\n"
                patient_text += "Health Markers:\n"
                for marker, data in patient_context.get("markers", {}).items():
                    value = data.get("value", "N/A")
                    percentile = data.get("percentile", "N/A")
                    patient_text += f"  - {marker}: {value} (percentile: {percentile}%)\n"
            elif patient_context.get("type") == "aggregate":
                patient_text = f"Population Statistics:\n{patient_context.get('summary', 'No data available')}"
            else:
                patient_text = "Patient data unavailable or error occurred."
        else:
            patient_text = "No patient-specific data available."
        
        # Format research context
        if not research_context:
            research_context = "No relevant research papers found for this query."
        
        prompt = SYNTHESIS_PROMPT.format(
            patient_context=patient_text,
            research_context=research_context,
            query=query,
        )
        
        response = self.llm.complete(prompt)
        return response.text.strip()
    
    async def _calculate_confidence(
        self,
        health_plan: str,
        num_sources: int,
        has_patient_data: bool,
        query: str,
    ) -> float:
        """Calculate confidence score for the health plan.
        
        Args:
            health_plan: Generated health plan
            num_sources: Number of research sources
            has_patient_data: Whether patient data was available
            query: Original query
            
        Returns:
            Confidence score (0.0 to 1.0)
        """
        prompt = CONFIDENCE_PROMPT.format(
            health_plan=health_plan[:2000],  # Truncate for efficiency
            num_sources=num_sources,
            has_patient_data=has_patient_data,
            query=query,
        )
        
        try:
            response = self.llm.complete(prompt)
            score = float(response.text.strip())
            return max(0.0, min(1.0, score))
        except (ValueError, Exception) as e:
            logger.error(f"Failed to calculate confidence: {e}")
            # Heuristic fallback
            base_score = 0.5
            if num_sources > 3:
                base_score += 0.2
            if has_patient_data:
                base_score += 0.1
            return min(1.0, base_score)
    
    def _generate_warnings(
        self,
        health_plan: str,
        citations: list[Citation],
        patient_context: Optional[dict],
    ) -> list[str]:
        """Generate warnings about the health plan.
        
        Args:
            health_plan: Generated plan
            citations: List of citations
            patient_context: Patient context
            
        Returns:
            List of warning messages
        """
        warnings = []
        
        # Check for missing citations
        if not citations:
            warnings.append(
                "No research papers were found to support this response. "
                "Recommendations may be based on general knowledge only."
            )
        
        # Check for missing patient data
        if patient_context and patient_context.get("error"):
            warnings.append(
                f"Patient data error: {patient_context.get('error')}. "
                "Recommendations are not personalized."
            )
        
        # Check for low citation count
        if 0 < len(citations) < 3:
            warnings.append(
                "Limited research evidence available. "
                "Consider consulting additional sources."
            )
        
        # Standard medical disclaimer
        warnings.append(
            "This AI-generated health plan is for informational purposes only. "
            "Always consult a qualified healthcare professional before making "
            "medical decisions."
        )
        
        return warnings

