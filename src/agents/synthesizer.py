"""Health plan synthesizer with citation enforcement and Med-Gemini integration."""

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from llama_index.llms.openai import OpenAI

from src.agents.router import DataSource, QueryRouter, RoutedQuery
from src.config import settings
from src.llm.base import BaseLLM, Citation as LLMCitation, LLMResponse
from src.llm.factory import create_llm
from src.retrieval.biobank_rag import BiobankRAG, SQLQueryResult
from src.retrieval.paper_rag import PaperRAG, RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """A citation for a health plan claim."""
    
    source_number: int
    paper_title: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None  # Added for PubMed links
    section: Optional[str] = None
    page_numbers: Optional[list[int]] = None
    data_source: str = "paper"  # "paper", "pubmed", or "biobank"
    snippet: Optional[str] = None  # Added for grounding snippets


@dataclass
class HealthPlanResponse:
    """Complete health plan response with citations."""
    
    health_plan: str
    citations: list[Citation]
    patient_context: Optional[dict] = None
    research_context: Optional[str] = None
    pubmed_context: Optional[str] = None  # Context from PubMed grounding
    confidence_score: float = 0.0
    warnings: list[str] = field(default_factory=list)
    raw_data: Optional[dict] = None
    grounding_metadata: Optional[dict] = None  # Metadata from grounding


SYNTHESIS_PROMPT = """You are a healthcare AI assistant generating a personalized health plan.

## Instructions
1. Synthesize information from research papers AND patient data
2. Every medical claim MUST reference a source using [Source X] notation
3. Be specific and actionable in recommendations
4. Acknowledge limitations and uncertainties
5. Do NOT make recommendations without supporting evidence

## Patient Context
{patient_context}

## Research Evidence (Local Papers)
{research_context}

## PubMed Research (Latest Published Studies)
{pubmed_context}

## User Query
{query}

## Response Format
Generate a structured health plan with the following sections:

### Summary
Brief overview of key findings relevant to the patient.

### Evidence-Based Insights
What the research says about the patient's condition/markers. Use [Source X] citations for local papers and [PubMed X] for PubMed sources.

### Personalized Recommendations
Specific, actionable recommendations based on the evidence. Each recommendation must cite sources.

### Important Considerations
Limitations, when to consult a doctor, potential risks.

### Next Steps
Concrete actions the patient should consider.

Remember: Every factual claim must include a citation referring to the provided research evidence."""


PUBMED_GROUNDING_PROMPT = """You are a medical AI assistant with access to PubMed research databases.

Find the most relevant peer-reviewed research for the following medical query. 
Focus on high-quality evidence: meta-analyses, systematic reviews, and large clinical trials.

Query: {query}

Provide relevant findings with citations. Include DOIs when available."""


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
    - Research paper evidence (PaperRAG - local papers)
    - PubMed grounding (Med-Gemini - open access research)
    - Patient biobank data (BiobankRAG)
    - Intelligent query routing
    - Citation enforcement
    
    With Med-Gemini integration:
    - Can use PubMed grounding for real-time access to millions of papers
    - 1M+ token context window allows for comprehensive synthesis
    - Better medical accuracy with healthcare-tuned model
    """
    
    def __init__(
        self,
        paper_rag: Optional[PaperRAG] = None,
        biobank_rag: Optional[BiobankRAG] = None,
        router: Optional[QueryRouter] = None,
        llm: Optional[Union[OpenAI, BaseLLM]] = None,
    ):
        """Initialize the synthesizer.
        
        Args:
            paper_rag: Paper RAG pipeline for local papers
            biobank_rag: Biobank RAG pipeline
            router: Query router
            llm: LLM instance (OpenAI or Med-Gemini)
        """
        self.paper_rag = paper_rag or PaperRAG()
        self.biobank_rag = biobank_rag or BiobankRAG()
        self.router = router or QueryRouter()
        
        # Use the LLM factory to create the appropriate LLM
        if llm is not None:
            self.llm = llm
            self._use_grounding = False  # Manual LLM provided
        elif settings.is_vertex_ai:
            # Use Med-Gemini with grounding capabilities
            self.llm = create_llm()
            self._use_grounding = settings.enable_pubmed_grounding
            logger.info(
                f"Using Med-Gemini ({settings.vertex_model}) with "
                f"PubMed grounding: {self._use_grounding}"
            )
        else:
            # Use OpenAI
            self.llm = OpenAI(
                model=settings.llm_model,
                api_key=settings.openai_api_key,
                temperature=0.3,
            )
            self._use_grounding = False
            logger.info(f"Using OpenAI ({settings.llm_model})")
    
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
        pubmed_context = ""
        citations = []
        pubmed_citations = []
        grounding_metadata = None
        
        # Get patient data if needed
        if routed.needs_biobank:
            patient_context = await self._get_patient_context(routed)
        
        # Get local paper research evidence if needed
        if routed.needs_local_papers:
            research_context, citations = await self._get_research_context(routed)
        
        # Get PubMed research via grounding if enabled
        if routed.needs_pubmed and self._use_grounding:
            pubmed_context, pubmed_citations, grounding_metadata = await self._get_pubmed_context(
                routed
            )
        
        # Combine all citations
        all_citations = citations + pubmed_citations
        
        # Generate health plan
        health_plan = await self._synthesize_plan(
            query=query,
            patient_context=patient_context,
            research_context=research_context,
            pubmed_context=pubmed_context,
        )
        
        # Calculate confidence
        confidence = await self._calculate_confidence(
            health_plan=health_plan,
            num_sources=len(all_citations),
            has_patient_data=patient_context is not None,
            query=query,
        )
        
        # Check for warnings
        warnings = self._generate_warnings(
            health_plan=health_plan,
            citations=all_citations,
            patient_context=patient_context,
        )
        
        return HealthPlanResponse(
            health_plan=health_plan,
            citations=all_citations,
            patient_context=patient_context,
            research_context=research_context,
            pubmed_context=pubmed_context,
            confidence_score=confidence,
            warnings=warnings,
            grounding_metadata=grounding_metadata,
            raw_data={
                "routed_query": {
                    "original": routed.original_query,
                    "paper_query": routed.paper_query,
                    "pubmed_query": routed.pubmed_query,
                    "biobank_query": routed.biobank_query,
                    "reasoning": routed.reasoning,
                    "use_pubmed_grounding": routed.use_pubmed_grounding,
                },
                "provider": settings.llm_provider,
                "model": settings.vertex_model if settings.is_vertex_ai else settings.llm_model,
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
        """Get research context from local papers.
        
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
    
    async def _get_pubmed_context(
        self,
        routed: RoutedQuery,
    ) -> tuple[str, list[Citation], Optional[dict]]:
        """Get research context from PubMed via grounding.
        
        Uses Med-Gemini's grounding capability to search PubMed/PMC
        and retrieve relevant research with citations.
        
        Args:
            routed: Routed query
            
        Returns:
            Tuple of (formatted_context, citations, grounding_metadata)
        """
        if not self._use_grounding:
            return "", [], None
        
        query = routed.pubmed_query or routed.paper_query or routed.original_query
        
        try:
            # Use grounding to search PubMed
            prompt = PUBMED_GROUNDING_PROMPT.format(query=query)
            
            # Generate with grounding enabled
            response: LLMResponse = await self.llm.generate_with_grounding(
                prompt=prompt,
                enable_grounding=True,
                temperature=0.1,  # Low temperature for factual retrieval
                max_tokens=4096,
            )
            
            # Convert LLM citations to our Citation format
            citations = []
            for idx, llm_citation in enumerate(response.citations, 1):
                citations.append(Citation(
                    source_number=idx + 100,  # Offset to avoid conflict with local papers
                    paper_title=llm_citation.title,
                    doi=llm_citation.doi,
                    url=llm_citation.url,
                    data_source="pubmed" if llm_citation.source_type in ["pubmed", "pmc"] else "web",
                    snippet=llm_citation.snippet,
                ))
            
            # Format the context with PubMed markers
            context = f"[PubMed Research Results]\n{response.text}"
            
            logger.info(
                f"Retrieved {len(citations)} PubMed citations via grounding"
            )
            
            return context, citations, response.grounding_metadata
            
        except Exception as e:
            logger.error(f"Failed to get PubMed context via grounding: {e}")
            return "", [], None
    
    async def _synthesize_plan(
        self,
        query: str,
        patient_context: Optional[dict],
        research_context: str,
        pubmed_context: str = "",
    ) -> str:
        """Synthesize the health plan using LLM.
        
        Args:
            query: Original query
            patient_context: Patient data context
            research_context: Research evidence from local papers
            pubmed_context: Research evidence from PubMed grounding
            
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
        
        # Format research contexts
        if not research_context:
            research_context = "No local research papers available."
        
        if not pubmed_context:
            pubmed_context = "No PubMed research retrieved."
        
        prompt = SYNTHESIS_PROMPT.format(
            patient_context=patient_text,
            research_context=research_context,
            pubmed_context=pubmed_context,
            query=query,
        )
        
        # Use appropriate method based on LLM type
        if isinstance(self.llm, BaseLLM):
            # Use our custom LLM interface
            response = await self.llm.generate(
                prompt=prompt,
                temperature=0.3,
                max_tokens=4096,
            )
            return response.text.strip()
        else:
            # Use LlamaIndex OpenAI interface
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
            if isinstance(self.llm, BaseLLM):
                response = await self.llm.generate(
                    prompt=prompt,
                    temperature=0.0,
                    max_tokens=10,
                )
                score = float(response.text.strip())
            else:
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

