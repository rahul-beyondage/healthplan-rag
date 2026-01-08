"""Query decomposition and routing agent."""

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Union

from llama_index.llms.openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)


class DataSource(str, Enum):
    """Available data sources for routing."""
    
    PAPERS = "papers"       # Local custom papers (proprietary/unpublished)
    PUBMED = "pubmed"       # PubMed/PMC grounding via Med-Gemini (open access)
    BIOBANK = "biobank"     # Local biobank structured data
    BOTH = "both"           # Papers + Biobank
    ALL = "all"             # All sources (PubMed + Papers + Biobank)


@dataclass
class RoutedQuery:
    """A query routed to specific data sources."""
    
    original_query: str
    paper_query: Optional[str] = None
    pubmed_query: Optional[str] = None  # Query for PubMed grounding
    biobank_query: Optional[str] = None
    data_sources: list[DataSource] = field(default_factory=list)
    patient_id: Optional[str] = None
    reasoning: str = ""
    use_pubmed_grounding: bool = False  # Whether to use Med-Gemini grounding
    
    def __post_init__(self):
        if self.data_sources is None:
            self.data_sources = []
        
        # Determine if PubMed grounding should be used
        if DataSource.PUBMED in self.data_sources or DataSource.ALL in self.data_sources:
            self.use_pubmed_grounding = True
    
    @property
    def needs_local_papers(self) -> bool:
        """Check if query needs local paper RAG."""
        return (
            DataSource.PAPERS in self.data_sources or
            DataSource.BOTH in self.data_sources or
            DataSource.ALL in self.data_sources
        )
    
    @property
    def needs_pubmed(self) -> bool:
        """Check if query needs PubMed grounding."""
        return (
            DataSource.PUBMED in self.data_sources or
            DataSource.ALL in self.data_sources or
            self.use_pubmed_grounding
        )
    
    @property
    def needs_biobank(self) -> bool:
        """Check if query needs biobank data."""
        return (
            DataSource.BIOBANK in self.data_sources or
            DataSource.BOTH in self.data_sources or
            DataSource.ALL in self.data_sources
        )


ROUTING_PROMPT = """You are a healthcare AI assistant that routes queries to the appropriate data sources.

Available data sources:
1. PAPERS: Local/custom medical research papers (proprietary, unpublished, or specific studies)
   - Use for: internal research, proprietary studies, custom uploaded papers
   - Example queries: "What does our internal study say...", "Based on uploaded papers..."

2. PUBMED: PubMed/PubMed Central open access research (via grounding)
   - Use for: latest published research, clinical trials, peer-reviewed evidence
   - Example queries: "What does recent research say about...", "Latest clinical trials on...", "Published evidence for..."
   - Provides: Real-time access to millions of medical papers with DOIs and citations

3. BIOBANK: Structured patient data with 300+ health markers for 15,000 people
   - Use for: patient statistics, population comparisons, marker percentiles
   - Example queries: "What is the average...", "How does patient X compare...", "Find patients with..."

4. BOTH: When combining patient data with local paper research
   - Use for: personalized recommendations using local papers + patient data

5. ALL: When combining all sources (PubMed + local papers + biobank)
   - Use for: comprehensive analysis requiring latest research + custom papers + patient data

Routing Guidelines:
- Use PUBMED for general medical questions requiring up-to-date published research
- Use PAPERS only when explicitly referencing custom/uploaded papers
- Use BIOBANK for patient-specific data queries
- Use ALL when the user wants comprehensive analysis across all sources

Analyze the following query and determine:
1. Which data source(s) to use
2. For research queries: reformulate for optimal search
3. For biobank queries: identify what data is needed
4. If a patient_id is mentioned or implied

User Query: {query}

Respond in JSON format:
{{
    "data_sources": ["PUBMED" and/or "PAPERS" and/or "BIOBANK" or "ALL"],
    "pubmed_query": "reformulated query for PubMed search (if applicable, else null)",
    "paper_query": "reformulated query for local paper search (if applicable, else null)",
    "biobank_query": "reformulated query for biobank (if applicable, else null)",
    "patient_id": "extracted patient ID if mentioned (else null)",
    "reasoning": "brief explanation of routing decision"
}}"""


DECOMPOSITION_PROMPT = """Break down this complex health query into simpler sub-queries.

Query: {query}

Identify distinct information needs and create focused sub-queries.
Respond in JSON format:
{{
    "sub_queries": [
        {{"query": "sub-query 1", "purpose": "what this answers"}},
        {{"query": "sub-query 2", "purpose": "what this answers"}}
    ],
    "synthesis_strategy": "how to combine the answers"
}}"""


class QueryRouter:
    """Routes queries to appropriate RAG pipelines.
    
    Uses LLM to analyze query intent and determine:
    1. Which data source(s) to query (PAPERS, PUBMED, BIOBANK, BOTH, ALL)
    2. How to reformulate queries for each source
    3. Whether query decomposition is needed
    
    With Med-Gemini integration:
    - PUBMED: Uses grounding for real-time PubMed/PMC access
    - PAPERS: Uses local RAG for custom/proprietary papers
    - Can combine both for comprehensive research coverage
    """
    
    def __init__(self, llm: Optional[OpenAI] = None):
        """Initialize the query router.
        
        Args:
            llm: OpenAI LLM instance (used for routing decisions)
        """
        self.llm = llm or OpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.0,
        )
        # Track if we should prefer PubMed grounding (when using Vertex AI)
        self.prefer_pubmed = settings.is_vertex_ai and settings.enable_pubmed_grounding
    
    def route(self, query: str) -> RoutedQuery:
        """Route a query to appropriate data sources.
        
        Args:
            query: User query
            
        Returns:
            RoutedQuery with routing decisions
        """
        prompt = ROUTING_PROMPT.format(query=query)
        
        try:
            response = self.llm.complete(prompt)
            response_text = response.text.strip()
            
            # Parse JSON response
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
            
            result = json.loads(response_text)
            
            # Convert to RoutedQuery with new data sources
            data_sources = self._parse_data_sources(result.get("data_sources", []))
            
            # Determine if PubMed grounding should be used
            use_pubmed_grounding = (
                DataSource.PUBMED in data_sources or 
                DataSource.ALL in data_sources or
                (self.prefer_pubmed and DataSource.PAPERS in data_sources)
            )
            
            return RoutedQuery(
                original_query=query,
                paper_query=result.get("paper_query"),
                pubmed_query=result.get("pubmed_query"),
                biobank_query=result.get("biobank_query"),
                data_sources=data_sources or [DataSource.PUBMED if self.prefer_pubmed else DataSource.PAPERS],
                patient_id=result.get("patient_id"),
                reasoning=result.get("reasoning", ""),
                use_pubmed_grounding=use_pubmed_grounding,
            )
            
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Failed to parse routing response: {e}")
            # Fall back to simple heuristics
            return self._fallback_routing(query)
    
    def _parse_data_sources(self, sources: list) -> list[DataSource]:
        """Parse data sources from LLM response.
        
        Args:
            sources: List of source strings from LLM
            
        Returns:
            List of DataSource enums
        """
        data_sources = []
        
        for source in sources:
            source_upper = source.upper()
            if source_upper == "PAPERS":
                data_sources.append(DataSource.PAPERS)
            elif source_upper == "PUBMED":
                data_sources.append(DataSource.PUBMED)
            elif source_upper == "BIOBANK":
                data_sources.append(DataSource.BIOBANK)
            elif source_upper == "BOTH":
                data_sources.append(DataSource.BOTH)
            elif source_upper == "ALL":
                data_sources.append(DataSource.ALL)
        
        # Simplify combinations
        if DataSource.ALL in data_sources:
            return [DataSource.ALL]
        
        if DataSource.PAPERS in data_sources and DataSource.BIOBANK in data_sources:
            # If PUBMED is also present, use ALL
            if DataSource.PUBMED in data_sources:
                return [DataSource.ALL]
            return [DataSource.BOTH]
        
        return data_sources
    
    def _fallback_routing(self, query: str) -> RoutedQuery:
        """Fallback routing using simple heuristics.
        
        Args:
            query: User query
            
        Returns:
            RoutedQuery based on keyword matching
        """
        query_lower = query.lower()
        
        # Keywords indicating biobank queries
        biobank_keywords = [
            "patient", "marker", "average", "percentile", "compare",
            "population", "statistics", "my data", "my markers",
            "blood pressure", "cholesterol", "glucose", "bmi",
        ]
        
        # Keywords indicating local paper queries (custom/proprietary)
        local_paper_keywords = [
            "uploaded", "our study", "internal", "custom paper",
            "proprietary", "our research",
        ]
        
        # Keywords indicating general research (prefer PubMed)
        pubmed_keywords = [
            "research", "study", "evidence", "literature", "published",
            "clinical trial", "treatment", "efficacy", "side effect",
            "recommendation", "guideline", "latest", "recent",
            "pubmed", "journal", "peer-reviewed",
        ]
        
        has_biobank = any(kw in query_lower for kw in biobank_keywords)
        has_local_paper = any(kw in query_lower for kw in local_paper_keywords)
        has_pubmed = any(kw in query_lower for kw in pubmed_keywords)
        
        # Extract potential patient ID
        patient_id = None
        patient_match = re.search(r"patient\s*[#:]?\s*(\w+)", query_lower)
        if patient_match:
            patient_id = patient_match.group(1)
        
        # Determine data sources
        data_sources = []
        
        if has_local_paper:
            data_sources.append(DataSource.PAPERS)
        
        if has_pubmed or (not has_local_paper and not has_biobank):
            # Default to PubMed for research queries when Vertex AI is available
            if self.prefer_pubmed:
                data_sources.append(DataSource.PUBMED)
            else:
                data_sources.append(DataSource.PAPERS)
        
        if has_biobank:
            data_sources.append(DataSource.BIOBANK)
        
        # Simplify
        data_sources = self._parse_data_sources([s.value for s in data_sources])
        
        if not data_sources:
            data_sources = [DataSource.PUBMED if self.prefer_pubmed else DataSource.PAPERS]
        
        # Determine PubMed grounding
        use_pubmed_grounding = DataSource.PUBMED in data_sources or DataSource.ALL in data_sources
        
        return RoutedQuery(
            original_query=query,
            paper_query=query if DataSource.PAPERS in data_sources or DataSource.BOTH in data_sources else None,
            pubmed_query=query if use_pubmed_grounding else None,
            biobank_query=query if DataSource.BIOBANK in data_sources or DataSource.BOTH in data_sources or DataSource.ALL in data_sources else None,
            data_sources=data_sources,
            patient_id=patient_id,
            reasoning="Fallback routing based on keyword matching",
            use_pubmed_grounding=use_pubmed_grounding,
        )
    
    def decompose_query(self, query: str) -> list[dict]:
        """Decompose a complex query into sub-queries.
        
        Args:
            query: Complex query to decompose
            
        Returns:
            List of sub-query dictionaries
        """
        prompt = DECOMPOSITION_PROMPT.format(query=query)
        
        try:
            response = self.llm.complete(prompt)
            response_text = response.text.strip()
            
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
            
            result = json.loads(response_text)
            return result.get("sub_queries", [{"query": query, "purpose": "original query"}])
            
        except Exception as e:
            logger.error(f"Failed to decompose query: {e}")
            return [{"query": query, "purpose": "original query"}]
    
    def is_complex_query(self, query: str) -> bool:
        """Determine if a query needs decomposition.
        
        Args:
            query: User query
            
        Returns:
            True if query should be decomposed
        """
        # Simple heuristics for complexity
        indicators = [
            " and " in query.lower(),
            " also " in query.lower(),
            query.count("?") > 1,
            len(query.split()) > 30,
            ", " in query and len(query.split(",")) > 2,
        ]
        
        return sum(indicators) >= 2

