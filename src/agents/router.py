"""Query decomposition and routing agent."""

import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from llama_index.llms.openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)


class DataSource(str, Enum):
    """Available data sources for routing."""
    
    PAPERS = "papers"
    BIOBANK = "biobank"
    BOTH = "both"


@dataclass
class RoutedQuery:
    """A query routed to specific data sources."""
    
    original_query: str
    paper_query: Optional[str] = None
    biobank_query: Optional[str] = None
    data_sources: list[DataSource] = None
    patient_id: Optional[str] = None
    reasoning: str = ""
    
    def __post_init__(self):
        if self.data_sources is None:
            self.data_sources = []


ROUTING_PROMPT = """You are a healthcare AI assistant that routes queries to the appropriate data sources.

Available data sources:
1. PAPERS: Medical research papers, clinical studies, literature evidence
   - Use for: research findings, treatment efficacy, drug interactions, clinical guidelines
   - Example queries: "What does research say about...", "Is there evidence for...", "What are the side effects of..."

2. BIOBANK: Structured patient data with 300+ health markers for 15,000 people
   - Use for: patient statistics, population comparisons, marker percentiles
   - Example queries: "What is the average...", "How does patient X compare...", "Find patients with..."

3. BOTH: When the query requires combining patient data with research evidence
   - Use for: personalized recommendations, comparing patient markers to research thresholds
   - Example queries: "Based on my markers, what does research suggest...", "Given my BP, what treatments..."

Analyze the following query and determine:
1. Which data source(s) to use
2. If PAPERS or BOTH: What specific research query to search for
3. If BIOBANK or BOTH: What specific data query to execute
4. If a patient_id is mentioned or implied

User Query: {query}

Respond in JSON format:
{{
    "data_sources": ["PAPERS" and/or "BIOBANK"],
    "paper_query": "reformulated query for paper search (if applicable, else null)",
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
    1. Which data source(s) to query
    2. How to reformulate queries for each source
    3. Whether query decomposition is needed
    """
    
    def __init__(self, llm: Optional[OpenAI] = None):
        """Initialize the query router.
        
        Args:
            llm: OpenAI LLM instance
        """
        self.llm = llm or OpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.0,
        )
    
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
            
            # Convert to RoutedQuery
            data_sources = []
            for source in result.get("data_sources", []):
                if source.upper() == "PAPERS":
                    data_sources.append(DataSource.PAPERS)
                elif source.upper() == "BIOBANK":
                    data_sources.append(DataSource.BIOBANK)
            
            # If both are present, use BOTH
            if DataSource.PAPERS in data_sources and DataSource.BIOBANK in data_sources:
                data_sources = [DataSource.BOTH]
            
            return RoutedQuery(
                original_query=query,
                paper_query=result.get("paper_query"),
                biobank_query=result.get("biobank_query"),
                data_sources=data_sources or [DataSource.PAPERS],  # Default to papers
                patient_id=result.get("patient_id"),
                reasoning=result.get("reasoning", ""),
            )
            
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Failed to parse routing response: {e}")
            # Fall back to simple heuristics
            return self._fallback_routing(query)
    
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
        
        # Keywords indicating paper queries
        paper_keywords = [
            "research", "study", "evidence", "literature", "paper",
            "clinical trial", "treatment", "efficacy", "side effect",
            "recommendation", "guideline",
        ]
        
        has_biobank = any(kw in query_lower for kw in biobank_keywords)
        has_paper = any(kw in query_lower for kw in paper_keywords)
        
        # Extract potential patient ID
        patient_id = None
        import re
        patient_match = re.search(r"patient\s*[#:]?\s*(\w+)", query_lower)
        if patient_match:
            patient_id = patient_match.group(1)
        
        if has_biobank and has_paper:
            data_sources = [DataSource.BOTH]
        elif has_biobank:
            data_sources = [DataSource.BIOBANK]
        else:
            data_sources = [DataSource.PAPERS]
        
        return RoutedQuery(
            original_query=query,
            paper_query=query if DataSource.PAPERS in data_sources or DataSource.BOTH in data_sources else None,
            biobank_query=query if DataSource.BIOBANK in data_sources or DataSource.BOTH in data_sources else None,
            data_sources=data_sources,
            patient_id=patient_id,
            reasoning="Fallback routing based on keyword matching",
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

