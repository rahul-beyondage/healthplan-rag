"""Citation enforcement for verifiable health claims."""

import json
import logging
import re
from dataclasses import dataclass
from typing import Optional

from llama_index.llms.openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)


@dataclass
class VerifiedClaim:
    """A claim verified against sources."""
    
    claim: str
    source_number: Optional[int]
    source_title: Optional[str]
    doi: Optional[str]
    page_numbers: Optional[list[int]]
    is_verified: bool
    verification_note: str = ""


@dataclass
class CitationReport:
    """Report on citation verification."""
    
    total_claims: int
    verified_claims: int
    unverified_claims: int
    claims: list[VerifiedClaim]
    
    @property
    def verification_rate(self) -> float:
        """Calculate verification rate."""
        if self.total_claims == 0:
            return 0.0
        return self.verified_claims / self.total_claims


CLAIM_EXTRACTION_PROMPT = """Extract all factual medical claims from the following text.

Text:
{text}

For each claim, note if it references a source (e.g., [Source 1], [Source 2]).

Respond in JSON format:
{{
    "claims": [
        {{"claim": "the factual claim", "source_ref": "Source 1" or null if none}}
    ]
}}

Focus on:
- Medical facts and statistics
- Treatment recommendations
- Risk assessments
- Research findings

Ignore:
- General statements
- Disclaimers
- Questions"""


class CitationEnforcer:
    """Enforces verifiable citations for medical claims.
    
    Ensures that every factual claim in a health plan response
    is backed by a specific, verifiable source.
    """
    
    def __init__(self, llm: Optional[OpenAI] = None):
        """Initialize the citation enforcer.
        
        Args:
            llm: OpenAI LLM for claim extraction
        """
        self.llm = llm or OpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.0,
        )
    
    def extract_citations(self, text: str) -> list[tuple[str, int]]:
        """Extract [Source X] citations from text.
        
        Args:
            text: Text to extract citations from
            
        Returns:
            List of (sentence, source_number) tuples
        """
        # Pattern to match [Source X] or [Source X, Y]
        pattern = r'\[Source\s*(\d+(?:\s*,\s*\d+)*)\]'
        
        citations = []
        
        # Split into sentences (rough)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        for sentence in sentences:
            matches = re.findall(pattern, sentence)
            if matches:
                for match in matches:
                    # Handle multiple sources like [Source 1, 2]
                    source_nums = [int(n.strip()) for n in match.split(',')]
                    for num in source_nums:
                        citations.append((sentence, num))
        
        return citations
    
    def verify_citations(
        self,
        response_text: str,
        sources: list[dict],
    ) -> CitationReport:
        """Verify that claims are properly cited.
        
        Args:
            response_text: Generated response text
            sources: List of source dictionaries with paper_title, doi, etc.
            
        Returns:
            CitationReport with verification results
        """
        # Extract claims using LLM
        claims = self._extract_claims(response_text)
        
        # Build source lookup
        source_lookup = {
            i + 1: source 
            for i, source in enumerate(sources)
        }
        
        verified_claims = []
        
        for claim_data in claims:
            claim_text = claim_data.get("claim", "")
            source_ref = claim_data.get("source_ref")
            
            is_verified = False
            source_num = None
            source_title = None
            doi = None
            page_numbers = None
            note = ""
            
            if source_ref:
                # Extract source number from reference
                match = re.search(r'(\d+)', str(source_ref))
                if match:
                    source_num = int(match.group(1))
                    
                    if source_num in source_lookup:
                        source = source_lookup[source_num]
                        is_verified = True
                        source_title = source.get("paper_title")
                        doi = source.get("doi")
                        page_numbers = source.get("pages")
                        note = "Citation verified"
                    else:
                        note = f"Source {source_num} not found in provided sources"
            else:
                note = "No citation provided for this claim"
            
            verified_claims.append(VerifiedClaim(
                claim=claim_text,
                source_number=source_num,
                source_title=source_title,
                doi=doi,
                page_numbers=page_numbers,
                is_verified=is_verified,
                verification_note=note,
            ))
        
        # Count stats
        total = len(verified_claims)
        verified = sum(1 for c in verified_claims if c.is_verified)
        
        return CitationReport(
            total_claims=total,
            verified_claims=verified,
            unverified_claims=total - verified,
            claims=verified_claims,
        )
    
    def _extract_claims(self, text: str) -> list[dict]:
        """Extract factual claims from text using LLM.
        
        Args:
            text: Text to extract claims from
            
        Returns:
            List of claim dictionaries
        """
        prompt = CLAIM_EXTRACTION_PROMPT.format(text=text[:4000])
        
        try:
            response = self.llm.complete(prompt)
            response_text = response.text.strip()
            
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
            
            result = json.loads(response_text)
            return result.get("claims", [])
            
        except Exception as e:
            logger.error(f"Failed to extract claims: {e}")
            # Fallback: extract sentences with source references
            return self._fallback_claim_extraction(text)
    
    def _fallback_claim_extraction(self, text: str) -> list[dict]:
        """Fallback claim extraction using regex.
        
        Args:
            text: Text to process
            
        Returns:
            List of claim dictionaries
        """
        claims = []
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        for sentence in sentences:
            # Only consider sentences with citations or medical keywords
            has_citation = bool(re.search(r'\[Source\s*\d+\]', sentence))
            has_medical = any(
                kw in sentence.lower()
                for kw in ['study', 'research', 'evidence', 'suggests', 
                          'shows', 'indicates', 'found', 'demonstrated',
                          'risk', 'treatment', 'patients', 'significantly']
            )
            
            if has_citation or has_medical:
                match = re.search(r'\[Source\s*(\d+)\]', sentence)
                source_ref = f"Source {match.group(1)}" if match else None
                claims.append({
                    "claim": sentence.strip(),
                    "source_ref": source_ref,
                })
        
        return claims
    
    def format_citation(
        self,
        source_number: int,
        paper_title: str,
        doi: Optional[str] = None,
        page_numbers: Optional[list[int]] = None,
    ) -> str:
        """Format a citation for display.
        
        Args:
            source_number: Source number
            paper_title: Paper title
            doi: DOI if available
            page_numbers: Page numbers if available
            
        Returns:
            Formatted citation string
        """
        parts = [f"[{source_number}] {paper_title}"]
        
        if doi:
            parts.append(f"DOI: {doi}")
        
        if page_numbers:
            if len(page_numbers) == 1:
                parts.append(f"p. {page_numbers[0]}")
            else:
                parts.append(f"pp. {min(page_numbers)}-{max(page_numbers)}")
        
        return " | ".join(parts)
    
    def generate_bibliography(self, sources: list[dict]) -> str:
        """Generate a formatted bibliography from sources.
        
        Args:
            sources: List of source dictionaries
            
        Returns:
            Formatted bibliography string
        """
        lines = ["## References", ""]
        
        for i, source in enumerate(sources, 1):
            citation = self.format_citation(
                source_number=i,
                paper_title=source.get("paper_title", "Unknown"),
                doi=source.get("doi"),
                page_numbers=source.get("pages"),
            )
            lines.append(citation)
        
        return "\n".join(lines)

