"""Confidence scoring and hallucination detection for health responses."""

import logging
import re
from dataclasses import dataclass
from typing import Optional

from llama_index.llms.openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ConfidenceAssessment:
    """Assessment of response confidence."""
    
    overall_score: float  # 0.0 to 1.0
    evidence_score: float
    citation_score: float
    specificity_score: float
    consistency_score: float
    flags: list[str]
    recommendation: str  # "high_confidence", "review_recommended", "low_confidence"


class ConfidenceScorer:
    """Score confidence in AI-generated health responses.
    
    Combines multiple signals to assess reliability:
    - Evidence backing (number and quality of sources)
    - Citation coverage (claims with vs without citations)
    - Response specificity (vague vs specific claims)
    - Internal consistency
    """
    
    # Phrases indicating uncertainty or hedging
    UNCERTAINTY_PHRASES = [
        "may", "might", "could", "possibly", "potentially",
        "some evidence suggests", "it's possible", "in some cases",
        "generally", "typically", "often", "sometimes",
        "not well understood", "limited evidence", "more research needed",
    ]
    
    # Phrases indicating high confidence (which need backing)
    STRONG_CLAIM_PHRASES = [
        "proven", "definitely", "always", "never", "guaranteed",
        "100%", "certainly", "undoubtedly", "absolutely",
        "cures", "eliminates", "completely",
    ]
    
    def __init__(self, llm: Optional[OpenAI] = None):
        """Initialize the confidence scorer.
        
        Args:
            llm: OpenAI LLM for advanced assessment
        """
        self.llm = llm or OpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.0,
        )
    
    def score(
        self,
        response_text: str,
        num_sources: int,
        citation_coverage: float,
        has_patient_data: bool = False,
    ) -> ConfidenceAssessment:
        """Calculate confidence score for a response.
        
        Args:
            response_text: Generated response
            num_sources: Number of source documents used
            citation_coverage: Ratio of cited claims (0.0 to 1.0)
            has_patient_data: Whether patient-specific data was available
            
        Returns:
            ConfidenceAssessment with detailed scores
        """
        flags = []
        
        # Calculate evidence score
        evidence_score = self._calculate_evidence_score(num_sources, has_patient_data)
        
        # Citation score (from external calculation)
        citation_score = citation_coverage
        
        # Specificity score
        specificity_score = self._calculate_specificity_score(response_text)
        
        # Consistency score
        consistency_score = self._calculate_consistency_score(response_text)
        
        # Check for red flags
        flags.extend(self._check_red_flags(response_text))
        
        # Calculate overall score (weighted average)
        overall_score = (
            evidence_score * 0.3 +
            citation_score * 0.35 +
            specificity_score * 0.15 +
            consistency_score * 0.20
        )
        
        # Penalty for flags
        flag_penalty = min(0.3, len(flags) * 0.05)
        overall_score = max(0.0, overall_score - flag_penalty)
        
        # Determine recommendation
        if overall_score >= 0.7:
            recommendation = "high_confidence"
        elif overall_score >= 0.4:
            recommendation = "review_recommended"
        else:
            recommendation = "low_confidence"
        
        return ConfidenceAssessment(
            overall_score=round(overall_score, 2),
            evidence_score=round(evidence_score, 2),
            citation_score=round(citation_score, 2),
            specificity_score=round(specificity_score, 2),
            consistency_score=round(consistency_score, 2),
            flags=flags,
            recommendation=recommendation,
        )
    
    def _calculate_evidence_score(
        self,
        num_sources: int,
        has_patient_data: bool,
    ) -> float:
        """Calculate score based on evidence availability.
        
        Args:
            num_sources: Number of research sources
            has_patient_data: Whether patient data was used
            
        Returns:
            Evidence score (0.0 to 1.0)
        """
        # Base score from source count
        if num_sources == 0:
            source_score = 0.0
        elif num_sources < 3:
            source_score = 0.4
        elif num_sources < 5:
            source_score = 0.7
        else:
            source_score = 0.9
        
        # Bonus for patient data
        patient_bonus = 0.1 if has_patient_data else 0.0
        
        return min(1.0, source_score + patient_bonus)
    
    def _calculate_specificity_score(self, text: str) -> float:
        """Calculate how specific vs vague the response is.
        
        Args:
            text: Response text
            
        Returns:
            Specificity score (0.0 to 1.0)
        """
        text_lower = text.lower()
        
        # Count uncertainty phrases
        uncertainty_count = sum(
            1 for phrase in self.UNCERTAINTY_PHRASES
            if phrase in text_lower
        )
        
        # Count specific indicators
        specific_indicators = [
            r"\d+%",  # Percentages
            r"\d+\s*(?:mg|mcg|IU|mmol|units)",  # Dosages
            r"\d+\s*(?:days?|weeks?|months?)",  # Time periods
            r"study of \d+",  # Study sizes
            r"\[Source \d+\]",  # Citations
        ]
        
        specific_count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in specific_indicators
        )
        
        # Calculate score
        word_count = len(text.split())
        uncertainty_ratio = uncertainty_count / max(1, word_count / 100)
        specific_ratio = specific_count / max(1, word_count / 100)
        
        base_score = 0.5
        score = base_score - (uncertainty_ratio * 0.3) + (specific_ratio * 0.3)
        
        return max(0.0, min(1.0, score))
    
    def _calculate_consistency_score(self, text: str) -> float:
        """Check for internal consistency in the response.
        
        Args:
            text: Response text
            
        Returns:
            Consistency score (0.0 to 1.0)
        """
        # Look for contradictory patterns
        contradictions = [
            (r"should\s+\w+", r"should not\s+\w+"),
            (r"recommended", r"not recommended"),
            (r"beneficial", r"harmful"),
            (r"increases", r"decreases"),
        ]
        
        text_lower = text.lower()
        contradiction_count = 0
        
        for pos_pattern, neg_pattern in contradictions:
            has_positive = bool(re.search(pos_pattern, text_lower))
            has_negative = bool(re.search(neg_pattern, text_lower))
            
            # Having both isn't necessarily bad (nuanced discussion)
            # But multiple instances might indicate issues
            if has_positive and has_negative:
                contradiction_count += 0.5
        
        # Penalty for contradictions
        score = 1.0 - (contradiction_count * 0.2)
        return max(0.0, score)
    
    def _check_red_flags(self, text: str) -> list[str]:
        """Check for red flags in the response.
        
        Args:
            text: Response text
            
        Returns:
            List of flag descriptions
        """
        flags = []
        text_lower = text.lower()
        
        # Strong claims without qualification
        for phrase in self.STRONG_CLAIM_PHRASES:
            if phrase in text_lower:
                # Check if it's near a citation
                pattern = rf"{phrase}.{{0,50}}\[Source"
                if not re.search(pattern, text_lower):
                    flags.append(f"Strong claim '{phrase}' without immediate citation")
        
        # Generic advice without personalization
        generic_phrases = [
            "consult your doctor",
            "talk to your healthcare provider",
            "seek medical advice",
        ]
        generic_count = sum(1 for p in generic_phrases if p in text_lower)
        
        if generic_count > 2:
            flags.append("Excessive generic medical disclaimers")
        
        # Very short response (might be incomplete)
        if len(text.split()) < 100:
            flags.append("Response may be too brief for comprehensive advice")
        
        # No citations at all
        if "[Source" not in text:
            flags.append("No citations found in response")
        
        return flags
    
    def add_confidence_disclaimer(
        self,
        response_text: str,
        assessment: ConfidenceAssessment,
    ) -> str:
        """Add appropriate disclaimer based on confidence.
        
        Args:
            response_text: Original response
            assessment: Confidence assessment
            
        Returns:
            Response with disclaimer appended
        """
        if assessment.recommendation == "high_confidence":
            disclaimer = (
                "\n\n---\n"
                "**Confidence: High** - This response is well-supported by the "
                "available evidence. However, always verify with a healthcare professional."
            )
        elif assessment.recommendation == "review_recommended":
            disclaimer = (
                "\n\n---\n"
                "**Confidence: Moderate** - Some aspects of this response have "
                "limited evidence support. We recommend reviewing with a healthcare "
                "professional before making decisions."
            )
        else:
            disclaimer = (
                "\n\n---\n"
                "**Confidence: Limited** - This response has significant gaps in "
                "evidence support. Please consult a healthcare professional for "
                "guidance on these topics."
            )
        
        if assessment.flags:
            disclaimer += f"\n*Flags: {', '.join(assessment.flags)}*"
        
        return response_text + disclaimer


class HallucinationDetector:
    """Detect potential hallucinations in medical responses."""
    
    def __init__(self):
        """Initialize the hallucination detector."""
        pass
    
    def check_claim_support(
        self,
        claim: str,
        context: str,
    ) -> tuple[bool, str]:
        """Check if a claim is supported by the context.
        
        Args:
            claim: The claim to verify
            context: The source context
            
        Returns:
            Tuple of (is_supported, explanation)
        """
        claim_lower = claim.lower()
        context_lower = context.lower()
        
        # Extract key terms from claim
        # Simple approach: check for significant word overlap
        claim_words = set(
            w for w in claim_lower.split()
            if len(w) > 4  # Skip short words
        )
        
        context_words = set(context_lower.split())
        
        overlap = claim_words & context_words
        overlap_ratio = len(overlap) / max(len(claim_words), 1)
        
        if overlap_ratio > 0.5:
            return True, "Claim appears supported by context"
        elif overlap_ratio > 0.2:
            return True, "Claim partially supported - review recommended"
        else:
            return False, "Claim may not be fully supported by provided sources"

