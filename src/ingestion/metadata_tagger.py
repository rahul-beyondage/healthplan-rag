"""LLM-based metadata tagging for medical papers."""

import json
import logging
from dataclasses import dataclass
from typing import Optional

from llama_index.core.llms import LLM
from llama_index.llms.openai import OpenAI

from src.config import settings
from src.ingestion.pdf_parser import ParsedDocument

logger = logging.getLogger(__name__)


@dataclass
class PaperMetadata:
    """Structured metadata extracted from a medical paper."""
    
    disease_areas: list[str]
    target_demographics: list[str]
    study_type: str  # e.g., "Randomized Controlled Trial", "Meta-Analysis"
    evidence_level: str  # e.g., "Level 1", "Level 2", "Case Study"
    key_findings: list[str]
    interventions: list[str]
    biomarkers_mentioned: list[str]
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "disease_areas": self.disease_areas,
            "target_demographics": self.target_demographics,
            "study_type": self.study_type,
            "evidence_level": self.evidence_level,
            "key_findings": self.key_findings,
            "interventions": self.interventions,
            "biomarkers_mentioned": self.biomarkers_mentioned,
        }
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict())


TAGGING_PROMPT = """You are a medical research analyst. Analyze the following medical paper excerpt and extract structured metadata.

Paper Title: {title}
DOI: {doi}

Abstract/Content:
{content}

Extract the following information in JSON format:
{{
    "disease_areas": ["list of medical conditions/diseases discussed"],
    "target_demographics": ["list of patient populations, e.g., 'adults over 50', 'women with diabetes'"],
    "study_type": "type of study (e.g., 'Randomized Controlled Trial', 'Cohort Study', 'Meta-Analysis', 'Systematic Review', 'Case Study', 'Review Article')",
    "evidence_level": "Level 1 (systematic reviews, RCTs), Level 2 (cohort studies), Level 3 (case-control), Level 4 (case series), Level 5 (expert opinion)",
    "key_findings": ["list of 2-3 main findings or conclusions"],
    "interventions": ["list of treatments, drugs, or interventions studied"],
    "biomarkers_mentioned": ["list of biomarkers, lab values, or health markers mentioned"]
}}

Respond ONLY with the JSON object, no additional text."""


class MetadataTagger:
    """Extract structured metadata from medical papers using LLM."""
    
    def __init__(self, llm: Optional[LLM] = None):
        """Initialize the metadata tagger.
        
        Args:
            llm: LlamaIndex LLM instance (defaults to OpenAI)
        """
        self.llm = llm or OpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.0,  # Deterministic for consistent tagging
        )
    
    def tag_document(
        self,
        document: ParsedDocument,
        max_content_length: int = 4000,
    ) -> PaperMetadata:
        """Extract metadata from a parsed document.
        
        Args:
            document: Parsed PDF document
            max_content_length: Maximum characters to send to LLM
            
        Returns:
            PaperMetadata object
        """
        # Prepare content (prefer abstract, fall back to beginning of document)
        content = document.abstract or ""
        
        # Add content from first sections if abstract is short
        if len(content) < 500:
            for section in document.sections[:3]:
                if section.section_type != "references":
                    content += f"\n\n{section.title}:\n{section.content[:1000]}"
                    if len(content) > max_content_length:
                        break
        
        content = content[:max_content_length]
        
        # Format prompt
        prompt = TAGGING_PROMPT.format(
            title=document.title,
            doi=document.doi or "Not available",
            content=content,
        )
        
        try:
            # Call LLM
            response = self.llm.complete(prompt)
            response_text = response.text.strip()
            
            # Parse JSON response
            # Handle potential markdown code blocks
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
            
            metadata_dict = json.loads(response_text)
            
            return PaperMetadata(
                disease_areas=metadata_dict.get("disease_areas", []),
                target_demographics=metadata_dict.get("target_demographics", []),
                study_type=metadata_dict.get("study_type", "Unknown"),
                evidence_level=metadata_dict.get("evidence_level", "Unknown"),
                key_findings=metadata_dict.get("key_findings", []),
                interventions=metadata_dict.get("interventions", []),
                biomarkers_mentioned=metadata_dict.get("biomarkers_mentioned", []),
            )
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            return self._empty_metadata()
        except Exception as e:
            logger.error(f"Error tagging document '{document.title}': {e}")
            return self._empty_metadata()
    
    def _empty_metadata(self) -> PaperMetadata:
        """Return empty metadata object."""
        return PaperMetadata(
            disease_areas=[],
            target_demographics=[],
            study_type="Unknown",
            evidence_level="Unknown",
            key_findings=[],
            interventions=[],
            biomarkers_mentioned=[],
        )
    
    def tag_documents(
        self,
        documents: list[ParsedDocument],
    ) -> list[tuple[ParsedDocument, PaperMetadata]]:
        """Tag multiple documents.
        
        Args:
            documents: List of parsed documents
            
        Returns:
            List of (document, metadata) tuples
        """
        results = []
        
        for doc in documents:
            logger.info(f"Tagging document: {doc.title}")
            metadata = self.tag_document(doc)
            results.append((doc, metadata))
        
        logger.info(f"Tagged {len(results)} documents")
        return results

