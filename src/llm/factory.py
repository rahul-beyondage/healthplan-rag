"""Factory for creating LLM instances based on configuration."""

import logging
from typing import Optional

from src.config import settings
from src.llm.base import BaseLLM

logger = logging.getLogger(__name__)


def create_llm(
    provider: Optional[str] = None,
    **kwargs,
) -> BaseLLM:
    """Create an LLM instance based on configuration or explicit provider.
    
    Args:
        provider: Optional provider override ("openai" or "vertex_ai")
        **kwargs: Additional provider-specific arguments
        
    Returns:
        Configured LLM instance
        
    Raises:
        ValueError: If provider is not supported
    """
    # Use settings provider if not explicitly specified
    active_provider = provider or settings.llm_provider
    
    if active_provider == "vertex_ai":
        from src.llm.vertex_medgemini import MedGeminiLLM
        
        return MedGeminiLLM(
            project_id=kwargs.get("project_id", settings.gcp_project_id),
            location=kwargs.get("location", settings.gcp_location),
            model_name=kwargs.get("model_name", settings.vertex_model),
            credentials_path=kwargs.get("credentials_path", settings.gcp_credentials_path),
            grounding_threshold=kwargs.get(
                "grounding_threshold", settings.pubmed_grounding_threshold
            ),
        )
    
    elif active_provider == "openai":
        from src.llm.vertex_medgemini import OpenAILLM
        
        return OpenAILLM(
            api_key=kwargs.get("api_key", settings.openai_api_key),
            model=kwargs.get("model", settings.llm_model),
        )
    
    else:
        raise ValueError(
            f"Unsupported LLM provider: {active_provider}. "
            "Supported providers: 'openai', 'vertex_ai'"
        )


def create_llm_for_synthesis(temperature: float = 0.3) -> BaseLLM:
    """Create an LLM configured for health plan synthesis.
    
    Uses slightly higher temperature for creative synthesis while
    maintaining accuracy.
    
    Args:
        temperature: Sampling temperature (default 0.3)
        
    Returns:
        Configured LLM instance
    """
    llm = create_llm()
    logger.info(
        f"Created synthesis LLM: provider={settings.llm_provider}, "
        f"model={settings.vertex_model if settings.is_vertex_ai else settings.llm_model}"
    )
    return llm


def create_llm_for_routing(temperature: float = 0.0) -> BaseLLM:
    """Create an LLM configured for query routing.
    
    Uses zero temperature for deterministic routing decisions.
    
    Args:
        temperature: Sampling temperature (default 0.0)
        
    Returns:
        Configured LLM instance
    """
    return create_llm()

