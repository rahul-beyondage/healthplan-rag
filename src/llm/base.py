"""Base LLM interface for provider abstraction."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Citation:
    """A citation from grounded retrieval."""
    
    title: str
    url: Optional[str] = None
    doi: Optional[str] = None
    snippet: str = ""
    source_type: str = "web"  # "web", "pubmed", "pmc"
    

@dataclass
class LLMResponse:
    """Standardized response from any LLM provider."""
    
    text: str
    citations: list[Citation] = field(default_factory=list)
    grounding_metadata: Optional[dict] = None
    usage: Optional[dict] = None  # Token usage info
    model: str = ""
    provider: str = ""


class BaseLLM(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Generate a response without grounding.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            LLMResponse with the generated text
        """
        pass
    
    @abstractmethod
    async def generate_with_grounding(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_grounding: bool = True,
        temperature: float = 0.3,
        max_tokens: int = 8192,
    ) -> LLMResponse:
        """Generate a response with optional grounding (e.g., PubMed search).
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt
            enable_grounding: Whether to enable grounded retrieval
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            LLMResponse with text and citations from grounding
        """
        pass
    
    def generate_sync(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Synchronous version of generate."""
        import asyncio
        return asyncio.run(self.generate(prompt, system_prompt, temperature, max_tokens))
    
    def generate_with_grounding_sync(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_grounding: bool = True,
        temperature: float = 0.3,
        max_tokens: int = 8192,
    ) -> LLMResponse:
        """Synchronous version of generate_with_grounding."""
        import asyncio
        return asyncio.run(
            self.generate_with_grounding(
                prompt, system_prompt, enable_grounding, temperature, max_tokens
            )
        )

