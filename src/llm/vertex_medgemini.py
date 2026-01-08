"""Vertex AI Med-Gemini LLM with PubMed grounding support."""

import logging
import os
from typing import Any, Optional

from src.llm.base import BaseLLM, Citation, LLMResponse

logger = logging.getLogger(__name__)


class MedGeminiLLM(BaseLLM):
    """Vertex AI Med-Gemini with PubMed/PMC grounding support.
    
    This class wraps Google's Vertex AI Generative Models (Gemini 1.5 Pro or MedLM)
    with support for grounded retrieval from PubMed and PubMed Central.
    
    The 1M+ token context window allows for:
    - Including 5-10 full research papers directly in context
    - Reduced need for complex chunking strategies
    - Better long-form synthesis and reasoning
    
    PubMed grounding provides:
    - Real-time access to millions of medical research papers
    - Automatic citation extraction with DOIs
    - Higher accuracy for medical/clinical queries
    """
    
    def __init__(
        self,
        project_id: str,
        location: str = "us-central1",
        model_name: str = "gemini-1.5-pro",
        credentials_path: Optional[str] = None,
        grounding_threshold: float = 0.3,
    ):
        """Initialize the Med-Gemini LLM.
        
        Args:
            project_id: Google Cloud project ID
            location: Vertex AI region (e.g., us-central1)
            model_name: Model to use (gemini-1.5-pro, medlm-large, medlm-medium)
            credentials_path: Optional path to service account JSON
            grounding_threshold: Threshold for dynamic grounding retrieval (0.0-1.0)
        """
        self.project_id = project_id
        self.location = location
        self.model_name = model_name
        self.grounding_threshold = grounding_threshold
        
        # Set credentials if provided
        if credentials_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path
        
        # Lazy initialization of Vertex AI
        self._model = None
        self._grounding_tool = None
        self._initialized = False
    
    def _initialize(self) -> None:
        """Initialize Vertex AI and load the model."""
        if self._initialized:
            return
        
        try:
            import vertexai
            from vertexai.generative_models import GenerativeModel, Tool
            from vertexai.preview.generative_models import grounding
            
            # Initialize Vertex AI
            vertexai.init(project=self.project_id, location=self.location)
            
            # Load the model
            self._model = GenerativeModel(self.model_name)
            
            # Configure grounding tool for Google Search (includes PubMed)
            # Note: For healthcare, Google Search grounding includes PubMed/PMC results
            self._grounding_tool = Tool.from_google_search_retrieval(
                google_search_retrieval=grounding.GoogleSearchRetrieval(
                    dynamic_retrieval_config=grounding.DynamicRetrievalConfig(
                        mode=grounding.DynamicRetrievalConfig.Mode.MODE_DYNAMIC,
                        dynamic_threshold=self.grounding_threshold,
                    )
                )
            )
            
            self._initialized = True
            logger.info(
                f"Initialized Med-Gemini LLM: {self.model_name} "
                f"(project: {self.project_id}, location: {self.location})"
            )
            
        except ImportError as e:
            raise ImportError(
                "Vertex AI SDK not installed. Run: pip install google-cloud-aiplatform vertexai"
            ) from e
        except Exception as e:
            logger.error(f"Failed to initialize Vertex AI: {e}")
            raise
    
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
        self._initialize()
        
        from vertexai.generative_models import GenerationConfig
        
        # Build the full prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        # Configure generation
        generation_config = GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        
        try:
            response = await self._model.generate_content_async(
                full_prompt,
                generation_config=generation_config,
            )
            
            return LLMResponse(
                text=response.text,
                citations=[],
                grounding_metadata=None,
                usage=self._extract_usage(response),
                model=self.model_name,
                provider="vertex_ai",
            )
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise
    
    async def generate_with_grounding(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_grounding: bool = True,
        temperature: float = 0.3,
        max_tokens: int = 8192,
    ) -> LLMResponse:
        """Generate a response with PubMed/PMC grounding.
        
        When grounding is enabled, the model will:
        1. Search PubMed/PMC for relevant medical literature
        2. Include citations in the response
        3. Provide DOIs and source links
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt
            enable_grounding: Whether to enable PubMed grounding
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            LLMResponse with text and PubMed citations
        """
        self._initialize()
        
        from vertexai.generative_models import GenerationConfig
        
        # Add medical context to system prompt for better grounding
        medical_system = """You are a medical AI assistant with access to PubMed and PubMed Central research databases.
When answering medical questions:
1. Search for and cite relevant peer-reviewed research
2. Include DOIs and publication details for all citations
3. Distinguish between established medical consensus and emerging research
4. Note any limitations or conflicting evidence
5. Always recommend consulting healthcare professionals for medical decisions"""
        
        if system_prompt:
            full_system = f"{medical_system}\n\n{system_prompt}"
        else:
            full_system = medical_system
        
        full_prompt = f"{full_system}\n\n{prompt}"
        
        # Configure generation
        generation_config = GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        
        # Configure tools (grounding)
        tools = [self._grounding_tool] if enable_grounding else []
        
        try:
            response = await self._model.generate_content_async(
                full_prompt,
                generation_config=generation_config,
                tools=tools,
            )
            
            # Extract citations from grounding metadata
            citations = self._extract_citations(response)
            grounding_metadata = self._extract_grounding_metadata(response)
            
            return LLMResponse(
                text=response.text,
                citations=citations,
                grounding_metadata=grounding_metadata,
                usage=self._extract_usage(response),
                model=self.model_name,
                provider="vertex_ai",
            )
            
        except Exception as e:
            logger.error(f"Grounded generation failed: {e}")
            raise
    
    def _extract_citations(self, response: Any) -> list[Citation]:
        """Extract citations from grounding metadata.
        
        Args:
            response: Vertex AI response object
            
        Returns:
            List of Citation objects
        """
        citations = []
        
        try:
            # Access grounding metadata from the response
            if not hasattr(response, 'candidates') or not response.candidates:
                return citations
            
            candidate = response.candidates[0]
            
            # Check for grounding metadata
            if hasattr(candidate, 'grounding_metadata') and candidate.grounding_metadata:
                grounding_data = candidate.grounding_metadata
                
                # Extract grounding chunks (retrieved passages)
                if hasattr(grounding_data, 'grounding_chunks'):
                    for chunk in grounding_data.grounding_chunks:
                        if hasattr(chunk, 'web'):
                            web_data = chunk.web
                            
                            # Determine source type based on URL
                            url = getattr(web_data, 'uri', '')
                            source_type = self._classify_source(url)
                            
                            # Extract DOI if present
                            doi = self._extract_doi_from_url(url)
                            
                            citations.append(Citation(
                                title=getattr(web_data, 'title', 'Unknown'),
                                url=url,
                                doi=doi,
                                snippet="",
                                source_type=source_type,
                            ))
                
                # Extract grounding supports (specific passages that support claims)
                if hasattr(grounding_data, 'grounding_supports'):
                    for support in grounding_data.grounding_supports:
                        if hasattr(support, 'segment') and hasattr(support, 'grounding_chunk_indices'):
                            # Update snippets for existing citations
                            segment_text = getattr(support.segment, 'text', '')
                            for idx in support.grounding_chunk_indices:
                                if idx < len(citations):
                                    citations[idx].snippet = segment_text
                                    
        except Exception as e:
            logger.warning(f"Failed to extract citations: {e}")
        
        return citations
    
    def _extract_grounding_metadata(self, response: Any) -> Optional[dict]:
        """Extract raw grounding metadata for debugging.
        
        Args:
            response: Vertex AI response object
            
        Returns:
            Dictionary of grounding metadata
        """
        try:
            if not hasattr(response, 'candidates') or not response.candidates:
                return None
            
            candidate = response.candidates[0]
            
            if hasattr(candidate, 'grounding_metadata') and candidate.grounding_metadata:
                grounding_data = candidate.grounding_metadata
                
                return {
                    "search_queries": (
                        [q.text for q in grounding_data.web_search_queries]
                        if hasattr(grounding_data, 'web_search_queries')
                        else []
                    ),
                    "retrieval_queries": (
                        grounding_data.retrieval_queries
                        if hasattr(grounding_data, 'retrieval_queries')
                        else []
                    ),
                }
                
        except Exception as e:
            logger.warning(f"Failed to extract grounding metadata: {e}")
        
        return None
    
    def _extract_usage(self, response: Any) -> Optional[dict]:
        """Extract token usage from response.
        
        Args:
            response: Vertex AI response object
            
        Returns:
            Dictionary of usage info
        """
        try:
            if hasattr(response, 'usage_metadata'):
                usage = response.usage_metadata
                return {
                    "prompt_tokens": getattr(usage, 'prompt_token_count', 0),
                    "completion_tokens": getattr(usage, 'candidates_token_count', 0),
                    "total_tokens": getattr(usage, 'total_token_count', 0),
                }
        except Exception:
            pass
        
        return None
    
    def _classify_source(self, url: str) -> str:
        """Classify the source type based on URL.
        
        Args:
            url: Source URL
            
        Returns:
            Source type string
        """
        url_lower = url.lower()
        
        if 'pubmed.ncbi.nlm.nih.gov' in url_lower or 'ncbi.nlm.nih.gov/pubmed' in url_lower:
            return 'pubmed'
        elif 'ncbi.nlm.nih.gov/pmc' in url_lower or 'pmc.ncbi.nlm.nih.gov' in url_lower:
            return 'pmc'
        elif 'doi.org' in url_lower:
            return 'doi'
        elif any(domain in url_lower for domain in [
            'nature.com', 'sciencedirect.com', 'springer.com', 
            'wiley.com', 'jamanetwork.com', 'nejm.org', 'bmj.com',
            'thelancet.com', 'cell.com'
        ]):
            return 'journal'
        else:
            return 'web'
    
    def _extract_doi_from_url(self, url: str) -> Optional[str]:
        """Extract DOI from URL if present.
        
        Args:
            url: Source URL
            
        Returns:
            DOI string or None
        """
        import re
        
        # DOI pattern
        doi_pattern = r'10\.\d{4,}/[^\s]+'
        
        match = re.search(doi_pattern, url)
        if match:
            return match.group(0).rstrip('/')
        
        return None


class OpenAILLM(BaseLLM):
    """OpenAI LLM wrapper for compatibility with the base interface."""
    
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
    ):
        """Initialize OpenAI LLM.
        
        Args:
            api_key: OpenAI API key
            model: Model name (gpt-4o, gpt-4-turbo, etc.)
        """
        self.api_key = api_key
        self.model = model
        self._client = None
    
    def _get_client(self):
        """Get or create OpenAI client."""
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Generate a response using OpenAI."""
        client = self._get_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        return LLMResponse(
            text=response.choices[0].message.content,
            citations=[],
            grounding_metadata=None,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
            model=self.model,
            provider="openai",
        )
    
    async def generate_with_grounding(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_grounding: bool = True,
        temperature: float = 0.3,
        max_tokens: int = 8192,
    ) -> LLMResponse:
        """OpenAI doesn't have built-in grounding, so this is same as generate."""
        # OpenAI doesn't have native PubMed grounding
        # For grounding with OpenAI, you'd need to use the existing RAG pipeline
        logger.warning(
            "OpenAI doesn't support native grounding. "
            "Use the RAG pipeline for retrieval-augmented generation."
        )
        return await self.generate(prompt, system_prompt, temperature, max_tokens)

