"""Configuration management for the Healthcare RAG system."""

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider Selection
    llm_provider: Literal["openai", "vertex_ai"] = Field(
        default="openai", description="LLM provider to use (openai or vertex_ai)"
    )

    # OpenAI Configuration
    openai_api_key: str = Field(default="", description="OpenAI API key")

    # Google Vertex AI Configuration
    gcp_project_id: str = Field(
        default="", description="Google Cloud project ID for Vertex AI"
    )
    gcp_location: str = Field(
        default="us-central1", description="Google Cloud region for Vertex AI"
    )
    vertex_model: str = Field(
        default="gemini-1.5-pro", description="Vertex AI model (gemini-1.5-pro, medlm-large)"
    )
    gcp_credentials_path: Optional[str] = Field(
        default=None, description="Path to GCP service account JSON credentials"
    )

    # PubMed Grounding Configuration
    enable_pubmed_grounding: bool = Field(
        default=True, description="Enable PubMed/PMC grounding for research queries"
    )
    pubmed_max_results: int = Field(
        default=20, description="Maximum number of PubMed results to retrieve"
    )
    pubmed_grounding_threshold: float = Field(
        default=0.3, description="Dynamic retrieval threshold for PubMed grounding"
    )

    # Model Configuration
    llm_model: str = Field(default="gpt-4o", description="OpenAI LLM model to use")
    embedding_model: str = Field(
        default="text-embedding-3-large", description="Embedding model"
    )
    embedding_provider: Literal["openai", "vertex_ai"] = Field(
        default="openai", description="Embedding provider (openai or vertex_ai)"
    )

    # Database Paths
    chroma_persist_dir: Path = Field(
        default=Path("./data/chroma"), description="ChromaDB persistence directory"
    )
    parent_store_path: Path = Field(
        default=Path("./data/parent_store.db"), description="Parent document store path"
    )
    biobank_db_path: Path = Field(
        default=Path("./data/biobank.duckdb"), description="DuckDB database path"
    )

    # Data Directories
    papers_dir: Path = Field(
        default=Path("./data/papers"), description="Directory for PDF papers"
    )
    biobank_dir: Path = Field(
        default=Path("./data/biobank"), description="Directory for biobank CSV files"
    )

    # Chunking Settings (defaults for standard context, larger for 1M+ context models)
    child_chunk_size: int = Field(
        default=200, description="Size of child chunks in tokens (use 5000 for 1M context)"
    )
    parent_chunk_size: int = Field(
        default=2000, description="Size of parent chunks in tokens (use 50000 for 1M context)"
    )
    chunk_overlap: int = Field(default=50, description="Overlap between chunks")
    use_large_context_chunking: bool = Field(
        default=False, 
        description="Use larger chunks optimized for 1M+ token context windows"
    )
    large_context_child_chunk_size: int = Field(
        default=5000, description="Child chunk size for large context models"
    )
    large_context_parent_chunk_size: int = Field(
        default=50000, description="Parent chunk size for large context models"
    )

    # Retrieval Settings
    top_k_retrieval: int = Field(
        default=20, description="Number of results to retrieve before reranking"
    )
    top_k_rerank: int = Field(
        default=5, description="Number of results to return after reranking"
    )

    # API Settings
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    debug: bool = Field(default=False, description="Debug mode")

    # Reranker Settings
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3", description="Cross-encoder reranker model"
    )

    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.parent_store_path.parent.mkdir(parents=True, exist_ok=True)
        self.biobank_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self.biobank_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_vertex_ai(self) -> bool:
        """Check if using Vertex AI as the LLM provider."""
        return self.llm_provider == "vertex_ai"

    @property
    def effective_child_chunk_size(self) -> int:
        """Get the effective child chunk size based on context mode."""
        if self.use_large_context_chunking or self.is_vertex_ai:
            return self.large_context_child_chunk_size
        return self.child_chunk_size

    @property
    def effective_parent_chunk_size(self) -> int:
        """Get the effective parent chunk size based on context mode."""
        if self.use_large_context_chunking or self.is_vertex_ai:
            return self.large_context_parent_chunk_size
        return self.parent_chunk_size

    def get_active_llm_config(self) -> dict:
        """Get configuration for the active LLM provider."""
        if self.is_vertex_ai:
            return {
                "provider": "vertex_ai",
                "project_id": self.gcp_project_id,
                "location": self.gcp_location,
                "model": self.vertex_model,
                "credentials_path": self.gcp_credentials_path,
                "pubmed_grounding": self.enable_pubmed_grounding,
            }
        return {
            "provider": "openai",
            "api_key": self.openai_api_key,
            "model": self.llm_model,
        }


# Global settings instance
settings = Settings()

