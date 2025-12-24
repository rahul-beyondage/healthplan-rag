"""Configuration management for the Healthcare RAG system."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI Configuration
    openai_api_key: str = Field(..., description="OpenAI API key")

    # Model Configuration
    llm_model: str = Field(default="gpt-4o", description="LLM model to use")
    embedding_model: str = Field(
        default="text-embedding-3-large", description="Embedding model"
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

    # Chunking Settings
    child_chunk_size: int = Field(
        default=200, description="Size of child chunks in tokens"
    )
    parent_chunk_size: int = Field(
        default=2000, description="Size of parent chunks in tokens"
    )
    chunk_overlap: int = Field(default=50, description="Overlap between chunks")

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


# Global settings instance
settings = Settings()

