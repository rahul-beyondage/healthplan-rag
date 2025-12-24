"""Unstructured RAG pipeline for medical research papers."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding

from src.config import settings
from src.database.parent_store import ParentDocument, ParentDocumentStore
from src.database.vector_store import ChromaVectorStore
from src.ingestion.chunker import ParentChildChunker
from src.ingestion.pdf_parser import PDFParser, ParsedDocument
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result from paper retrieval."""
    
    parent_content: str
    child_content: str
    paper_title: str
    section_title: str
    doi: Optional[str]
    page_numbers: list[int]
    relevance_score: float
    source_file: str


class PaperRAG:
    """RAG pipeline for medical research papers.
    
    Implements Parent-Document Retrieval with hybrid search:
    1. Small child chunks for precise retrieval
    2. Parent sections for full context
    3. Hybrid search (BM25 + Dense) for comprehensive coverage
    4. Cross-encoder reranking for accuracy
    """
    
    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        parent_store: Optional[ParentDocumentStore] = None,
        embedding_model: Optional[OpenAIEmbedding] = None,
    ):
        """Initialize the Paper RAG pipeline.
        
        Args:
            vector_store: ChromaDB vector store for child chunks
            parent_store: SQLite store for parent documents
            embedding_model: OpenAI embedding model
        """
        # Initialize stores
        self.vector_store = vector_store or ChromaVectorStore(
            collection_name="medical_papers"
        )
        self.parent_store = parent_store or ParentDocumentStore()
        
        # Initialize embedding model
        self.embedding_model = embedding_model or OpenAIEmbedding(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
        
        # Initialize components
        self.pdf_parser = PDFParser()
        self.chunker = ParentChildChunker(
            child_chunk_size=settings.child_chunk_size,
            parent_chunk_size=settings.parent_chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        
        # Hybrid search (will build BM25 index lazily)
        self.hybrid_search = HybridSearch(
            vector_store=self.vector_store,
            alpha=0.5,  # Equal weight to dense and sparse
        )
        
        # Reranker
        self.reranker = CrossEncoderReranker(
            top_k=settings.top_k_rerank,
        )
        
        self._bm25_built = False
    
    def ingest_pdf(self, pdf_path: Path) -> int:
        """Ingest a single PDF document.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Number of chunks created
        """
        logger.info(f"Ingesting PDF: {pdf_path}")
        
        # Parse PDF
        parsed_doc = self.pdf_parser.parse(pdf_path)
        
        return self._ingest_parsed_document(parsed_doc)
    
    def ingest_pdfs(self, pdf_paths: list[Path]) -> int:
        """Ingest multiple PDF documents.
        
        Args:
            pdf_paths: List of PDF file paths
            
        Returns:
            Total number of chunks created
        """
        total_chunks = 0
        
        for path in pdf_paths:
            try:
                chunks = self.ingest_pdf(path)
                total_chunks += chunks
            except Exception as e:
                logger.error(f"Failed to ingest {path}: {e}")
        
        # Rebuild BM25 index after batch ingestion
        self._build_bm25_index()
        
        return total_chunks
    
    def _ingest_parsed_document(self, document: ParsedDocument) -> int:
        """Ingest a parsed document.
        
        Args:
            document: Parsed PDF document
            
        Returns:
            Number of chunks created
        """
        # Create parent-child chunks
        parents, children = self.chunker.chunk_documents([document])
        
        if not children:
            logger.warning(f"No chunks created for {document.title}")
            return 0
        
        # Generate embeddings for children
        child_texts = [c.get_content() for c in children]
        embeddings = self.embedding_model.get_text_embedding_batch(
            child_texts,
            show_progress=True,
        )
        
        # Store parents
        self.parent_store.add_many(parents)
        
        # Store children with embeddings
        for child, embedding in zip(children, embeddings):
            child.embedding = embedding
        
        self.vector_store.add_nodes(children, embeddings)
        
        # Mark BM25 as needing rebuild
        self._bm25_built = False
        
        logger.info(
            f"Ingested '{document.title}': {len(parents)} parents, "
            f"{len(children)} children"
        )
        
        return len(children)
    
    def _build_bm25_index(self) -> None:
        """Build BM25 index from all stored children."""
        # Get all children from vector store
        # Note: In production, you'd want to paginate this
        all_results = self.vector_store.collection.get(
            include=["documents", "metadatas"]
        )
        
        if not all_results["ids"]:
            logger.warning("No documents in vector store for BM25 index")
            return
        
        nodes = []
        for i, doc_id in enumerate(all_results["ids"]):
            node = TextNode(
                text=all_results["documents"][i],
                id_=doc_id,
                metadata=all_results["metadatas"][i] or {},
            )
            nodes.append(node)
        
        self.hybrid_search.build_bm25_index(nodes)
        self._bm25_built = True
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[dict] = None,
        use_reranking: bool = True,
    ) -> list[RetrievalResult]:
        """Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            top_k: Number of results to return
            metadata_filter: Optional metadata filter
            use_reranking: Whether to use cross-encoder reranking
            
        Returns:
            List of RetrievalResult objects
        """
        # Ensure BM25 index is built
        if not self._bm25_built:
            self._build_bm25_index()
        
        # Generate query embedding
        query_embedding = self.embedding_model.get_text_embedding(query)
        
        # Perform hybrid search
        hybrid_results = self.hybrid_search.search(
            query=query,
            query_embedding=query_embedding,
            top_k=settings.top_k_retrieval,
            metadata_filter=metadata_filter,
        )
        
        if not hybrid_results:
            logger.warning(f"No results for query: {query[:50]}...")
            return []
        
        # Rerank if enabled
        if use_reranking:
            reranked = self.reranker.rerank(
                query=query,
                results=hybrid_results,
                top_k=top_k,
            )
        else:
            # Convert hybrid results to NodeWithScore
            reranked = [
                NodeWithScore(node=r.node, score=r.combined_score)
                for r in hybrid_results[:top_k]
            ]
        
        # Fetch parent documents
        results = []
        for node_score in reranked:
            parent_id = node_score.node.metadata.get("parent_id")
            
            if parent_id:
                parent = self.parent_store.get(parent_id)
                if parent:
                    results.append(RetrievalResult(
                        parent_content=parent.content,
                        child_content=node_score.node.get_content(),
                        paper_title=parent.paper_title or "",
                        section_title=parent.section_title or "",
                        doi=parent.doi,
                        page_numbers=parent.get_page_numbers(),
                        relevance_score=node_score.score,
                        source_file=parent.source_file,
                    ))
            else:
                # Fallback if no parent
                results.append(RetrievalResult(
                    parent_content=node_score.node.get_content(),
                    child_content=node_score.node.get_content(),
                    paper_title=node_score.node.metadata.get("paper_title", ""),
                    section_title=node_score.node.metadata.get("section_title", ""),
                    doi=node_score.node.metadata.get("doi"),
                    page_numbers=node_score.node.metadata.get("page_numbers", []),
                    relevance_score=node_score.score,
                    source_file=node_score.node.metadata.get("source_file", ""),
                ))
        
        logger.info(f"Retrieved {len(results)} results for query: {query[:50]}...")
        return results
    
    def retrieve_for_context(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[dict] = None,
    ) -> tuple[str, list[dict]]:
        """Retrieve and format context for LLM.
        
        Args:
            query: Search query
            top_k: Number of results
            metadata_filter: Optional metadata filter
            
        Returns:
            Tuple of (formatted_context, source_citations)
        """
        results = self.retrieve(query, top_k, metadata_filter)
        
        if not results:
            return "", []
        
        # Format context
        context_parts = []
        citations = []
        
        for i, result in enumerate(results, 1):
            context_parts.append(f"[Source {i}] {result.parent_content}")
            
            citations.append({
                "source_number": i,
                "paper_title": result.paper_title,
                "section": result.section_title,
                "doi": result.doi,
                "pages": result.page_numbers,
                "relevance_score": result.relevance_score,
            })
        
        context = "\n\n---\n\n".join(context_parts)
        
        return context, citations
    
    def get_stats(self) -> dict:
        """Get pipeline statistics.
        
        Returns:
            Dictionary with pipeline stats
        """
        return {
            "total_children": self.vector_store.count(),
            "total_parents": self.parent_store.count(),
            "sources": self.parent_store.list_sources(),
            "bm25_index_built": self._bm25_built,
        }

