"""Hybrid search combining BM25 (sparse) and dense vector retrieval."""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
from llama_index.core.schema import TextNode, NodeWithScore

from src.database.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


@dataclass
class HybridResult:
    """Result from hybrid search."""
    
    node: TextNode
    dense_score: float
    sparse_score: float
    combined_score: float


class HybridSearch:
    """Combines BM25 keyword search with dense vector retrieval.
    
    Uses Reciprocal Rank Fusion (RRF) to combine results from both methods.
    """
    
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        alpha: float = 0.5,
        rrf_k: int = 60,
    ):
        """Initialize hybrid search.
        
        Args:
            vector_store: ChromaDB vector store for dense retrieval
            alpha: Weight for dense vs sparse (0=sparse only, 1=dense only)
            rrf_k: Reciprocal Rank Fusion constant
        """
        self.vector_store = vector_store
        self.alpha = alpha
        self.rrf_k = rrf_k
        
        # BM25 index (built lazily)
        self._bm25: Optional[BM25Okapi] = None
        self._corpus_nodes: list[TextNode] = []
        self._tokenized_corpus: list[list[str]] = []
    
    def build_bm25_index(self, nodes: list[TextNode]) -> None:
        """Build BM25 index from nodes.
        
        Args:
            nodes: List of TextNode objects to index
        """
        self._corpus_nodes = nodes
        self._tokenized_corpus = [
            self._tokenize(node.get_content())
            for node in nodes
        ]
        
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        
        logger.info(f"Built BM25 index with {len(nodes)} documents")
    
    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenization for BM25.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        # Simple whitespace tokenization with lowercasing
        # For production, consider using a medical tokenizer
        return text.lower().split()
    
    def search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 20,
        metadata_filter: Optional[dict] = None,
    ) -> list[HybridResult]:
        """Perform hybrid search.
        
        Args:
            query: Text query for BM25
            query_embedding: Vector embedding for dense search
            top_k: Number of results to return
            metadata_filter: Optional metadata filter for ChromaDB
            
        Returns:
            List of HybridResult sorted by combined score
        """
        # Get dense results from ChromaDB
        dense_results = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=top_k * 2,  # Get more to improve fusion
            where=metadata_filter,
        )
        
        # Get sparse results from BM25
        sparse_results = self._bm25_search(query, top_k * 2)
        
        # Combine using Reciprocal Rank Fusion
        combined = self._reciprocal_rank_fusion(
            dense_results, sparse_results, top_k
        )
        
        return combined
    
    def _bm25_search(
        self,
        query: str,
        top_k: int,
    ) -> list[NodeWithScore]:
        """Perform BM25 search.
        
        Args:
            query: Text query
            top_k: Number of results
            
        Returns:
            List of NodeWithScore objects
        """
        if self._bm25 is None or not self._corpus_nodes:
            logger.warning("BM25 index not built, returning empty results")
            return []
        
        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include non-zero scores
                results.append(NodeWithScore(
                    node=self._corpus_nodes[idx],
                    score=float(scores[idx]),
                ))
        
        return results
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: list[NodeWithScore],
        sparse_results: list[NodeWithScore],
        top_k: int,
    ) -> list[HybridResult]:
        """Combine results using Reciprocal Rank Fusion.
        
        RRF Score = sum(1 / (k + rank)) for each result list
        
        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse (BM25) retrieval
            top_k: Number of final results
            
        Returns:
            Combined and sorted results
        """
        # Build score dictionaries
        node_scores: dict[str, dict] = {}
        
        # Process dense results
        for rank, result in enumerate(dense_results):
            node_id = result.node.node_id or str(id(result.node))
            rrf_score = 1 / (self.rrf_k + rank + 1)
            
            if node_id not in node_scores:
                node_scores[node_id] = {
                    "node": result.node,
                    "dense_score": result.score,
                    "sparse_score": 0.0,
                    "dense_rrf": 0.0,
                    "sparse_rrf": 0.0,
                }
            
            node_scores[node_id]["dense_rrf"] = rrf_score
            node_scores[node_id]["dense_score"] = result.score
        
        # Process sparse results
        for rank, result in enumerate(sparse_results):
            node_id = result.node.node_id or str(id(result.node))
            rrf_score = 1 / (self.rrf_k + rank + 1)
            
            if node_id not in node_scores:
                node_scores[node_id] = {
                    "node": result.node,
                    "dense_score": 0.0,
                    "sparse_score": result.score,
                    "dense_rrf": 0.0,
                    "sparse_rrf": 0.0,
                }
            
            node_scores[node_id]["sparse_rrf"] = rrf_score
            node_scores[node_id]["sparse_score"] = result.score
        
        # Calculate combined scores
        hybrid_results = []
        for node_id, data in node_scores.items():
            # Weighted combination of RRF scores
            combined = (
                self.alpha * data["dense_rrf"] +
                (1 - self.alpha) * data["sparse_rrf"]
            )
            
            hybrid_results.append(HybridResult(
                node=data["node"],
                dense_score=data["dense_score"],
                sparse_score=data["sparse_score"],
                combined_score=combined,
            ))
        
        # Sort by combined score
        hybrid_results.sort(key=lambda x: x.combined_score, reverse=True)
        
        return hybrid_results[:top_k]
    
    def search_dense_only(
        self,
        query_embedding: list[float],
        top_k: int = 20,
        metadata_filter: Optional[dict] = None,
    ) -> list[NodeWithScore]:
        """Perform dense-only search.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results
            metadata_filter: Optional metadata filter
            
        Returns:
            List of NodeWithScore
        """
        return self.vector_store.query(
            query_embedding=query_embedding,
            top_k=top_k,
            where=metadata_filter,
        )
    
    def search_sparse_only(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[NodeWithScore]:
        """Perform sparse-only (BM25) search.
        
        Args:
            query: Text query
            top_k: Number of results
            
        Returns:
            List of NodeWithScore
        """
        return self._bm25_search(query, top_k)

