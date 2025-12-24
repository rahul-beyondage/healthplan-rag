"""Cross-encoder reranking for improved retrieval accuracy."""

import logging
from typing import Optional, Union

from llama_index.core.schema import NodeWithScore, TextNode
from sentence_transformers import CrossEncoder

from src.config import settings
from src.retrieval.hybrid_search import HybridResult

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Rerank search results using a cross-encoder model.
    
    Cross-encoders are more accurate than bi-encoders for ranking
    because they can model the interaction between query and document.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        top_k: int = 5,
        batch_size: int = 32,
    ):
        """Initialize the reranker.
        
        Args:
            model_name: HuggingFace model name for cross-encoder
            top_k: Default number of results to return after reranking
            batch_size: Batch size for inference
        """
        self.model_name = model_name or settings.reranker_model
        self.top_k = top_k
        self.batch_size = batch_size
        
        # Load cross-encoder model
        logger.info(f"Loading reranker model: {self.model_name}")
        self._model = CrossEncoder(self.model_name)
        logger.info("Reranker model loaded")
    
    def rerank(
        self,
        query: str,
        results: Union[list[NodeWithScore], list[HybridResult]],
        top_k: Optional[int] = None,
    ) -> list[NodeWithScore]:
        """Rerank search results using cross-encoder.
        
        Args:
            query: Original query text
            results: List of search results to rerank
            top_k: Number of results to return (defaults to self.top_k)
            
        Returns:
            List of NodeWithScore sorted by reranker score
        """
        if not results:
            return []
        
        top_k = top_k or self.top_k
        
        # Extract nodes and texts
        nodes = []
        texts = []
        
        for result in results:
            if isinstance(result, HybridResult):
                nodes.append(result.node)
                texts.append(result.node.get_content())
            elif isinstance(result, NodeWithScore):
                nodes.append(result.node)
                texts.append(result.node.get_content())
            else:
                logger.warning(f"Unknown result type: {type(result)}")
                continue
        
        if not texts:
            return []
        
        # Create query-document pairs
        pairs = [[query, text] for text in texts]
        
        # Score with cross-encoder
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        
        # Create scored results
        scored_results = [
            NodeWithScore(node=node, score=float(score))
            for node, score in zip(nodes, scores)
        ]
        
        # Sort by score (descending)
        scored_results.sort(key=lambda x: x.score, reverse=True)
        
        logger.debug(
            f"Reranked {len(results)} results, returning top {top_k}"
        )
        
        return scored_results[:top_k]
    
    def rerank_with_metadata(
        self,
        query: str,
        results: Union[list[NodeWithScore], list[HybridResult]],
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """Rerank and return results with full metadata.
        
        Args:
            query: Original query text
            results: List of search results
            top_k: Number of results to return
            
        Returns:
            List of dicts with node, score, and metadata
        """
        reranked = self.rerank(query, results, top_k)
        
        return [
            {
                "content": result.node.get_content(),
                "score": result.score,
                "metadata": result.node.metadata,
                "node_id": result.node.node_id,
            }
            for result in reranked
        ]
    
    def score_single(self, query: str, document: str) -> float:
        """Score a single query-document pair.
        
        Args:
            query: Query text
            document: Document text
            
        Returns:
            Relevance score
        """
        score = self._model.predict([[query, document]])[0]
        return float(score)


class SimpleReranker:
    """A simple reranker that doesn't require a model.
    
    Uses basic heuristics for environments where cross-encoder
    models aren't available.
    """
    
    def __init__(self, top_k: int = 5):
        """Initialize simple reranker.
        
        Args:
            top_k: Default number of results to return
        """
        self.top_k = top_k
    
    def rerank(
        self,
        query: str,
        results: Union[list[NodeWithScore], list[HybridResult]],
        top_k: Optional[int] = None,
    ) -> list[NodeWithScore]:
        """Rerank using simple heuristics.
        
        Args:
            query: Original query text
            results: List of search results
            top_k: Number of results to return
            
        Returns:
            Reranked results
        """
        if not results:
            return []
        
        top_k = top_k or self.top_k
        query_terms = set(query.lower().split())
        
        scored = []
        for result in results:
            if isinstance(result, HybridResult):
                node = result.node
                base_score = result.combined_score
            else:
                node = result.node
                base_score = result.score
            
            # Calculate term overlap bonus
            content_terms = set(node.get_content().lower().split())
            overlap = len(query_terms & content_terms) / len(query_terms) if query_terms else 0
            
            # Boost score based on overlap
            final_score = base_score * (1 + overlap * 0.5)
            
            scored.append(NodeWithScore(node=node, score=final_score))
        
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]

