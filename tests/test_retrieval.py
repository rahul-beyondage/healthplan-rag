"""Tests for retrieval pipelines."""

import pytest
from unittest.mock import MagicMock, patch

from llama_index.core.schema import TextNode, NodeWithScore

from src.retrieval.hybrid_search import HybridSearch, HybridResult
from src.retrieval.reranker import CrossEncoderReranker, SimpleReranker


class TestHybridSearch:
    """Tests for hybrid search functionality."""
    
    @pytest.fixture
    def mock_vector_store(self):
        """Create a mock vector store."""
        store = MagicMock()
        store.query.return_value = [
            NodeWithScore(
                node=TextNode(text="Dense result 1", id_="d1"),
                score=0.9,
            ),
            NodeWithScore(
                node=TextNode(text="Dense result 2", id_="d2"),
                score=0.8,
            ),
        ]
        return store
    
    def test_bm25_index_building(self, mock_vector_store):
        """Test BM25 index construction."""
        hybrid = HybridSearch(mock_vector_store)
        
        nodes = [
            TextNode(text="medical treatment for hypertension", id_="1"),
            TextNode(text="blood pressure medication effects", id_="2"),
            TextNode(text="cardiovascular disease prevention", id_="3"),
        ]
        
        hybrid.build_bm25_index(nodes)
        
        assert hybrid._bm25 is not None
        assert len(hybrid._corpus_nodes) == 3
    
    def test_bm25_search(self, mock_vector_store):
        """Test BM25 keyword search."""
        hybrid = HybridSearch(mock_vector_store)
        
        nodes = [
            TextNode(text="hypertension treatment guidelines", id_="1"),
            TextNode(text="diabetes management protocol", id_="2"),
            TextNode(text="blood pressure control methods", id_="3"),
        ]
        
        hybrid.build_bm25_index(nodes)
        
        # Search for hypertension-related content
        results = hybrid._bm25_search("hypertension blood pressure", top_k=2)
        
        assert len(results) <= 2
        # Results should include documents with matching terms
    
    def test_reciprocal_rank_fusion(self, mock_vector_store):
        """Test RRF score combination."""
        hybrid = HybridSearch(mock_vector_store)
        
        dense_results = [
            NodeWithScore(node=TextNode(text="A", id_="1"), score=0.9),
            NodeWithScore(node=TextNode(text="B", id_="2"), score=0.8),
        ]
        
        sparse_results = [
            NodeWithScore(node=TextNode(text="B", id_="2"), score=5.0),  # Appears in both
            NodeWithScore(node=TextNode(text="C", id_="3"), score=4.0),
        ]
        
        combined = hybrid._reciprocal_rank_fusion(dense_results, sparse_results, top_k=3)
        
        assert len(combined) == 3
        
        # Document "B" should score highest (appears in both)
        ids = [r.node.node_id for r in combined]
        assert "2" in ids  # "B" should be in top results


class TestReranker:
    """Tests for reranking functionality."""
    
    def test_simple_reranker(self):
        """Test simple reranker without ML model."""
        reranker = SimpleReranker(top_k=3)
        
        results = [
            NodeWithScore(
                node=TextNode(text="vitamin D and blood pressure study", id_="1"),
                score=0.5,
            ),
            NodeWithScore(
                node=TextNode(text="unrelated medical content", id_="2"),
                score=0.8,
            ),
            NodeWithScore(
                node=TextNode(text="vitamin D supplementation effects on hypertension", id_="3"),
                score=0.6,
            ),
        ]
        
        reranked = reranker.rerank(
            query="vitamin D blood pressure",
            results=results,
            top_k=2,
        )
        
        assert len(reranked) == 2
        # Results with query term overlap should be boosted
    
    def test_hybrid_result_reranking(self):
        """Test reranking of HybridResult objects."""
        reranker = SimpleReranker(top_k=2)
        
        results = [
            HybridResult(
                node=TextNode(text="diabetes treatment", id_="1"),
                dense_score=0.7,
                sparse_score=2.0,
                combined_score=0.6,
            ),
            HybridResult(
                node=TextNode(text="diabetes medication side effects", id_="2"),
                dense_score=0.8,
                sparse_score=3.0,
                combined_score=0.7,
            ),
        ]
        
        reranked = reranker.rerank(
            query="diabetes medication",
            results=results,
        )
        
        assert len(reranked) == 2
        assert all(isinstance(r, NodeWithScore) for r in reranked)


class TestBiobankRAG:
    """Tests for biobank RAG functionality."""
    
    def test_sql_validation(self):
        """Test SQL query validation."""
        from src.retrieval.biobank_rag import BiobankRAG
        
        rag = BiobankRAG.__new__(BiobankRAG)  # Create without __init__
        rag.sql_store = MagicMock()
        
        # Valid queries
        assert rag.validate_sql("SELECT * FROM biobank_data")[0] == True
        assert rag.validate_sql("SELECT AVG(age) FROM biobank_data WHERE sex = 'M'")[0] == True
        
        # Invalid queries
        assert rag.validate_sql("DROP TABLE biobank_data")[0] == False
        assert rag.validate_sql("DELETE FROM biobank_data")[0] == False
        assert rag.validate_sql("INSERT INTO biobank_data VALUES (1,2,3)")[0] == False
        assert rag.validate_sql("UPDATE biobank_data SET age = 0")[0] == False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

