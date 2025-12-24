"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


class TestHealthEndpoint:
    """Tests for health check endpoint."""
    
    def test_health_check(self):
        """Test health endpoint returns healthy status."""
        from src.api.main import app
        
        client = TestClient(app)
        response = client.get("/health")
        
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


class TestRootEndpoint:
    """Tests for root endpoint."""
    
    def test_root_returns_api_info(self):
        """Test root endpoint returns API information."""
        from src.api.main import app
        
        client = TestClient(app)
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "endpoints" in data


class TestQueryEndpoints:
    """Tests for query endpoints."""
    
    def test_query_validation(self):
        """Test query request validation."""
        from src.api.schemas import QueryRequest
        
        # Valid request
        request = QueryRequest(
            query="What is the average cholesterol level?",
            top_k=5,
        )
        assert request.query == "What is the average cholesterol level?"
        assert request.top_k == 5
        
        # Invalid: query too short
        with pytest.raises(Exception):
            QueryRequest(query="Hi", top_k=5)
        
        # Invalid: top_k out of range
        with pytest.raises(Exception):
            QueryRequest(query="Valid query here", top_k=100)


class TestHealthPlanEndpoints:
    """Tests for health plan endpoints."""
    
    def test_health_plan_request_validation(self):
        """Test health plan request validation."""
        from src.api.schemas import HealthPlanRequest
        
        # Valid request
        request = HealthPlanRequest(
            query="Based on my elevated blood pressure, what lifestyle changes should I consider?",
            patient_id="P001",
        )
        assert request.include_citations == True  # Default
        assert request.include_confidence == True  # Default
        
        # Valid request with options
        request = HealthPlanRequest(
            query="What does research say about Vitamin D and hypertension?",
            include_citations=False,
            include_confidence=False,
        )
        assert request.include_citations == False
        assert request.include_confidence == False


class TestSchemas:
    """Tests for Pydantic schemas."""
    
    def test_citation_schema(self):
        """Test Citation schema."""
        from src.api.schemas import Citation
        
        citation = Citation(
            source_number=1,
            paper_title="Effects of Vitamin D on Blood Pressure",
            doi="10.1234/example",
            page_numbers=[5, 6, 7],
        )
        
        assert citation.source_number == 1
        assert citation.data_source == "paper"  # Default
    
    def test_confidence_score_schema(self):
        """Test ConfidenceScore schema."""
        from src.api.schemas import ConfidenceScore
        
        score = ConfidenceScore(
            overall_score=0.85,
            evidence_score=0.9,
            citation_score=0.8,
            recommendation="high_confidence",
            flags=["Limited sources"],
        )
        
        assert score.overall_score == 0.85
        assert score.recommendation == "high_confidence"
    
    def test_health_plan_response_schema(self):
        """Test HealthPlanResponse schema."""
        from src.api.schemas import HealthPlanResponse, Citation, ConfidenceScore
        
        response = HealthPlanResponse(
            health_plan="Based on the research, you should...",
            citations=[
                Citation(source_number=1, paper_title="Test Paper"),
            ],
            confidence=ConfidenceScore(
                overall_score=0.8,
                evidence_score=0.85,
                citation_score=0.75,
                recommendation="high_confidence",
            ),
            warnings=["Consult a doctor"],
        )
        
        assert len(response.citations) == 1
        assert response.confidence.overall_score == 0.8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

