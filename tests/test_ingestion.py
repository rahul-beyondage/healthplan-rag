"""Tests for document ingestion pipeline."""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingestion.pdf_parser import PDFParser, ParsedDocument, ParsedSection
from src.ingestion.chunker import ParentChildChunker


class TestPDFParser:
    """Tests for PDF parsing."""
    
    def test_extract_doi(self):
        """Test DOI extraction from text."""
        parser = PDFParser()
        
        # Standard DOI format
        text = "This paper is available at doi: 10.1234/example.2023"
        doi = parser._extract_doi(text)
        assert doi == "10.1234/example.2023"
        
        # URL format
        text = "https://doi.org/10.1234/example.2023"
        doi = parser._extract_doi(text)
        assert doi == "10.1234/example.2023"
        
        # No DOI
        text = "This paper has no DOI"
        doi = parser._extract_doi(text)
        assert doi is None
    
    def test_is_section_header(self):
        """Test section header detection."""
        parser = PDFParser()
        
        assert parser._is_section_header("ABSTRACT")
        assert parser._is_section_header("Introduction")
        assert parser._is_section_header("1. Introduction")
        assert parser._is_section_header("METHODS")
        assert parser._is_section_header("2. Methods")
        assert parser._is_section_header("RESULTS")
        assert parser._is_section_header("DISCUSSION")
        assert parser._is_section_header("REFERENCES")
        
        # Should not match
        assert not parser._is_section_header("The results show that...")
        assert not parser._is_section_header("")
        assert not parser._is_section_header("A" * 150)  # Too long
    
    def test_get_section_type(self):
        """Test section type classification."""
        parser = PDFParser()
        
        assert parser._get_section_type("Abstract") == "abstract"
        assert parser._get_section_type("References") == "references"
        assert parser._get_section_type("Table 1") == "table"
        assert parser._get_section_type("Methods") == "text"


class TestParentChildChunker:
    """Tests for parent-child chunking."""
    
    def test_chunk_document(self):
        """Test basic document chunking."""
        chunker = ParentChildChunker(
            child_chunk_size=50,
            parent_chunk_size=200,
            chunk_overlap=10,
        )
        
        # Create mock document
        section = ParsedSection(
            title="Methods",
            content="This is a test section with enough content to be chunked. " * 20,
            page_numbers=[1, 2],
            section_type="text",
        )
        
        document = ParsedDocument(
            title="Test Paper",
            source_file="/path/to/test.pdf",
            sections=[section],
            doi="10.1234/test",
        )
        
        pairs = chunker.chunk_document(document)
        
        assert len(pairs) > 0
        
        # Check that children reference parents
        for pair in pairs:
            assert pair.parent.id is not None
            for child in pair.children:
                assert child.metadata.get("parent_id") == pair.parent.id
    
    def test_generate_id_deterministic(self):
        """Test that ID generation is deterministic."""
        chunker = ParentChildChunker()
        
        id1 = chunker._generate_id("file.pdf", "Methods", 0)
        id2 = chunker._generate_id("file.pdf", "Methods", 0)
        id3 = chunker._generate_id("file.pdf", "Methods", 1)
        
        assert id1 == id2  # Same inputs -> same ID
        assert id1 != id3  # Different chunk index -> different ID


class TestIntegration:
    """Integration tests for ingestion pipeline."""
    
    @pytest.fixture
    def sample_parsed_doc(self):
        """Create a sample parsed document."""
        return ParsedDocument(
            title="Sample Medical Paper",
            source_file="/path/to/sample.pdf",
            sections=[
                ParsedSection(
                    title="Abstract",
                    content="This study examines the effect of Vitamin D on blood pressure.",
                    page_numbers=[1],
                    section_type="abstract",
                ),
                ParsedSection(
                    title="Methods",
                    content="We conducted a randomized controlled trial with 500 participants. " * 10,
                    page_numbers=[2, 3],
                    section_type="text",
                ),
                ParsedSection(
                    title="Results",
                    content="Patients receiving Vitamin D showed a 10% reduction in systolic BP. " * 10,
                    page_numbers=[4, 5],
                    section_type="text",
                ),
            ],
            doi="10.1234/example",
            abstract="This study examines the effect of Vitamin D on blood pressure.",
        )
    
    def test_full_chunking_pipeline(self, sample_parsed_doc):
        """Test complete chunking of a document."""
        chunker = ParentChildChunker(
            child_chunk_size=100,
            parent_chunk_size=500,
        )
        
        pairs = chunker.chunk_document(sample_parsed_doc)
        
        # Should have chunks from Methods and Results (Abstract too short)
        assert len(pairs) > 0
        
        # Check metadata propagation
        for pair in pairs:
            assert pair.parent.paper_title == "Sample Medical Paper"
            assert pair.parent.doi == "10.1234/example"
            
            for child in pair.children:
                assert child.metadata["paper_title"] == "Sample Medical Paper"
                assert child.metadata["doi"] == "10.1234/example"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

