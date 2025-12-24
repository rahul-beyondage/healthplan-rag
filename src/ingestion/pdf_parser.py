"""PDF parsing with layout-aware extraction using Docling or PyMuPDF."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class ParsedSection:
    """A section extracted from a PDF."""
    
    title: str
    content: str
    page_numbers: list[int]
    section_type: str = "text"  # text, table, abstract, references
    metadata: dict = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """A fully parsed PDF document."""
    
    title: str
    source_file: str
    sections: list[ParsedSection]
    doi: Optional[str] = None
    authors: Optional[list[str]] = None
    abstract: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    
    @property
    def full_text(self) -> str:
        """Get the full document text."""
        return "\n\n".join(s.content for s in self.sections)
    
    @property
    def total_pages(self) -> int:
        """Get total number of pages."""
        if not self.sections:
            return 0
        all_pages = set()
        for section in self.sections:
            all_pages.update(section.page_numbers)
        return len(all_pages)


class PDFParser:
    """Layout-aware PDF parser for medical documents."""
    
    # Common medical paper section headers
    SECTION_PATTERNS = [
        r"^(?:ABSTRACT|Abstract)",
        r"^(?:INTRODUCTION|Introduction|1\.\s*Introduction)",
        r"^(?:METHODS?|Methods?|MATERIALS?\s+AND\s+METHODS?|2\.\s*Methods?)",
        r"^(?:RESULTS?|Results?|3\.\s*Results?)",
        r"^(?:DISCUSSION|Discussion|4\.\s*Discussion)",
        r"^(?:CONCLUSION|Conclusion|CONCLUSIONS?|5\.\s*Conclusion)",
        r"^(?:REFERENCES?|References?|BIBLIOGRAPHY|Bibliography)",
        r"^(?:ACKNOWLEDGEMENTS?|Acknowledgements?)",
        r"^(?:APPENDIX|Appendix|SUPPLEMENTARY|Supplementary)",
        r"^\d+\.\d*\s+[A-Z]",  # Numbered sections like "2.1 Methods"
    ]
    
    def __init__(self):
        """Initialize the PDF parser."""
        self._section_regex = re.compile(
            "|".join(self.SECTION_PATTERNS),
            re.MULTILINE
        )
    
    def parse(self, pdf_path: Path) -> ParsedDocument:
        """Parse a PDF file into structured sections.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            ParsedDocument with extracted sections
        """
        logger.info(f"Parsing PDF: {pdf_path}")
        
        doc = fitz.open(str(pdf_path))
        
        # Extract document metadata
        metadata = doc.metadata or {}
        title = metadata.get("title", "") or self._extract_title(doc)
        
        # Extract all pages' text with page tracking
        pages_text = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            pages_text.append((page_num + 1, text))
        
        # Combine into full text for section detection
        full_text = "\n".join(text for _, text in pages_text)
        
        # Extract DOI
        doi = self._extract_doi(full_text)
        
        # Extract abstract
        abstract = self._extract_abstract(full_text)
        
        # Split into sections
        sections = self._split_into_sections(pages_text)
        
        doc.close()
        
        parsed = ParsedDocument(
            title=title,
            source_file=str(pdf_path),
            sections=sections,
            doi=doi,
            abstract=abstract,
            metadata=metadata,
        )
        
        logger.info(
            f"Parsed '{title}': {len(sections)} sections, "
            f"{parsed.total_pages} pages"
        )
        
        return parsed
    
    def _extract_title(self, doc: fitz.Document) -> str:
        """Extract title from the first page."""
        if len(doc) == 0:
            return "Unknown Title"
        
        first_page = doc[0]
        blocks = first_page.get_text("dict")["blocks"]
        
        # Find the largest text on the first page (likely the title)
        largest_text = ""
        largest_size = 0
        
        for block in blocks:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    if span["size"] > largest_size:
                        largest_size = span["size"]
                        largest_text = span["text"]
        
        return largest_text.strip() or "Unknown Title"
    
    def _extract_doi(self, text: str) -> Optional[str]:
        """Extract DOI from document text."""
        doi_pattern = r"(?:doi[:\s]*|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,}/[^\s]+)"
        match = re.search(doi_pattern, text, re.IGNORECASE)
        if match:
            doi = match.group(1).rstrip(".,;")
            return doi
        return None
    
    def _extract_abstract(self, text: str) -> Optional[str]:
        """Extract abstract section from document."""
        # Look for text between "Abstract" and next section
        abstract_pattern = r"(?:ABSTRACT|Abstract)\s*\n(.*?)(?=\n(?:INTRODUCTION|Introduction|1\.\s*Introduction|KEYWORDS|Keywords))"
        match = re.search(abstract_pattern, text, re.DOTALL)
        if match:
            abstract = match.group(1).strip()
            # Clean up whitespace
            abstract = re.sub(r"\s+", " ", abstract)
            return abstract
        return None
    
    def _split_into_sections(
        self,
        pages_text: list[tuple[int, str]],
    ) -> list[ParsedSection]:
        """Split document into logical sections.
        
        Args:
            pages_text: List of (page_number, text) tuples
            
        Returns:
            List of ParsedSection objects
        """
        sections = []
        current_section = None
        current_content = []
        current_pages = []
        
        for page_num, page_text in pages_text:
            lines = page_text.split("\n")
            
            for line in lines:
                line_stripped = line.strip()
                
                # Check if this line is a section header
                if self._is_section_header(line_stripped):
                    # Save previous section
                    if current_section and current_content:
                        sections.append(ParsedSection(
                            title=current_section,
                            content="\n".join(current_content),
                            page_numbers=list(set(current_pages)),
                            section_type=self._get_section_type(current_section),
                        ))
                    
                    # Start new section
                    current_section = line_stripped
                    current_content = []
                    current_pages = [page_num]
                else:
                    # Add to current section
                    if line_stripped:
                        current_content.append(line_stripped)
                        if page_num not in current_pages:
                            current_pages.append(page_num)
        
        # Save last section
        if current_section and current_content:
            sections.append(ParsedSection(
                title=current_section,
                content="\n".join(current_content),
                page_numbers=list(set(current_pages)),
                section_type=self._get_section_type(current_section),
            ))
        
        # If no sections found, create a single section
        if not sections:
            all_text = "\n".join(text for _, text in pages_text)
            all_pages = [p for p, _ in pages_text]
            sections.append(ParsedSection(
                title="Full Document",
                content=all_text,
                page_numbers=all_pages,
                section_type="text",
            ))
        
        return sections
    
    def _is_section_header(self, line: str) -> bool:
        """Check if a line is a section header."""
        if not line or len(line) > 100:  # Headers are typically short
            return False
        return bool(self._section_regex.match(line))
    
    def _get_section_type(self, title: str) -> str:
        """Determine section type from title."""
        title_lower = title.lower()
        
        if "abstract" in title_lower:
            return "abstract"
        elif "reference" in title_lower or "bibliography" in title_lower:
            return "references"
        elif "table" in title_lower:
            return "table"
        elif "figure" in title_lower:
            return "figure"
        elif "appendix" in title_lower or "supplement" in title_lower:
            return "appendix"
        else:
            return "text"
    
    def parse_multiple(self, pdf_paths: list[Path]) -> list[ParsedDocument]:
        """Parse multiple PDF files.
        
        Args:
            pdf_paths: List of PDF file paths
            
        Returns:
            List of ParsedDocument objects
        """
        documents = []
        for path in pdf_paths:
            try:
                doc = self.parse(path)
                documents.append(doc)
            except Exception as e:
                logger.error(f"Failed to parse {path}: {e}")
        
        return documents

