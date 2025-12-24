"""Extract and convert tables from medical documents."""

import logging
import re
from dataclasses import dataclass
from typing import Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class ExtractedTable:
    """A table extracted from a document."""
    
    title: str
    headers: list[str]
    rows: list[list[str]]
    page_number: int
    source_file: str
    caption: Optional[str] = None
    
    def to_markdown(self) -> str:
        """Convert table to Markdown format."""
        if not self.headers:
            return ""
        
        lines = []
        
        # Add title/caption if available
        if self.title:
            lines.append(f"**{self.title}**")
            lines.append("")
        
        # Header row
        lines.append("| " + " | ".join(self.headers) + " |")
        
        # Separator
        lines.append("| " + " | ".join(["---"] * len(self.headers)) + " |")
        
        # Data rows
        for row in self.rows:
            # Pad row if necessary
            padded = row + [""] * (len(self.headers) - len(row))
            lines.append("| " + " | ".join(padded[:len(self.headers)]) + " |")
        
        return "\n".join(lines)
    
    def to_text_summary(self) -> str:
        """Convert table to a textual summary for embedding."""
        lines = []
        
        if self.title:
            lines.append(f"Table: {self.title}")
        
        if self.caption:
            lines.append(f"Description: {self.caption}")
        
        lines.append(f"Columns: {', '.join(self.headers)}")
        
        # Summarize the data
        if self.rows:
            lines.append(f"Contains {len(self.rows)} rows of data.")
            
            # Include first few rows as examples
            for i, row in enumerate(self.rows[:3]):
                row_desc = "; ".join(
                    f"{h}: {v}" for h, v in zip(self.headers, row) if v
                )
                lines.append(f"  Row {i + 1}: {row_desc}")
            
            if len(self.rows) > 3:
                lines.append(f"  ... and {len(self.rows) - 3} more rows")
        
        return "\n".join(lines)
    
    def to_json(self) -> list[dict]:
        """Convert table to list of dictionaries."""
        return [
            {h: v for h, v in zip(self.headers, row)}
            for row in self.rows
        ]


class TableExtractor:
    """Extract tables from PDF documents."""
    
    def __init__(self):
        """Initialize the table extractor."""
        pass
    
    def extract_tables(
        self,
        pdf_path: str,
        page_numbers: Optional[list[int]] = None,
    ) -> list[ExtractedTable]:
        """Extract all tables from a PDF.
        
        Args:
            pdf_path: Path to PDF file
            page_numbers: Optional list of specific pages to extract from
            
        Returns:
            List of ExtractedTable objects
        """
        doc = fitz.open(pdf_path)
        tables = []
        
        pages_to_check = page_numbers or range(len(doc))
        
        for page_idx in pages_to_check:
            if page_idx >= len(doc):
                continue
                
            page = doc[page_idx]
            page_tables = self._extract_tables_from_page(
                page, page_idx + 1, pdf_path
            )
            tables.extend(page_tables)
        
        doc.close()
        
        logger.info(f"Extracted {len(tables)} tables from {pdf_path}")
        return tables
    
    def _extract_tables_from_page(
        self,
        page: fitz.Page,
        page_number: int,
        source_file: str,
    ) -> list[ExtractedTable]:
        """Extract tables from a single page.
        
        Args:
            page: PyMuPDF page object
            page_number: Page number (1-indexed)
            source_file: Source file path
            
        Returns:
            List of ExtractedTable objects
        """
        tables = []
        
        # Try to find tables using PyMuPDF's table detection
        try:
            # Get tables using find_tables (available in newer PyMuPDF)
            found_tables = page.find_tables()
            
            for idx, table in enumerate(found_tables):
                extracted = table.extract()
                
                if not extracted or len(extracted) < 2:
                    continue
                
                # First row is typically headers
                headers = [str(cell).strip() for cell in extracted[0]]
                rows = [
                    [str(cell).strip() for cell in row]
                    for row in extracted[1:]
                ]
                
                # Try to find table caption
                title = self._find_table_title(page, idx + 1)
                
                tables.append(ExtractedTable(
                    title=title,
                    headers=headers,
                    rows=rows,
                    page_number=page_number,
                    source_file=source_file,
                ))
                
        except AttributeError:
            # Fall back to text-based table detection for older PyMuPDF
            tables = self._extract_tables_from_text(page, page_number, source_file)
        
        return tables
    
    def _find_table_title(self, page: fitz.Page, table_idx: int) -> str:
        """Try to find the title/caption for a table.
        
        Args:
            page: PyMuPDF page object
            table_idx: Table index on the page
            
        Returns:
            Table title or generic name
        """
        text = page.get_text()
        
        # Look for "Table X:" or "Table X." patterns
        pattern = rf"Table\s*{table_idx}[\s.:]+([^\n]+)"
        match = re.search(pattern, text, re.IGNORECASE)
        
        if match:
            return f"Table {table_idx}: {match.group(1).strip()}"
        
        return f"Table {table_idx}"
    
    def _extract_tables_from_text(
        self,
        page: fitz.Page,
        page_number: int,
        source_file: str,
    ) -> list[ExtractedTable]:
        """Fallback table extraction from text patterns.
        
        Args:
            page: PyMuPDF page object
            page_number: Page number
            source_file: Source file path
            
        Returns:
            List of ExtractedTable objects
        """
        # Basic heuristic: look for tab-separated or consistently spaced data
        text = page.get_text()
        tables = []
        
        # Find potential table regions (multiple lines with similar structure)
        lines = text.split("\n")
        table_lines = []
        current_table = []
        
        for line in lines:
            # Check if line looks like table data (contains tabs or multiple spaces)
            if "\t" in line or re.search(r"\s{2,}", line):
                current_table.append(line)
            else:
                if len(current_table) >= 3:  # Minimum table size
                    table_lines.append(current_table)
                current_table = []
        
        # Process detected tables
        for idx, table_text in enumerate(table_lines):
            parsed = self._parse_text_table(table_text)
            if parsed:
                headers, rows = parsed
                tables.append(ExtractedTable(
                    title=f"Table {idx + 1}",
                    headers=headers,
                    rows=rows,
                    page_number=page_number,
                    source_file=source_file,
                ))
        
        return tables
    
    def _parse_text_table(
        self,
        lines: list[str],
    ) -> Optional[tuple[list[str], list[list[str]]]]:
        """Parse a text-based table.
        
        Args:
            lines: List of text lines
            
        Returns:
            Tuple of (headers, rows) or None
        """
        if len(lines) < 2:
            return None
        
        # Split by tabs or multiple spaces
        def split_row(line: str) -> list[str]:
            if "\t" in line:
                return [cell.strip() for cell in line.split("\t")]
            else:
                return [cell.strip() for cell in re.split(r"\s{2,}", line)]
        
        rows = [split_row(line) for line in lines]
        
        # Filter out empty or inconsistent rows
        if not rows:
            return None
        
        # Use first row as headers
        headers = rows[0]
        data_rows = [r for r in rows[1:] if len(r) == len(headers)]
        
        if not data_rows:
            return None
        
        return headers, data_rows
    
    def tables_to_text(self, tables: list[ExtractedTable]) -> str:
        """Convert all tables to a single text document for embedding.
        
        Args:
            tables: List of ExtractedTable objects
            
        Returns:
            Combined text representation
        """
        sections = []
        
        for table in tables:
            sections.append(table.to_text_summary())
        
        return "\n\n---\n\n".join(sections)

