"""Parent document store using SQLite for development."""

import json
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ParentDocument:
    """A parent document containing full section content."""
    
    id: str
    content: str
    source_file: str
    section_title: Optional[str] = None
    page_numbers: Optional[str] = None  # JSON list of page numbers
    doi: Optional[str] = None
    paper_title: Optional[str] = None
    created_at: Optional[str] = None
    metadata: Optional[str] = None  # JSON metadata
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_row(cls, row: tuple) -> "ParentDocument":
        """Create from database row."""
        return cls(
            id=row[0],
            content=row[1],
            source_file=row[2],
            section_title=row[3],
            page_numbers=row[4],
            doi=row[5],
            paper_title=row[6],
            created_at=row[7],
            metadata=row[8],
        )
    
    def get_metadata(self) -> dict:
        """Parse and return metadata as dictionary."""
        if self.metadata:
            return json.loads(self.metadata)
        return {}
    
    def get_page_numbers(self) -> list[int]:
        """Parse and return page numbers as list."""
        if self.page_numbers:
            return json.loads(self.page_numbers)
        return []


class ParentDocumentStore:
    """SQLite-based store for parent documents."""
    
    def __init__(self, db_path: Optional[Path] = None):
        """Initialize the parent document store.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path or settings.parent_store_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._init_db()
        logger.info(f"Initialized ParentDocumentStore at {self.db_path}")
    
    @contextmanager
    def _get_connection(self):
        """Get a database connection context manager."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def _init_db(self) -> None:
        """Initialize the database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS parent_documents (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    section_title TEXT,
                    page_numbers TEXT,
                    doi TEXT,
                    paper_title TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    metadata TEXT
                )
            """)
            
            # Create indexes for common queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_source_file 
                ON parent_documents(source_file)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_doi 
                ON parent_documents(doi)
            """)
    
    def add(self, document: ParentDocument) -> str:
        """Add a parent document to the store.
        
        Args:
            document: ParentDocument to add
            
        Returns:
            Document ID
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO parent_documents 
                (id, content, source_file, section_title, page_numbers, 
                 doi, paper_title, created_at, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                document.id,
                document.content,
                document.source_file,
                document.section_title,
                document.page_numbers,
                document.doi,
                document.paper_title,
                document.created_at or datetime.utcnow().isoformat(),
                document.metadata,
            ))
        
        logger.debug(f"Added parent document: {document.id}")
        return document.id
    
    def add_many(self, documents: list[ParentDocument]) -> list[str]:
        """Add multiple parent documents.
        
        Args:
            documents: List of ParentDocument objects
            
        Returns:
            List of document IDs
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.executemany("""
                INSERT OR REPLACE INTO parent_documents 
                (id, content, source_file, section_title, page_numbers, 
                 doi, paper_title, created_at, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (
                    doc.id,
                    doc.content,
                    doc.source_file,
                    doc.section_title,
                    doc.page_numbers,
                    doc.doi,
                    doc.paper_title,
                    doc.created_at or datetime.utcnow().isoformat(),
                    doc.metadata,
                )
                for doc in documents
            ])
        
        logger.info(f"Added {len(documents)} parent documents")
        return [doc.id for doc in documents]
    
    def get(self, doc_id: str) -> Optional[ParentDocument]:
        """Get a parent document by ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            ParentDocument or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, content, source_file, section_title, page_numbers,
                       doi, paper_title, created_at, metadata
                FROM parent_documents WHERE id = ?
            """, (doc_id,))
            row = cursor.fetchone()
            
            if row:
                return ParentDocument.from_row(tuple(row))
        return None
    
    def get_many(self, doc_ids: list[str]) -> list[ParentDocument]:
        """Get multiple parent documents by IDs.
        
        Args:
            doc_ids: List of document IDs
            
        Returns:
            List of ParentDocument objects (in order of input IDs)
        """
        if not doc_ids:
            return []
            
        with self._get_connection() as conn:
            cursor = conn.cursor()
            placeholders = ",".join(["?" for _ in doc_ids])
            cursor.execute(f"""
                SELECT id, content, source_file, section_title, page_numbers,
                       doi, paper_title, created_at, metadata
                FROM parent_documents WHERE id IN ({placeholders})
            """, doc_ids)
            rows = cursor.fetchall()
            
            # Create lookup dict
            docs_map = {
                row[0]: ParentDocument.from_row(tuple(row))
                for row in rows
            }
            
            # Return in order of input IDs
            return [docs_map[doc_id] for doc_id in doc_ids if doc_id in docs_map]
    
    def get_by_source(self, source_file: str) -> list[ParentDocument]:
        """Get all parent documents from a source file.
        
        Args:
            source_file: Source file path
            
        Returns:
            List of ParentDocument objects
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, content, source_file, section_title, page_numbers,
                       doi, paper_title, created_at, metadata
                FROM parent_documents WHERE source_file = ?
                ORDER BY created_at
            """, (source_file,))
            rows = cursor.fetchall()
            
            return [ParentDocument.from_row(tuple(row)) for row in rows]
    
    def delete(self, doc_id: str) -> bool:
        """Delete a parent document.
        
        Args:
            doc_id: Document ID
            
        Returns:
            True if deleted, False if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM parent_documents WHERE id = ?", (doc_id,))
            return cursor.rowcount > 0
    
    def delete_by_source(self, source_file: str) -> int:
        """Delete all parent documents from a source file.
        
        Args:
            source_file: Source file path
            
        Returns:
            Number of documents deleted
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM parent_documents WHERE source_file = ?",
                (source_file,)
            )
            count = cursor.rowcount
        
        logger.info(f"Deleted {count} parent documents from {source_file}")
        return count
    
    def count(self) -> int:
        """Get total number of parent documents."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM parent_documents")
            return cursor.fetchone()[0]
    
    def clear(self) -> None:
        """Clear all documents from the store."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM parent_documents")
        
        logger.info("Cleared all parent documents")
    
    def list_sources(self) -> list[str]:
        """List all unique source files.
        
        Returns:
            List of source file paths
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT DISTINCT source_file FROM parent_documents ORDER BY source_file"
            )
            return [row[0] for row in cursor.fetchall()]

