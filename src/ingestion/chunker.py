"""Parent-child chunking strategy for medical documents."""

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from typing import Optional

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

from src.config import settings
from src.database.parent_store import ParentDocument
from src.ingestion.pdf_parser import ParsedDocument, ParsedSection

logger = logging.getLogger(__name__)


@dataclass
class ChunkPair:
    """A parent-child chunk pair."""
    
    parent: ParentDocument
    children: list[TextNode]


class ParentChildChunker:
    """Implements parent-document retrieval chunking strategy.
    
    Creates small "child" chunks for high-accuracy retrieval,
    linked to larger "parent" chunks that provide full context.
    
    For 1M+ context window models (Med-Gemini):
    - Can use much larger chunk sizes (5K-50K tokens)
    - Reduces the need for complex parent-child retrieval
    - Allows full document sections to be included in context
    
    Standard context models (GPT-4o 128K):
    - Uses smaller chunks (200-2000 tokens) for precise retrieval
    - Parent-child strategy ensures both precision and context
    """
    
    # Chunk size presets for different context windows
    CHUNK_PRESETS = {
        "standard": {  # For 128K context (GPT-4o)
            "child": 200,
            "parent": 2000,
            "overlap": 50,
        },
        "large_context": {  # For 1M+ context (Gemini 1.5 Pro / Med-Gemini)
            "child": 5000,
            "parent": 50000,
            "overlap": 500,
        },
        "full_document": {  # For very large documents, minimal chunking
            "child": 10000,
            "parent": 100000,
            "overlap": 1000,
        },
    }
    
    def __init__(
        self,
        child_chunk_size: Optional[int] = None,
        parent_chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        use_large_context: Optional[bool] = None,
    ):
        """Initialize the chunker.
        
        Args:
            child_chunk_size: Size of child chunks in tokens (overrides settings)
            parent_chunk_size: Size of parent chunks in tokens (overrides settings)
            chunk_overlap: Overlap between chunks
            use_large_context: Force large context mode (auto-detected from settings if None)
        """
        # Determine if we should use large context chunking
        if use_large_context is None:
            use_large_context = settings.use_large_context_chunking or settings.is_vertex_ai
        
        # Select appropriate chunk sizes
        if use_large_context:
            preset = self.CHUNK_PRESETS["large_context"]
            logger.info("Using large context chunking mode (optimized for 1M+ token context)")
        else:
            preset = self.CHUNK_PRESETS["standard"]
            logger.info("Using standard chunking mode (optimized for 128K token context)")
        
        # Allow explicit overrides, then settings, then preset defaults
        self.child_chunk_size = (
            child_chunk_size or 
            (settings.effective_child_chunk_size if use_large_context else settings.child_chunk_size) or
            preset["child"]
        )
        self.parent_chunk_size = (
            parent_chunk_size or 
            (settings.effective_parent_chunk_size if use_large_context else settings.parent_chunk_size) or
            preset["parent"]
        )
        self.chunk_overlap = chunk_overlap or preset["overlap"]
        
        self.use_large_context = use_large_context
        
        logger.info(
            f"Chunker initialized: child={self.child_chunk_size}, "
            f"parent={self.parent_chunk_size}, overlap={self.chunk_overlap}"
        )
        
        # LlamaIndex sentence splitter for child chunks
        self._child_splitter = SentenceSplitter(
            chunk_size=self.child_chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        
        # Larger splitter for parent chunks
        self._parent_splitter = SentenceSplitter(
            chunk_size=self.parent_chunk_size,
            chunk_overlap=self.chunk_overlap // 2,  # Less overlap for parents
        )
    
    @classmethod
    def for_large_context(cls) -> "ParentChildChunker":
        """Create a chunker optimized for 1M+ token context windows.
        
        Returns:
            ParentChildChunker with large context settings
        """
        preset = cls.CHUNK_PRESETS["large_context"]
        return cls(
            child_chunk_size=preset["child"],
            parent_chunk_size=preset["parent"],
            chunk_overlap=preset["overlap"],
            use_large_context=True,
        )
    
    @classmethod
    def for_standard_context(cls) -> "ParentChildChunker":
        """Create a chunker optimized for 128K token context windows.
        
        Returns:
            ParentChildChunker with standard context settings
        """
        preset = cls.CHUNK_PRESETS["standard"]
        return cls(
            child_chunk_size=preset["child"],
            parent_chunk_size=preset["parent"],
            chunk_overlap=preset["overlap"],
            use_large_context=False,
        )
    
    def chunk_document(self, document: ParsedDocument) -> list[ChunkPair]:
        """Chunk a parsed document into parent-child pairs.
        
        Args:
            document: Parsed PDF document
            
        Returns:
            List of ChunkPair objects
        """
        chunk_pairs = []
        
        for section in document.sections:
            # Skip very short sections or references
            if len(section.content) < 100 or section.section_type == "references":
                continue
            
            pairs = self._chunk_section(section, document)
            chunk_pairs.extend(pairs)
        
        logger.info(
            f"Created {len(chunk_pairs)} chunk pairs from '{document.title}'"
        )
        
        return chunk_pairs
    
    def _chunk_section(
        self,
        section: ParsedSection,
        document: ParsedDocument,
    ) -> list[ChunkPair]:
        """Chunk a single section into parent-child pairs.
        
        Args:
            section: Parsed section
            document: Parent document for metadata
            
        Returns:
            List of ChunkPair objects
        """
        pairs = []
        
        # Create parent chunks from section
        parent_texts = self._split_into_parents(section.content)
        
        for idx, parent_text in enumerate(parent_texts):
            # Generate unique parent ID
            parent_id = self._generate_id(
                document.source_file,
                section.title,
                idx,
            )
            
            # Create parent document
            parent = ParentDocument(
                id=parent_id,
                content=parent_text,
                source_file=document.source_file,
                section_title=section.title,
                page_numbers=json.dumps(section.page_numbers),
                doi=document.doi,
                paper_title=document.title,
                metadata=json.dumps({
                    "section_type": section.section_type,
                    "chunk_index": idx,
                }),
            )
            
            # Create child chunks from parent
            children = self._create_children(
                parent_text=parent_text,
                parent_id=parent_id,
                document=document,
                section=section,
            )
            
            if children:  # Only add if we have children
                pairs.append(ChunkPair(parent=parent, children=children))
        
        return pairs
    
    def _split_into_parents(self, text: str) -> list[str]:
        """Split text into parent-sized chunks.
        
        Args:
            text: Input text
            
        Returns:
            List of parent chunk texts
        """
        # Use LlamaIndex splitter
        nodes = self._parent_splitter.get_nodes_from_documents(
            [TextNode(text=text)]
        )
        return [node.get_content() for node in nodes]
    
    def _create_children(
        self,
        parent_text: str,
        parent_id: str,
        document: ParsedDocument,
        section: ParsedSection,
    ) -> list[TextNode]:
        """Create child chunks from a parent chunk.
        
        Args:
            parent_text: Parent chunk text
            parent_id: ID of parent chunk
            document: Source document
            section: Source section
            
        Returns:
            List of TextNode children
        """
        # Split parent into smaller children
        child_nodes = self._child_splitter.get_nodes_from_documents(
            [TextNode(text=parent_text)]
        )
        
        children = []
        for idx, node in enumerate(child_nodes):
            child_id = f"{parent_id}_child_{idx}"
            
            # Create child with metadata linking to parent
            child = TextNode(
                text=node.get_content(),
                id_=child_id,
                metadata={
                    "parent_id": parent_id,
                    "source_file": document.source_file,
                    "paper_title": document.title,
                    "section_title": section.title,
                    "section_type": section.section_type,
                    "doi": document.doi or "",
                    "page_numbers": section.page_numbers,
                    "child_index": idx,
                },
            )
            children.append(child)
        
        return children
    
    def _generate_id(
        self,
        source_file: str,
        section_title: str,
        chunk_index: int,
    ) -> str:
        """Generate a deterministic ID for a chunk.
        
        Args:
            source_file: Source file path
            section_title: Section title
            chunk_index: Index within section
            
        Returns:
            Unique ID string
        """
        content = f"{source_file}:{section_title}:{chunk_index}"
        hash_val = hashlib.sha256(content.encode()).hexdigest()[:12]
        return f"parent_{hash_val}"
    
    def chunk_documents(
        self,
        documents: list[ParsedDocument],
    ) -> tuple[list[ParentDocument], list[TextNode]]:
        """Chunk multiple documents and return all parents and children.
        
        Args:
            documents: List of parsed documents
            
        Returns:
            Tuple of (all_parents, all_children)
        """
        all_parents = []
        all_children = []
        
        for doc in documents:
            pairs = self.chunk_document(doc)
            for pair in pairs:
                all_parents.append(pair.parent)
                all_children.extend(pair.children)
        
        logger.info(
            f"Total: {len(all_parents)} parents, {len(all_children)} children "
            f"from {len(documents)} documents"
        )
        
        return all_parents, all_children
    
    def get_chunking_stats(self) -> dict:
        """Get statistics about the chunking configuration.
        
        Returns:
            Dictionary with chunking statistics
        """
        return {
            "mode": "large_context" if self.use_large_context else "standard",
            "child_chunk_size": self.child_chunk_size,
            "parent_chunk_size": self.parent_chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "estimated_chunks_per_100k_tokens": {
                "parents": max(1, 100000 // self.parent_chunk_size),
                "children": max(1, 100000 // self.child_chunk_size),
            },
            "max_context_utilization": {
                # How many parent chunks can fit in different context windows
                "128k_context": max(1, 128000 // self.parent_chunk_size),
                "1m_context": max(1, 1000000 // self.parent_chunk_size),
                "2m_context": max(1, 2000000 // self.parent_chunk_size),
            },
        }


class SimplifiedChunker:
    """Simplified chunker for 1M+ context models that don't need parent-child retrieval.
    
    With a 1M+ token context window, you can often include entire documents
    or very large sections without the complexity of parent-child chunking.
    
    This chunker creates large, semantically coherent chunks that can be
    directly included in the LLM context without needing parent lookups.
    """
    
    def __init__(
        self,
        chunk_size: int = 50000,
        chunk_overlap: int = 1000,
    ):
        """Initialize the simplified chunker.
        
        Args:
            chunk_size: Size of chunks in tokens
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self._splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    
    def chunk_document(self, document: ParsedDocument) -> list[TextNode]:
        """Chunk a document into large, self-contained chunks.
        
        Args:
            document: Parsed PDF document
            
        Returns:
            List of TextNode chunks
        """
        chunks = []
        
        for section in document.sections:
            if len(section.content) < 100 or section.section_type == "references":
                continue
            
            # Create chunks from section
            section_chunks = self._chunk_section(section, document)
            chunks.extend(section_chunks)
        
        logger.info(
            f"Created {len(chunks)} large chunks from '{document.title}' "
            f"(chunk_size={self.chunk_size})"
        )
        
        return chunks
    
    def _chunk_section(
        self,
        section: ParsedSection,
        document: ParsedDocument,
    ) -> list[TextNode]:
        """Chunk a single section.
        
        Args:
            section: Parsed section
            document: Parent document for metadata
            
        Returns:
            List of TextNode chunks
        """
        nodes = self._splitter.get_nodes_from_documents(
            [TextNode(text=section.content)]
        )
        
        chunks = []
        for idx, node in enumerate(nodes):
            chunk_id = self._generate_id(
                document.source_file,
                section.title,
                idx,
            )
            
            chunk = TextNode(
                text=node.get_content(),
                id_=chunk_id,
                metadata={
                    "source_file": document.source_file,
                    "paper_title": document.title,
                    "section_title": section.title,
                    "section_type": section.section_type,
                    "doi": document.doi or "",
                    "page_numbers": section.page_numbers,
                    "chunk_index": idx,
                    "chunk_size": self.chunk_size,
                },
            )
            chunks.append(chunk)
        
        return chunks
    
    def _generate_id(
        self,
        source_file: str,
        section_title: str,
        chunk_index: int,
    ) -> str:
        """Generate a deterministic ID for a chunk."""
        content = f"{source_file}:{section_title}:{chunk_index}"
        hash_val = hashlib.sha256(content.encode()).hexdigest()[:12]
        return f"chunk_{hash_val}"
    
    def chunk_documents(self, documents: list[ParsedDocument]) -> list[TextNode]:
        """Chunk multiple documents.
        
        Args:
            documents: List of parsed documents
            
        Returns:
            List of all TextNode chunks
        """
        all_chunks = []
        
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        
        logger.info(
            f"Total: {len(all_chunks)} chunks from {len(documents)} documents"
        )
        
        return all_chunks

