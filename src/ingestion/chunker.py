"""Parent-child chunking strategy for medical documents."""

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from typing import Optional

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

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
    """
    
    def __init__(
        self,
        child_chunk_size: int = 200,
        parent_chunk_size: int = 2000,
        chunk_overlap: int = 50,
    ):
        """Initialize the chunker.
        
        Args:
            child_chunk_size: Size of child chunks in tokens
            parent_chunk_size: Size of parent chunks in tokens
            chunk_overlap: Overlap between chunks
        """
        self.child_chunk_size = child_chunk_size
        self.parent_chunk_size = parent_chunk_size
        self.chunk_overlap = chunk_overlap
        
        # LlamaIndex sentence splitter for child chunks
        self._child_splitter = SentenceSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=chunk_overlap,
        )
        
        # Larger splitter for parent chunks
        self._parent_splitter = SentenceSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=chunk_overlap // 2,  # Less overlap for parents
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

