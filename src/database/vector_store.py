"""ChromaDB vector store abstraction with hybrid search support."""

import logging
from typing import Any, Optional
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.vector_stores.chroma import ChromaVectorStore as LlamaChromaStore

from src.config import settings

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """ChromaDB vector store with support for hybrid search."""

    def __init__(
        self,
        collection_name: str = "medical_papers",
        persist_directory: Optional[Path] = None,
    ):
        """Initialize ChromaDB vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory or settings.chroma_persist_dir
        
        # Ensure directory exists
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client with persistence
        self._client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        
        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        
        # LlamaIndex integration
        self._llama_store = LlamaChromaStore(chroma_collection=self._collection)
        self._storage_context = StorageContext.from_defaults(
            vector_store=self._llama_store
        )
        
        logger.info(
            f"Initialized ChromaDB collection '{collection_name}' "
            f"with {self._collection.count()} documents"
        )

    @property
    def collection(self):
        """Get the underlying ChromaDB collection."""
        return self._collection

    @property
    def storage_context(self) -> StorageContext:
        """Get LlamaIndex storage context."""
        return self._storage_context

    def add_nodes(
        self,
        nodes: list[TextNode],
        embeddings: Optional[list[list[float]]] = None,
    ) -> list[str]:
        """Add nodes to the vector store.
        
        Args:
            nodes: List of TextNode objects to add
            embeddings: Optional pre-computed embeddings
            
        Returns:
            List of node IDs
        """
        ids = []
        documents = []
        metadatas = []
        node_embeddings = []
        
        for i, node in enumerate(nodes):
            node_id = node.node_id or f"node_{i}"
            ids.append(node_id)
            documents.append(node.get_content())
            metadatas.append(node.metadata or {})
            
            if embeddings and i < len(embeddings):
                node_embeddings.append(embeddings[i])
            elif node.embedding:
                node_embeddings.append(node.embedding)
        
        # Add to ChromaDB
        add_kwargs: dict[str, Any] = {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
        }
        if node_embeddings:
            add_kwargs["embeddings"] = node_embeddings
            
        self._collection.add(**add_kwargs)
        
        logger.info(f"Added {len(ids)} nodes to collection '{self.collection_name}'")
        return ids

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: Optional[dict] = None,
        where_document: Optional[dict] = None,
    ) -> list[NodeWithScore]:
        """Query the vector store.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            where: Metadata filter conditions
            where_document: Document content filter conditions
            
        Returns:
            List of NodeWithScore objects
        """
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        
        if where:
            query_kwargs["where"] = where
        if where_document:
            query_kwargs["where_document"] = where_document
            
        results = self._collection.query(**query_kwargs)
        
        nodes_with_scores = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                # Convert distance to similarity score (cosine distance -> similarity)
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance  # Convert cosine distance to similarity
                
                node = TextNode(
                    text=results["documents"][0][i] if results["documents"] else "",
                    id_=doc_id,
                    metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                )
                nodes_with_scores.append(NodeWithScore(node=node, score=score))
        
        return nodes_with_scores

    def delete(self, ids: list[str]) -> None:
        """Delete nodes by ID.
        
        Args:
            ids: List of node IDs to delete
        """
        self._collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} nodes from collection '{self.collection_name}'")

    def clear(self) -> None:
        """Clear all documents from the collection."""
        # Get all IDs and delete them
        all_ids = self._collection.get()["ids"]
        if all_ids:
            self._collection.delete(ids=all_ids)
        logger.info(f"Cleared collection '{self.collection_name}'")

    def count(self) -> int:
        """Get the number of documents in the collection."""
        return self._collection.count()

    def get_by_ids(self, ids: list[str]) -> list[TextNode]:
        """Get nodes by their IDs.
        
        Args:
            ids: List of node IDs
            
        Returns:
            List of TextNode objects
        """
        results = self._collection.get(ids=ids, include=["documents", "metadatas"])
        
        nodes = []
        if results["ids"]:
            for i, doc_id in enumerate(results["ids"]):
                node = TextNode(
                    text=results["documents"][i] if results["documents"] else "",
                    id_=doc_id,
                    metadata=results["metadatas"][i] if results["metadatas"] else {},
                )
                nodes.append(node)
        
        return nodes

