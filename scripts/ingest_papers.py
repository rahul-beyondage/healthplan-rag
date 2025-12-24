#!/usr/bin/env python3
"""Batch ingestion script for PDF papers."""

import argparse
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.retrieval.paper_rag import PaperRAG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Ingest PDF papers into the Healthcare RAG system"
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="PDF files or directories to ingest (defaults to data/papers/)",
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Recursively search directories for PDFs",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing data before ingestion",
    )
    
    args = parser.parse_args()
    
    # Ensure directories exist
    settings.ensure_directories()
    
    # Collect PDF paths
    pdf_paths = []
    
    paths = args.paths or [str(settings.papers_dir)]
    
    for path_str in paths:
        path = Path(path_str)
        
        if path.is_file() and path.suffix.lower() == ".pdf":
            pdf_paths.append(path)
        elif path.is_dir():
            pattern = "**/*.pdf" if args.recursive else "*.pdf"
            pdf_paths.extend(path.glob(pattern))
        else:
            logger.warning(f"Skipping invalid path: {path_str}")
    
    if not pdf_paths:
        logger.error("No PDF files found to ingest")
        sys.exit(1)
    
    logger.info(f"Found {len(pdf_paths)} PDF files to ingest")
    
    # Initialize RAG
    paper_rag = PaperRAG()
    
    # Clear if requested
    if args.clear:
        logger.info("Clearing existing data...")
        paper_rag.vector_store.clear()
        paper_rag.parent_store.clear()
    
    # Ingest
    total_chunks = paper_rag.ingest_pdfs(pdf_paths)
    
    # Print stats
    stats = paper_rag.get_stats()
    
    logger.info("=" * 50)
    logger.info("Ingestion Complete")
    logger.info(f"  Total chunks: {stats['total_children']}")
    logger.info(f"  Total parents: {stats['total_parents']}")
    logger.info(f"  Sources: {len(stats['sources'])}")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()

