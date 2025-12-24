#!/usr/bin/env python3
"""Batch ingestion script for biobank data."""

import argparse
import json
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.retrieval.biobank_rag import BiobankRAG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Sample column descriptions for a typical biobank dataset
SAMPLE_COLUMN_DESCRIPTIONS = {
    "patient_id": {
        "description": "Unique patient identifier",
    },
    "age": {
        "description": "Patient age in years",
        "unit": "years",
    },
    "sex": {
        "description": "Patient biological sex",
        "aliases": ["gender"],
    },
    "bmi": {
        "description": "Body Mass Index",
        "unit": "kg/m²",
        "normal_range": "18.5-24.9",
    },
    "systolic_bp": {
        "description": "Systolic blood pressure",
        "unit": "mmHg",
        "normal_range": "90-120",
        "aliases": ["blood pressure", "BP", "SBP"],
    },
    "diastolic_bp": {
        "description": "Diastolic blood pressure",
        "unit": "mmHg",
        "normal_range": "60-80",
        "aliases": ["DBP"],
    },
    "total_cholesterol": {
        "description": "Total cholesterol level",
        "unit": "mg/dL",
        "normal_range": "<200",
        "aliases": ["cholesterol", "TC"],
    },
    "ldl_cholesterol": {
        "description": "Low-density lipoprotein cholesterol",
        "unit": "mg/dL",
        "normal_range": "<100",
        "aliases": ["LDL", "bad cholesterol"],
    },
    "hdl_cholesterol": {
        "description": "High-density lipoprotein cholesterol",
        "unit": "mg/dL",
        "normal_range": ">40 (men), >50 (women)",
        "aliases": ["HDL", "good cholesterol"],
    },
    "triglycerides": {
        "description": "Triglyceride level",
        "unit": "mg/dL",
        "normal_range": "<150",
        "aliases": ["TG"],
    },
    "glucose": {
        "description": "Fasting blood glucose level",
        "unit": "mg/dL",
        "normal_range": "70-100",
        "aliases": ["blood sugar", "FBG"],
    },
    "hba1c": {
        "description": "Hemoglobin A1c - average blood sugar over 3 months",
        "unit": "%",
        "normal_range": "<5.7",
        "aliases": ["A1c", "glycated hemoglobin"],
    },
    "vitamin_d": {
        "description": "Vitamin D (25-hydroxyvitamin D) level",
        "unit": "ng/mL",
        "normal_range": "30-100",
        "aliases": ["25-OH vitamin D"],
    },
    "creatinine": {
        "description": "Serum creatinine - kidney function marker",
        "unit": "mg/dL",
        "normal_range": "0.7-1.3 (men), 0.6-1.1 (women)",
    },
    "egfr": {
        "description": "Estimated Glomerular Filtration Rate - kidney function",
        "unit": "mL/min/1.73m²",
        "normal_range": ">90",
        "aliases": ["GFR", "kidney function"],
    },
}


def main():
    parser = argparse.ArgumentParser(
        description="Ingest biobank CSV data into the Healthcare RAG system"
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        help="Path to CSV file (defaults to data/biobank/*.csv)",
    )
    parser.add_argument(
        "--descriptions",
        "-d",
        help="Path to JSON file with column descriptions",
    )
    parser.add_argument(
        "--use-sample-descriptions",
        "-s",
        action="store_true",
        help="Use sample medical column descriptions",
    )
    
    args = parser.parse_args()
    
    # Ensure directories exist
    settings.ensure_directories()
    
    # Find CSV file
    if args.csv_path:
        csv_path = Path(args.csv_path)
    else:
        # Look for CSVs in biobank directory
        csv_files = list(settings.biobank_dir.glob("*.csv"))
        if not csv_files:
            logger.error(f"No CSV files found in {settings.biobank_dir}")
            sys.exit(1)
        csv_path = csv_files[0]
        logger.info(f"Using CSV file: {csv_path}")
    
    if not csv_path.exists():
        logger.error(f"CSV file not found: {csv_path}")
        sys.exit(1)
    
    # Load column descriptions
    column_descriptions = None
    
    if args.descriptions:
        with open(args.descriptions) as f:
            column_descriptions = json.load(f)
    elif args.use_sample_descriptions:
        column_descriptions = SAMPLE_COLUMN_DESCRIPTIONS
    
    # Initialize RAG
    biobank_rag = BiobankRAG()
    
    # Ingest
    logger.info(f"Ingesting biobank data from {csv_path}...")
    row_count = biobank_rag.load_biobank_data(
        csv_path=csv_path,
        column_descriptions=column_descriptions,
    )
    
    # Print stats
    stats = biobank_rag.get_stats()
    
    logger.info("=" * 50)
    logger.info("Ingestion Complete")
    logger.info(f"  Rows loaded: {row_count}")
    logger.info(f"  Columns indexed: {len(stats['columns'])}")
    logger.info("=" * 50)
    
    # Test query
    logger.info("\nTesting with sample query...")
    result = biobank_rag.query("What is the average age in the dataset?")
    if result.success:
        logger.info(f"Query successful!")
        logger.info(f"SQL: {result.sql}")
        logger.info(f"Summary: {result.summary}")
    else:
        logger.warning(f"Query failed: {result.error}")


if __name__ == "__main__":
    main()

