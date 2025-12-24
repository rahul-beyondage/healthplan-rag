"""Text-to-SQL RAG pipeline for structured biobank data."""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from src.config import settings
from src.database.sql_store import BiobankSQLStore

logger = logging.getLogger(__name__)


@dataclass
class ColumnDescription:
    """Description of a biobank column/marker."""
    
    name: str
    data_type: str
    description: str
    unit: Optional[str] = None
    normal_range: Optional[str] = None
    aliases: Optional[list[str]] = None
    
    def to_text(self) -> str:
        """Convert to searchable text."""
        parts = [
            f"Column: {self.name}",
            f"Type: {self.data_type}",
            f"Description: {self.description}",
        ]
        if self.unit:
            parts.append(f"Unit: {self.unit}")
        if self.normal_range:
            parts.append(f"Normal Range: {self.normal_range}")
        if self.aliases:
            parts.append(f"Also known as: {', '.join(self.aliases)}")
        return "\n".join(parts)


@dataclass  
class SQLQueryResult:
    """Result from a Text-to-SQL query."""
    
    query: str
    sql: str
    data: pd.DataFrame
    summary: str
    success: bool
    error: Optional[str] = None


TEXT_TO_SQL_PROMPT = """You are a medical data analyst. Generate a SQL query for DuckDB based on the user's question.

## Database Schema
Table: {table_name}
{schema_description}

## Relevant Columns (based on the question)
{relevant_columns}

## Rules
1. Use only SELECT statements - no modifications allowed
2. Use proper column names exactly as shown
3. For aggregations, use AVG(), COUNT(), SUM(), MIN(), MAX()
4. For percentiles, use PERCENTILE_CONT(0.xx) WITHIN GROUP (ORDER BY column)
5. Always include appropriate WHERE clauses for filtering
6. Return at most 100 rows unless specifically asked for more

## User Question
{question}

Generate ONLY the SQL query, no explanation. The query should be valid DuckDB SQL."""


RESULT_SUMMARY_PROMPT = """Summarize the following SQL query results in natural language for a healthcare context.

Question: {question}
SQL Query: {sql}

Results:
{results}

Provide a clear, concise summary that a healthcare professional would understand. Include key statistics and any notable findings."""


class BiobankRAG:
    """Text-to-SQL RAG pipeline for biobank data.
    
    Uses LLM to convert natural language queries to SQL,
    with schema indexing for column discovery.
    """
    
    def __init__(
        self,
        sql_store: Optional[BiobankSQLStore] = None,
        llm: Optional[OpenAI] = None,
        embedding_model: Optional[OpenAIEmbedding] = None,
    ):
        """Initialize the Biobank RAG pipeline.
        
        Args:
            sql_store: DuckDB SQL store
            llm: OpenAI LLM for SQL generation
            embedding_model: Embedding model for schema search
        """
        self.sql_store = sql_store or BiobankSQLStore()
        
        self.llm = llm or OpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.0,  # Deterministic for SQL generation
        )
        
        self.embedding_model = embedding_model or OpenAIEmbedding(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
        
        # Schema index (built when column descriptions are loaded)
        self._schema_index: Optional[VectorStoreIndex] = None
        self._column_descriptions: dict[str, ColumnDescription] = {}
    
    def load_biobank_data(
        self,
        csv_path: Path,
        column_descriptions: Optional[dict[str, dict]] = None,
    ) -> int:
        """Load biobank data from CSV.
        
        Args:
            csv_path: Path to CSV file
            column_descriptions: Optional dict mapping column names to descriptions
            
        Returns:
            Number of rows loaded
        """
        row_count = self.sql_store.load_csv(csv_path)
        
        # Build schema index
        self._build_schema_index(column_descriptions)
        
        return row_count
    
    def _build_schema_index(
        self,
        column_descriptions: Optional[dict[str, dict]] = None,
    ) -> None:
        """Build vector index for schema/column discovery.
        
        Args:
            column_descriptions: Mapping of column names to description dicts
        """
        schema = self.sql_store.get_schema()
        column_descriptions = column_descriptions or {}
        
        nodes = []
        
        for col_name, col_type in schema.items():
            desc_info = column_descriptions.get(col_name, {})
            
            col_desc = ColumnDescription(
                name=col_name,
                data_type=col_type,
                description=desc_info.get("description", f"Column {col_name}"),
                unit=desc_info.get("unit"),
                normal_range=desc_info.get("normal_range"),
                aliases=desc_info.get("aliases"),
            )
            
            self._column_descriptions[col_name] = col_desc
            
            # Create searchable node
            node = TextNode(
                text=col_desc.to_text(),
                id_=col_name,
                metadata={
                    "column_name": col_name,
                    "data_type": col_type,
                },
            )
            nodes.append(node)
        
        # Build index
        self._schema_index = VectorStoreIndex(
            nodes,
            embed_model=self.embedding_model,
        )
        
        logger.info(f"Built schema index with {len(nodes)} columns")
    
    def _find_relevant_columns(
        self,
        question: str,
        top_k: int = 10,
    ) -> list[ColumnDescription]:
        """Find columns relevant to a question.
        
        Args:
            question: User question
            top_k: Number of columns to return
            
        Returns:
            List of relevant ColumnDescription objects
        """
        if not self._schema_index:
            logger.warning("Schema index not built, returning all columns")
            return list(self._column_descriptions.values())[:top_k]
        
        # Query schema index
        query_engine = self._schema_index.as_query_engine(
            similarity_top_k=top_k,
        )
        
        # Get relevant nodes
        retriever = self._schema_index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(question)
        
        relevant = []
        for node in nodes:
            col_name = node.node.metadata.get("column_name")
            if col_name and col_name in self._column_descriptions:
                relevant.append(self._column_descriptions[col_name])
        
        return relevant
    
    def generate_sql(
        self,
        question: str,
        table_name: str = "biobank_data",
    ) -> str:
        """Generate SQL query from natural language question.
        
        Args:
            question: Natural language question
            table_name: Target table name
            
        Returns:
            Generated SQL query
        """
        # Find relevant columns
        relevant_cols = self._find_relevant_columns(question)
        relevant_cols_text = "\n".join(col.to_text() for col in relevant_cols)
        
        # Get schema description
        schema_desc = self.sql_store.get_schema_description(table_name)
        
        # Generate SQL
        prompt = TEXT_TO_SQL_PROMPT.format(
            table_name=table_name,
            schema_description=schema_desc,
            relevant_columns=relevant_cols_text,
            question=question,
        )
        
        response = self.llm.complete(prompt)
        sql = response.text.strip()
        
        # Clean up SQL (remove markdown code blocks if present)
        if sql.startswith("```"):
            sql = sql.split("```")[1]
            if sql.startswith("sql"):
                sql = sql[3:]
        sql = sql.strip()
        
        return sql
    
    def validate_sql(self, sql: str) -> tuple[bool, Optional[str]]:
        """Validate SQL query for safety.
        
        Args:
            sql: SQL query to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        sql_upper = sql.upper().strip()
        
        # Must be a SELECT statement
        if not sql_upper.startswith("SELECT"):
            return False, "Only SELECT queries are allowed"
        
        # Block dangerous operations
        dangerous_patterns = [
            r"\bDROP\b",
            r"\bDELETE\b",
            r"\bTRUNCATE\b",
            r"\bINSERT\b",
            r"\bUPDATE\b",
            r"\bALTER\b",
            r"\bCREATE\b",
            r"\bGRANT\b",
            r"\bREVOKE\b",
            r"\bEXEC\b",
            r"\bEXECUTE\b",
            r"--",  # SQL comments (could hide malicious code)
            r";.*SELECT",  # Multiple statements
        ]
        
        for pattern in dangerous_patterns:
            if re.search(pattern, sql_upper):
                return False, f"Potentially unsafe SQL pattern detected: {pattern}"
        
        return True, None
    
    def query(
        self,
        question: str,
        generate_summary: bool = True,
    ) -> SQLQueryResult:
        """Execute a natural language query against biobank data.
        
        Args:
            question: Natural language question
            generate_summary: Whether to generate a text summary
            
        Returns:
            SQLQueryResult with data and optional summary
        """
        try:
            # Generate SQL
            sql = self.generate_sql(question)
            logger.info(f"Generated SQL: {sql}")
            
            # Validate
            is_valid, error = self.validate_sql(sql)
            if not is_valid:
                return SQLQueryResult(
                    query=question,
                    sql=sql,
                    data=pd.DataFrame(),
                    summary="",
                    success=False,
                    error=error,
                )
            
            # Execute
            data = self.sql_store.execute_safe_query(sql)
            
            # Generate summary
            summary = ""
            if generate_summary and not data.empty:
                summary = self._generate_summary(question, sql, data)
            
            return SQLQueryResult(
                query=question,
                sql=sql,
                data=data,
                summary=summary,
                success=True,
            )
            
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return SQLQueryResult(
                query=question,
                sql="",
                data=pd.DataFrame(),
                summary="",
                success=False,
                error=str(e),
            )
    
    def _generate_summary(
        self,
        question: str,
        sql: str,
        data: pd.DataFrame,
    ) -> str:
        """Generate a natural language summary of query results.
        
        Args:
            question: Original question
            sql: Executed SQL
            data: Query results
            
        Returns:
            Summary text
        """
        # Format results for prompt (limit size)
        if len(data) > 20:
            results_text = data.head(20).to_string() + f"\n... and {len(data) - 20} more rows"
        else:
            results_text = data.to_string()
        
        prompt = RESULT_SUMMARY_PROMPT.format(
            question=question,
            sql=sql,
            results=results_text,
        )
        
        response = self.llm.complete(prompt)
        return response.text.strip()
    
    def get_patient_summary(
        self,
        patient_id: str,
        id_column: str = "patient_id",
    ) -> Optional[dict]:
        """Get a summary of a patient's data.
        
        Args:
            patient_id: Patient identifier
            id_column: Name of the ID column
            
        Returns:
            Patient data dictionary or None
        """
        data = self.sql_store.get_patient_data(patient_id, id_column=id_column)
        if not data:
            return None
        
        # Calculate percentiles for numeric columns
        result = {"patient_id": patient_id, "markers": {}}
        
        for col, value in data.items():
            if col == id_column:
                continue
            
            try:
                if isinstance(value, (int, float)) and not pd.isna(value):
                    percentile = self.sql_store.calculate_percentile(col, value)
                    result["markers"][col] = {
                        "value": value,
                        "percentile": round(percentile, 1),
                    }
                else:
                    result["markers"][col] = {"value": value}
            except Exception:
                result["markers"][col] = {"value": value}
        
        return result
    
    def compare_to_population(
        self,
        patient_id: str,
        markers: list[str],
        id_column: str = "patient_id",
    ) -> dict:
        """Compare a patient's markers to the population.
        
        Args:
            patient_id: Patient identifier
            markers: List of marker column names to compare
            id_column: Name of the ID column
            
        Returns:
            Comparison results
        """
        patient_data = self.sql_store.get_patient_data(patient_id, id_column=id_column)
        
        if not patient_data:
            return {"error": "Patient not found"}
        
        comparisons = {}
        
        for marker in markers:
            if marker not in patient_data:
                continue
            
            value = patient_data[marker]
            if not isinstance(value, (int, float)) or pd.isna(value):
                continue
            
            # Get population statistics
            stats = self.sql_store.get_column_stats(marker)
            percentile = self.sql_store.calculate_percentile(marker, value)
            
            comparisons[marker] = {
                "patient_value": value,
                "percentile": round(percentile, 1),
                "population_avg": round(stats["avg"], 2) if stats["avg"] else None,
                "population_stddev": round(stats["stddev"], 2) if stats["stddev"] else None,
                "population_min": stats["min"],
                "population_max": stats["max"],
            }
        
        return {
            "patient_id": patient_id,
            "comparisons": comparisons,
        }
    
    def get_stats(self) -> dict:
        """Get pipeline statistics.
        
        Returns:
            Dictionary with stats
        """
        table_exists = self.sql_store.table_exists()
        
        return {
            "table_exists": table_exists,
            "row_count": self.sql_store.get_row_count() if table_exists else 0,
            "columns": list(self._column_descriptions.keys()),
            "schema_index_built": self._schema_index is not None,
        }

