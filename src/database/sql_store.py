"""DuckDB-based SQL store for biobank data."""

import logging
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)


class BiobankSQLStore:
    """DuckDB store for structured biobank data with Text-to-SQL support."""
    
    # Default table name for biobank data
    TABLE_NAME = "biobank_data"
    
    def __init__(self, db_path: Optional[Path] = None):
        """Initialize the biobank SQL store.
        
        Args:
            db_path: Path to DuckDB database file
        """
        self.db_path = db_path or settings.biobank_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._conn = duckdb.connect(str(self.db_path))
        self._schema_info: Optional[dict] = None
        
        logger.info(f"Initialized BiobankSQLStore at {self.db_path}")
    
    def load_csv(
        self,
        csv_path: Path,
        table_name: str = TABLE_NAME,
        if_exists: str = "replace",
    ) -> int:
        """Load biobank data from CSV file.
        
        Args:
            csv_path: Path to CSV file
            table_name: Name of the table to create
            if_exists: What to do if table exists ('replace', 'append', 'fail')
            
        Returns:
            Number of rows loaded
        """
        # Read CSV to get schema
        df = pd.read_csv(csv_path)
        
        if if_exists == "replace":
            self._conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        
        # Create table from DataFrame
        self._conn.execute(f"CREATE TABLE IF NOT EXISTS {table_name} AS SELECT * FROM df")
        
        row_count = len(df)
        logger.info(f"Loaded {row_count} rows into table '{table_name}'")
        
        # Clear cached schema info
        self._schema_info = None
        
        return row_count
    
    def load_parquet(
        self,
        parquet_path: Path,
        table_name: str = TABLE_NAME,
        if_exists: str = "replace",
    ) -> int:
        """Load biobank data from Parquet file.
        
        Args:
            parquet_path: Path to Parquet file
            table_name: Name of the table to create
            if_exists: What to do if table exists
            
        Returns:
            Number of rows loaded
        """
        if if_exists == "replace":
            self._conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        
        # Load directly from parquet
        self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {table_name} AS 
            SELECT * FROM read_parquet('{parquet_path}')
        """)
        
        row_count = self._conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        logger.info(f"Loaded {row_count} rows into table '{table_name}'")
        
        # Clear cached schema info
        self._schema_info = None
        
        return row_count
    
    def execute_query(self, query: str) -> pd.DataFrame:
        """Execute a SQL query and return results as DataFrame.
        
        Args:
            query: SQL query string
            
        Returns:
            Query results as pandas DataFrame
        """
        logger.debug(f"Executing query: {query}")
        result = self._conn.execute(query).fetchdf()
        logger.debug(f"Query returned {len(result)} rows")
        return result
    
    def execute_safe_query(self, query: str) -> pd.DataFrame:
        """Execute a SQL query with safety checks (read-only).
        
        Args:
            query: SQL query string
            
        Returns:
            Query results as pandas DataFrame
            
        Raises:
            ValueError: If query contains unsafe operations
        """
        # Normalize query for checking
        query_upper = query.upper().strip()
        
        # Block dangerous operations
        dangerous_keywords = [
            "DROP", "DELETE", "TRUNCATE", "INSERT", "UPDATE", 
            "ALTER", "CREATE", "GRANT", "REVOKE", "EXEC", "EXECUTE"
        ]
        
        for keyword in dangerous_keywords:
            if keyword in query_upper and not query_upper.startswith("SELECT"):
                raise ValueError(f"Unsafe SQL operation detected: {keyword}")
        
        return self.execute_query(query)
    
    def get_schema(self, table_name: str = TABLE_NAME) -> dict[str, str]:
        """Get table schema as column name -> type mapping.
        
        Args:
            table_name: Table name
            
        Returns:
            Dictionary mapping column names to their types
        """
        result = self._conn.execute(f"DESCRIBE {table_name}").fetchall()
        return {row[0]: row[1] for row in result}
    
    def get_schema_description(
        self,
        table_name: str = TABLE_NAME,
        column_descriptions: Optional[dict[str, str]] = None,
    ) -> str:
        """Get a natural language description of the table schema.
        
        Args:
            table_name: Table name
            column_descriptions: Optional mapping of column names to descriptions
            
        Returns:
            Formatted schema description string
        """
        schema = self.get_schema(table_name)
        column_descriptions = column_descriptions or {}
        
        lines = [f"Table: {table_name}", "Columns:"]
        
        for col_name, col_type in schema.items():
            desc = column_descriptions.get(col_name, "")
            if desc:
                lines.append(f"  - {col_name} ({col_type}): {desc}")
            else:
                lines.append(f"  - {col_name} ({col_type})")
        
        return "\n".join(lines)
    
    def get_column_stats(
        self,
        column: str,
        table_name: str = TABLE_NAME,
    ) -> dict[str, Any]:
        """Get statistics for a numeric column.
        
        Args:
            column: Column name
            table_name: Table name
            
        Returns:
            Dictionary with min, max, avg, stddev, count
        """
        result = self._conn.execute(f"""
            SELECT 
                MIN({column}) as min,
                MAX({column}) as max,
                AVG({column}) as avg,
                STDDEV({column}) as stddev,
                COUNT({column}) as count,
                COUNT(DISTINCT {column}) as distinct_count
            FROM {table_name}
        """).fetchone()
        
        return {
            "min": result[0],
            "max": result[1],
            "avg": result[2],
            "stddev": result[3],
            "count": result[4],
            "distinct_count": result[5],
        }
    
    def get_patient_data(
        self,
        patient_id: str,
        table_name: str = TABLE_NAME,
        id_column: str = "patient_id",
    ) -> Optional[dict[str, Any]]:
        """Get all data for a specific patient.
        
        Args:
            patient_id: Patient identifier
            table_name: Table name
            id_column: Name of the patient ID column
            
        Returns:
            Dictionary with patient data or None if not found
        """
        result = self._conn.execute(f"""
            SELECT * FROM {table_name} 
            WHERE {id_column} = ?
        """, [patient_id]).fetchdf()
        
        if len(result) == 0:
            return None
        
        return result.iloc[0].to_dict()
    
    def calculate_percentile(
        self,
        column: str,
        value: float,
        table_name: str = TABLE_NAME,
        where_clause: Optional[str] = None,
    ) -> float:
        """Calculate the percentile rank of a value in a column.
        
        Args:
            column: Column name
            value: Value to calculate percentile for
            table_name: Table name
            where_clause: Optional WHERE clause for filtering
            
        Returns:
            Percentile (0-100)
        """
        where = f"WHERE {where_clause}" if where_clause else ""
        
        result = self._conn.execute(f"""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN {column} <= ? THEN 1 ELSE 0 END) as below_or_equal
            FROM {table_name}
            {where}
        """, [value]).fetchone()
        
        total = result[0]
        below_or_equal = result[1]
        
        if total == 0:
            return 0.0
        
        return (below_or_equal / total) * 100
    
    def get_sample_rows(
        self,
        table_name: str = TABLE_NAME,
        n: int = 5,
    ) -> pd.DataFrame:
        """Get sample rows from the table.
        
        Args:
            table_name: Table name
            n: Number of sample rows
            
        Returns:
            DataFrame with sample rows
        """
        return self._conn.execute(f"SELECT * FROM {table_name} LIMIT {n}").fetchdf()
    
    def table_exists(self, table_name: str = TABLE_NAME) -> bool:
        """Check if a table exists.
        
        Args:
            table_name: Table name
            
        Returns:
            True if table exists
        """
        result = self._conn.execute("""
            SELECT COUNT(*) FROM information_schema.tables 
            WHERE table_name = ?
        """, [table_name]).fetchone()
        return result[0] > 0
    
    def get_row_count(self, table_name: str = TABLE_NAME) -> int:
        """Get total row count for a table.
        
        Args:
            table_name: Table name
            
        Returns:
            Number of rows
        """
        result = self._conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
        return result[0]
    
    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
        logger.info("Closed BiobankSQLStore connection")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

