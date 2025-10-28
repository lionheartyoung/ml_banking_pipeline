"""Database connection and query execution utilities."""

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool
from typing import Dict, Any, Optional
import logging
from pathlib import Path


class DatabaseConnector:
    """Handles database connections and query execution."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize database connector.

        Args:
            config: Database configuration dictionary
        """
        self.config = config['database']
        self.logger = logging.getLogger(__name__)
        self.engine = None

    def connect(self):
        """Establish database connection."""
        try:
            # Check if connection string is provided
            if 'connection_string' in self.config:
                connection_string = self.config['connection_string']
            else:
                # Build connection string from components
                db_type = self.config['type']
                username = self.config['username']
                password = self.config['password']
                host = self.config['host']
                port = self.config['port']
                database = self.config['database']

                if db_type == 'postgresql':
                    connection_string = f"postgresql://{username}:{password}@{host}:{port}/{database}"
                elif db_type == 'mysql':
                    connection_string = f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}"
                elif db_type == 'sqlserver':
                    connection_string = f"mssql+pyodbc://{username}:{password}@{host}:{port}/{database}?driver=ODBC+Driver+17+for+SQL+Server"
                elif db_type == 'oracle':
                    connection_string = f"oracle+cx_oracle://{username}:{password}@{host}:{port}/{database}"
                elif db_type == 'snowflake':
                    connection_string = f"snowflake://{username}:{password}@{host}/{database}"
                else:
                    raise ValueError(f"Unsupported database type: {db_type}")

            # Create engine with connection pooling settings
            self.engine = create_engine(
                connection_string,
                pool_size=self.config.get('pool_size', 5),
                max_overflow=self.config.get('max_overflow', 10),
                pool_timeout=self.config.get('pool_timeout', 30),
                pool_pre_ping=True  # Verify connections before using
            )

            self.logger.info("Database connection established successfully")

        except Exception as e:
            self.logger.error(f"Failed to connect to database: {str(e)}")
            raise

    def execute_query(self, query: str, params: Optional[Dict] = None) -> pd.DataFrame:
        """
        Execute a SQL query and return results as DataFrame.

        Args:
            query: SQL query string
            params: Optional query parameters

        Returns:
            pandas DataFrame with query results
        """
        if self.engine is None:
            self.connect()

        try:
            self.logger.info(f"Executing query (length: {len(query)} chars)")

            with self.engine.connect() as connection:
                if params:
                    result = pd.read_sql(text(query), connection, params=params)
                else:
                    result = pd.read_sql(text(query), connection)

            self.logger.info(f"Query executed successfully. Returned {len(result)} rows")
            return result

        except Exception as e:
            self.logger.error(f"Query execution failed: {str(e)}")
            raise

    def execute_query_from_file(self, query_file: str, params: Optional[Dict] = None) -> pd.DataFrame:
        """
        Execute a SQL query from a file.

        Args:
            query_file: Path to SQL file
            params: Optional query parameters

        Returns:
            pandas DataFrame with query results
        """
        query_path = Path(query_file)

        if not query_path.exists():
            raise FileNotFoundError(f"Query file not found: {query_file}")

        with open(query_path, 'r') as f:
            query = f.read()

        return self.execute_query(query, params)

    def test_connection(self) -> bool:
        """
        Test database connection.

        Returns:
            True if connection is successful, False otherwise
        """
        try:
            if self.engine is None:
                self.connect()

            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))

            self.logger.info("Database connection test successful")
            return True

        except Exception as e:
            self.logger.error(f"Database connection test failed: {str(e)}")
            return False

    def close(self):
        """Close database connection."""
        if self.engine:
            self.engine.dispose()
            self.logger.info("Database connection closed")
