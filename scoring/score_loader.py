"""Load model scores into PostgreSQL partitioned table."""

import pandas as pd
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from sqlalchemy import text


class ScoreLoader:
    """Handles loading scores into PostgreSQL partitioned tables."""

    def __init__(self, db_connector):
        """
        Initialize score loader.

        Args:
            db_connector: DatabaseConnector instance
        """
        self.db_connector = db_connector
        self.logger = logging.getLogger(__name__)

    def prepare_scores_for_loading(
        self,
        scores_dict: Dict[str, pd.DataFrame],
        score_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Combine scores from multiple models into a single DataFrame.

        Args:
            scores_dict: Dictionary mapping product names to score DataFrames
            score_date: Date of scoring (YYYY-MM-DD), defaults to today

        Returns:
            Combined DataFrame ready for loading into PostgreSQL
        """
        if score_date is None:
            score_date = datetime.now().strftime('%Y-%m-%d')

        score_date_obj = pd.to_datetime(score_date)
        score_month = score_date_obj.replace(day=1).strftime('%Y-%m-%d')

        self.logger.info(f"Preparing scores for {len(scores_dict)} products")

        # Start with empty DataFrame
        combined_df = None

        for product_name, scores_df in scores_dict.items():
            self.logger.info(f"Processing {product_name}: {len(scores_df)} customers")

            # Normalize product name for column naming
            product_col = product_name.lower().replace(' ', '_').replace('-', '_')

            # Select relevant columns and rename
            product_scores = scores_df[['customer_id', 'propensity_score', 'score_decile']].copy()
            product_scores.columns = [
                'customer_id',
                f'{product_col}_score',
                f'{product_col}_decile'
            ]

            if combined_df is None:
                combined_df = product_scores
            else:
                combined_df = combined_df.merge(
                    product_scores,
                    on='customer_id',
                    how='outer'
                )

        # Add metadata columns
        combined_df['score_date'] = score_date
        combined_df['score_month'] = score_month

        self.logger.info(f"Combined scores for {len(combined_df)} unique customers")

        return combined_df

    def save_to_csv(self, df: pd.DataFrame, csv_path: str):
        """
        Save combined scores to CSV.

        Args:
            df: DataFrame with combined scores
            csv_path: Path to save CSV
        """
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(csv_path, index=False)
        self.logger.info(f"Saved combined scores to {csv_path}")

    def load_from_csv(self, csv_path: str, create_partition: bool = True) -> int:
        """
        Load scores from CSV into PostgreSQL partitioned table.

        Args:
            csv_path: Path to CSV file
            create_partition: Whether to create partition if it doesn't exist

        Returns:
            Number of rows loaded
        """
        self.logger.info(f"Loading scores from {csv_path}")

        # Read CSV
        df = pd.read_csv(csv_path)
        self.logger.info(f"Read {len(df)} rows from CSV")

        # Ensure score_month exists
        if 'score_month' not in df.columns:
            if 'score_date' in df.columns:
                df['score_month'] = pd.to_datetime(df['score_date']).dt.to_period('M').dt.to_timestamp()
            else:
                raise ValueError("CSV must contain either 'score_month' or 'score_date' column")

        # Create partition if requested
        if create_partition:
            score_month = pd.to_datetime(df['score_month'].iloc[0]).strftime('%Y-%m-%d')
            self._create_partition(score_month)

        # Load data using PostgreSQL COPY for efficiency
        rows_loaded = self._load_to_postgres(df)

        self.logger.info(f"Successfully loaded {rows_loaded} rows")
        return rows_loaded

    def load_from_dataframe(
        self,
        df: pd.DataFrame,
        create_partition: bool = True
    ) -> int:
        """
        Load scores directly from DataFrame into PostgreSQL.

        Args:
            df: DataFrame with scores
            create_partition: Whether to create partition if it doesn't exist

        Returns:
            Number of rows loaded
        """
        self.logger.info(f"Loading {len(df)} rows directly from DataFrame")

        # Ensure score_month exists
        if 'score_month' not in df.columns:
            if 'score_date' in df.columns:
                df['score_month'] = pd.to_datetime(df['score_date']).dt.to_period('M').dt.to_timestamp()
            else:
                raise ValueError("DataFrame must contain either 'score_month' or 'score_date' column")

        # Create partition if requested
        if create_partition:
            score_month = pd.to_datetime(df['score_month'].iloc[0]).strftime('%Y-%m-%d')
            self._create_partition(score_month)

        # Load data
        rows_loaded = self._load_to_postgres(df)

        self.logger.info(f"Successfully loaded {rows_loaded} rows")
        return rows_loaded

    def _create_partition(self, score_month: str):
        """
        Create a partition for the given month if it doesn't exist.

        Args:
            score_month: Month date string (YYYY-MM-DD)
        """
        try:
            sql = "SELECT create_monthly_partition(:partition_date)"
            with self.db_connector.engine.connect() as conn:
                conn.execute(text(sql), {"partition_date": score_month})
                conn.commit()

            self.logger.info(f"Ensured partition exists for {score_month}")

        except Exception as e:
            self.logger.warning(f"Failed to create partition: {str(e)}")
            # Continue anyway - partition might already exist

    def _load_to_postgres(self, df: pd.DataFrame) -> int:
        """
        Load DataFrame to PostgreSQL using pandas to_sql with upsert logic.

        Args:
            df: DataFrame to load

        Returns:
            Number of rows loaded
        """
        try:
            # Use pandas to_sql with proper schema
            # Note: This will insert or update based on the primary key
            with self.db_connector.engine.connect() as conn:
                # First, try to delete existing rows for this customer_id and score_month
                # to avoid conflicts
                if len(df) > 0:
                    score_month = df['score_month'].iloc[0]
                    customer_ids = tuple(df['customer_id'].unique())

                    if len(customer_ids) == 1:
                        delete_sql = text(
                            "DELETE FROM customer_model_scores "
                            "WHERE customer_id = :customer_id AND score_month = :score_month"
                        )
                        conn.execute(delete_sql, {
                            "customer_id": customer_ids[0],
                            "score_month": score_month
                        })
                    else:
                        delete_sql = text(
                            "DELETE FROM customer_model_scores "
                            "WHERE customer_id IN :customer_ids AND score_month = :score_month"
                        )
                        conn.execute(delete_sql, {
                            "customer_ids": customer_ids,
                            "score_month": score_month
                        })

                    conn.commit()

                # Insert new data
                df.to_sql(
                    'customer_model_scores',
                    conn,
                    if_exists='append',
                    index=False,
                    method='multi',
                    chunksize=1000
                )

                conn.commit()

            return len(df)

        except Exception as e:
            self.logger.error(f"Failed to load data to PostgreSQL: {str(e)}")
            raise

    def get_latest_scores(
        self,
        customer_ids: Optional[List[str]] = None,
        products: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Retrieve latest scores from the database.

        Args:
            customer_ids: Optional list of customer IDs to filter
            products: Optional list of products to include

        Returns:
            DataFrame with latest scores
        """
        query = "SELECT * FROM customer_latest_scores"
        conditions = []

        if customer_ids:
            ids_str = "','".join(customer_ids)
            conditions.append(f"customer_id IN ('{ids_str}')")

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        df = self.db_connector.execute_query(query)

        # Filter columns if products specified
        if products:
            cols_to_keep = ['customer_id', 'score_date', 'created_at']
            for product in products:
                product_col = product.lower().replace(' ', '_').replace('-', '_')
                cols_to_keep.extend([
                    f'{product_col}_score',
                    f'{product_col}_decile'
                ])

            # Only keep columns that exist
            cols_to_keep = [col for col in cols_to_keep if col in df.columns]
            df = df[cols_to_keep]

        return df

    def get_scores_for_month(self, year: int, month: int) -> pd.DataFrame:
        """
        Retrieve all scores for a specific month.

        Args:
            year: Year (e.g., 2025)
            month: Month (1-12)

        Returns:
            DataFrame with scores for the month
        """
        score_month = f"{year}-{month:02d}-01"

        query = text(
            "SELECT * FROM customer_model_scores "
            "WHERE score_month = :score_month "
            "ORDER BY customer_id"
        )

        with self.db_connector.engine.connect() as conn:
            df = pd.read_sql(query, conn, params={"score_month": score_month})

        return df
