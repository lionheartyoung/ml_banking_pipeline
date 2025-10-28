"""Data collection module for executing queries and gathering data."""

import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional
import logging
from datetime import datetime


class DataCollector:
    """Collects data for model training and scoring."""

    def __init__(self, db_connector, config_loader, product_name: str):
        """
        Initialize data collector.

        Args:
            db_connector: DatabaseConnector instance
            config_loader: ConfigLoader instance
            product_name: Name of the banking product
        """
        self.db_connector = db_connector
        self.config_loader = config_loader
        self.product_name = product_name
        self.product_config = config_loader.get_product(product_name)
        self.logger = logging.getLogger(__name__)

    def collect_training_data(self, save_path: Optional[str] = None) -> pd.DataFrame:
        """
        Collect training data for the product.

        Args:
            save_path: Optional path to save the collected data

        Returns:
            pandas DataFrame with training data
        """
        self.logger.info(f"Collecting training data for {self.product_name}")

        # Get the query file path
        query_file = self.product_config['queries']['training_data']
        query_path = Path(self.config_loader.config_dir) / query_file

        # Execute query
        try:
            df = self.db_connector.execute_query_from_file(str(query_path))

            self.logger.info(
                f"Collected {len(df)} rows with {len(df.columns)} columns "
                f"for {self.product_name} training data"
            )

            # Validate that target variable exists
            target_var = self.product_config['target_variable']
            if target_var not in df.columns:
                raise ValueError(
                    f"Target variable '{target_var}' not found in query results. "
                    f"Available columns: {list(df.columns)}"
                )

            # Save if path provided
            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(save_path, index=False)
                self.logger.info(f"Training data saved to {save_path}")

            return df

        except FileNotFoundError:
            self.logger.warning(
                f"Query file not found: {query_path}. "
                f"Returning sample data structure."
            )
            return self._get_sample_data()

        except Exception as e:
            self.logger.error(f"Error collecting training data: {str(e)}")
            raise

    def collect_scoring_data(self, save_path: Optional[str] = None) -> pd.DataFrame:
        """
        Collect scoring data for the product.

        Args:
            save_path: Optional path to save the collected data

        Returns:
            pandas DataFrame with scoring data
        """
        self.logger.info(f"Collecting scoring data for {self.product_name}")

        # Get the query file path
        query_file = self.product_config['queries']['scoring_data']
        query_path = Path(self.config_loader.config_dir) / query_file

        # Execute query
        try:
            df = self.db_connector.execute_query_from_file(str(query_path))

            self.logger.info(
                f"Collected {len(df)} rows with {len(df.columns)} columns "
                f"for {self.product_name} scoring data"
            )

            # Save if path provided
            if save_path:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(save_path, index=False)
                self.logger.info(f"Scoring data saved to {save_path}")

            return df

        except FileNotFoundError:
            self.logger.warning(
                f"Query file not found: {query_path}. "
                f"Returning sample data structure."
            )
            return self._get_sample_data(include_target=False)

        except Exception as e:
            self.logger.error(f"Error collecting scoring data: {str(e)}")
            raise

    def _get_sample_data(self, include_target: bool = True) -> pd.DataFrame:
        """
        Generate sample data structure for demonstration.

        Args:
            include_target: Whether to include target variable

        Returns:
            Sample DataFrame
        """
        import numpy as np

        self.logger.info("Generating sample data structure")

        n_samples = 1000
        data = {
            'customer_id': range(1, n_samples + 1),
            'age': np.random.randint(18, 80, n_samples),
            'account_balance': np.random.uniform(1000, 100000, n_samples),
            'num_transactions': np.random.randint(1, 100, n_samples),
            'account_age_days': np.random.randint(30, 3650, n_samples),
            'num_products': np.random.randint(1, 8, n_samples),
            'avg_transaction_amount': np.random.uniform(100, 5000, n_samples),
            'credit_score': np.random.randint(300, 850, n_samples),
            'is_business': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        }

        if include_target:
            target_var = self.product_config['target_variable']
            data[target_var] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])

        return pd.DataFrame(data)

    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics of the collected data.

        Args:
            df: DataFrame to summarize

        Returns:
            Dictionary with summary statistics
        """
        summary = {
            'num_rows': len(df),
            'num_columns': len(df.columns),
            'columns': list(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.astype(str).to_dict(),
        }

        # Add target variable distribution if present
        target_var = self.product_config['target_variable']
        if target_var in df.columns:
            summary['target_distribution'] = df[target_var].value_counts().to_dict()
            summary['target_proportion'] = df[target_var].mean()

        return summary
