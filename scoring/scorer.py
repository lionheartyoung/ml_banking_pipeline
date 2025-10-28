"""Customer scoring module."""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import logging
from pathlib import Path
from datetime import datetime
import joblib


class CustomerScorer:
    """Scores customers using trained models."""

    def __init__(self, product_name: str):
        """
        Initialize customer scorer.

        Args:
            product_name: Name of the banking product
        """
        self.product_name = product_name
        self.logger = logging.getLogger(__name__)

        self.model = None
        self.feature_engineer = None
        self.metadata = None

    def load_model(self, model_dir: str):
        """
        Load trained model and feature engineer.

        Args:
            model_dir: Directory containing the saved model
        """
        model_path = Path(model_dir)

        if not model_path.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")

        # Load model
        self.model = joblib.load(model_path / 'model.pkl')
        self.logger.info(f"Model loaded from {model_path / 'model.pkl'}")

        # Load feature engineer
        from ..features import FeatureEngineer
        self.feature_engineer = FeatureEngineer.load(str(model_path))
        self.logger.info("Feature engineer loaded")

        # Load metadata
        import json
        with open(model_path / 'metadata.json', 'r') as f:
            self.metadata = json.load(f)

        self.logger.info(f"Loaded model for {self.product_name} (AUC: {self.metadata['metrics']['auc']:.4f})")

    def score_customers(
        self,
        df: pd.DataFrame,
        score_column: str = 'propensity_score',
        decile_column: str = 'score_decile'
    ) -> pd.DataFrame:
        """
        Score customers and return predictions.

        Args:
            df: DataFrame with customer features
            score_column: Name for the score column
            decile_column: Name for the decile column

        Returns:
            DataFrame with customer_id, scores, and deciles
        """
        self.logger.info(f"Scoring {len(df)} customers for {self.product_name}")

        if self.model is None or self.feature_engineer is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        # Keep customer_id
        customer_ids = df['customer_id'].copy() if 'customer_id' in df.columns else None

        # Transform features
        df_transformed = self.feature_engineer.transform(df)

        # Prepare features for prediction
        X = df_transformed.drop(columns=['customer_id'], errors='ignore')

        # Generate predictions
        scores = self.model.predict_proba(X)[:, 1]

        # Create results DataFrame
        results = pd.DataFrame()
        if customer_ids is not None:
            results['customer_id'] = customer_ids.values
        results[score_column] = scores

        # Calculate deciles
        results[decile_column] = pd.qcut(
            results[score_column],
            q=10,
            labels=range(1, 11),
            duplicates='drop'
        )

        # Add metadata
        results['product'] = self.product_name
        results['score_date'] = datetime.now().strftime('%Y-%m-%d')
        results['model_version'] = self.metadata.get('training_date', 'unknown')

        self.logger.info(f"Scoring complete. Score range: [{scores.min():.4f}, {scores.max():.4f}]")

        return results

    def get_score_distribution(self, scores_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get distribution statistics of the scores.

        Args:
            scores_df: DataFrame with scores

        Returns:
            Dictionary with distribution statistics
        """
        score_col = 'propensity_score'

        distribution = {
            'mean': float(scores_df[score_col].mean()),
            'median': float(scores_df[score_col].median()),
            'std': float(scores_df[score_col].std()),
            'min': float(scores_df[score_col].min()),
            'max': float(scores_df[score_col].max()),
            'q25': float(scores_df[score_col].quantile(0.25)),
            'q75': float(scores_df[score_col].quantile(0.75)),
            'decile_counts': scores_df['score_decile'].value_counts().sort_index().to_dict(),
        }

        return distribution

    def save_scores(self, scores_df: pd.DataFrame, output_path: str):
        """
        Save scores to file.

        Args:
            scores_df: DataFrame with scores
            output_path: Path to save the scores
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        scores_df.to_csv(output_path, index=False)
        self.logger.info(f"Scores saved to {output_path}")

    def get_top_customers(
        self,
        scores_df: pd.DataFrame,
        top_n: Optional[int] = None,
        min_score: Optional[float] = None,
        top_deciles: Optional[list] = None
    ) -> pd.DataFrame:
        """
        Get top scoring customers based on criteria.

        Args:
            scores_df: DataFrame with scores
            top_n: Number of top customers to return
            min_score: Minimum score threshold
            top_deciles: List of deciles to include (e.g., [9, 10])

        Returns:
            Filtered DataFrame with top customers
        """
        result = scores_df.copy()

        # Filter by deciles
        if top_deciles:
            result = result[result['score_decile'].isin(top_deciles)]

        # Filter by minimum score
        if min_score:
            result = result[result['propensity_score'] >= min_score]

        # Sort by score
        result = result.sort_values('propensity_score', ascending=False)

        # Take top N
        if top_n:
            result = result.head(top_n)

        self.logger.info(f"Selected {len(result)} top customers")

        return result
