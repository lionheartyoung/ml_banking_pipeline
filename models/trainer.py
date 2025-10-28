"""Model training module."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, confusion_matrix, classification_report
)
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, Any, Tuple, Optional
import logging
import joblib
from pathlib import Path
import json
from datetime import datetime


class ModelTrainer:
    """Handles model training, evaluation, and saving."""

    def __init__(self, config: Dict[str, Any], product_name: str, target_variable: str):
        """
        Initialize model trainer.

        Args:
            config: Model configuration
            product_name: Name of the banking product
            target_variable: Name of the target variable
        """
        self.config = config
        self.product_name = product_name
        self.target_variable = target_variable
        self.logger = logging.getLogger(__name__)

        self.model = None
        self.model_type = config.get('default_model', 'lightgbm')
        self.metrics = {}
        self.feature_importance = None

    def train(
        self,
        df: pd.DataFrame,
        model_type: Optional[str] = None
    ) -> Tuple[Any, Dict[str, float]]:
        """
        Train a model on the provided data.

        Args:
            df: Training DataFrame with features and target
            model_type: Type of model to train (lightgbm, xgboost, random_forest)

        Returns:
            Tuple of (trained model, metrics dictionary)
        """
        if model_type:
            self.model_type = model_type

        self.logger.info(f"Training {self.model_type} model for {self.product_name}")

        # Prepare data
        X, y = self._prepare_data(df)

        # Split data
        X_train, X_test, y_train, y_test = self._split_data(X, y)

        self.logger.info(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}")
        self.logger.info(f"Target distribution - Train: {y_train.mean():.3f}, Test: {y_test.mean():.3f}")

        # Train model
        self.model = self._train_model(X_train, y_train)

        # Evaluate
        self.metrics = self._evaluate_model(X_test, y_test)

        # Cross-validation
        cv_scores = self._cross_validate(X, y)
        self.metrics['cv_auc_mean'] = cv_scores.mean()
        self.metrics['cv_auc_std'] = cv_scores.std()

        # Feature importance
        self.feature_importance = self._get_feature_importance(X.columns)

        self.logger.info(f"Model training complete. Test AUC: {self.metrics['auc']:.4f}")

        return self.model, self.metrics

    def _prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target."""
        # Drop customer_id and target
        X = df.drop(columns=[self.target_variable, 'customer_id'], errors='ignore')
        y = df[self.target_variable]

        return X, y

    def _split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data into train and test sets."""
        test_size = self.config['training'].get('test_size', 0.2)
        random_state = self.config['training'].get('random_state', 42)
        stratify = y if self.config['training'].get('stratify', True) else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify
        )

        return X_train, X_test, y_train, y_test

    def _train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """Train the specified model type."""
        if self.model_type == 'lightgbm':
            params = self.config.get('lightgbm', {})
            model = lgb.LGBMClassifier(**params)

        elif self.model_type == 'xgboost':
            params = self.config.get('xgboost', {})
            model = xgb.XGBClassifier(**params)

        elif self.model_type == 'random_forest':
            params = self.config.get('random_forest', {})
            model = RandomForestClassifier(**params)

        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        self.logger.info(f"Training {self.model_type} with parameters: {params}")
        model.fit(X_train, y_train)

        return model

    def _evaluate_model(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Evaluate model performance."""
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = self.model.predict(X_test)

        metrics = {
            'auc': roc_auc_score(y_test, y_pred_proba),
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
        }

        self.logger.info(f"Model Metrics: {metrics}")

        return metrics

    def _cross_validate(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Perform cross-validation."""
        cv_folds = self.config['validation'].get('cross_validation_folds', 5)

        self.logger.info(f"Performing {cv_folds}-fold cross-validation")

        cv_scores = cross_val_score(
            self.model,
            X, y,
            cv=cv_folds,
            scoring='roc_auc',
            n_jobs=-1
        )

        self.logger.info(f"CV AUC Scores: {cv_scores}")
        self.logger.info(f"CV AUC Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        return cv_scores

    def _get_feature_importance(self, feature_names: pd.Index) -> pd.DataFrame:
        """Get feature importance from the model."""
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)

            self.logger.info(f"Top 10 important features:\n{importance_df.head(10)}")

            return importance_df
        else:
            self.logger.warning("Model does not support feature importance")
            return None

    def validate_model(self) -> bool:
        """
        Validate model meets minimum performance thresholds.

        Returns:
            True if model passes validation, False otherwise
        """
        validation_config = self.config['validation']

        min_auc = validation_config.get('min_auc_threshold', 0.65)
        min_precision = validation_config.get('min_precision_threshold', 0.5)
        min_recall = validation_config.get('min_recall_threshold', 0.5)

        passed = True
        messages = []

        if self.metrics['auc'] < min_auc:
            passed = False
            messages.append(f"AUC {self.metrics['auc']:.4f} below threshold {min_auc}")

        if self.metrics['precision'] < min_precision:
            passed = False
            messages.append(f"Precision {self.metrics['precision']:.4f} below threshold {min_precision}")

        if self.metrics['recall'] < min_recall:
            passed = False
            messages.append(f"Recall {self.metrics['recall']:.4f} below threshold {min_recall}")

        if passed:
            self.logger.info("Model passed validation!")
        else:
            self.logger.warning(f"Model failed validation: {', '.join(messages)}")

        return passed

    def save(self, save_dir: str):
        """Save trained model and metadata."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save model
        model_path = save_path / 'model.pkl'
        joblib.dump(self.model, model_path)
        self.logger.info(f"Model saved to {model_path}")

        # Save metrics
        metrics_path = save_path / 'metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        self.logger.info(f"Metrics saved to {metrics_path}")

        # Save feature importance
        if self.feature_importance is not None:
            importance_path = save_path / 'feature_importance.csv'
            self.feature_importance.to_csv(importance_path, index=False)
            self.logger.info(f"Feature importance saved to {importance_path}")

        # Save metadata
        metadata = {
            'product_name': self.product_name,
            'model_type': self.model_type,
            'target_variable': self.target_variable,
            'training_date': datetime.now().isoformat(),
            'metrics': self.metrics,
        }

        metadata_path = save_path / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        self.logger.info(f"Metadata saved to {metadata_path}")

    @classmethod
    def load(cls, save_dir: str, config: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """
        Load trained model and metadata.

        Args:
            save_dir: Directory containing saved model
            config: Model configuration

        Returns:
            Tuple of (model, metadata)
        """
        save_path = Path(save_dir)

        # Load model
        model = joblib.load(save_path / 'model.pkl')

        # Load metadata
        with open(save_path / 'metadata.json', 'r') as f:
            metadata = json.load(f)

        return model, metadata
