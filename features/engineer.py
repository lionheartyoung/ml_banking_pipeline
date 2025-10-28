"""Feature engineering and preprocessing module."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, Any, List, Optional, Tuple
import logging
import joblib
from pathlib import Path


class FeatureEngineer:
    """Handles feature engineering and preprocessing."""

    def __init__(self, config: Dict[str, Any], target_variable: str):
        """
        Initialize feature engineer.

        Args:
            config: Feature engineering configuration
            target_variable: Name of the target variable
        """
        self.config = config
        self.target_variable = target_variable
        self.logger = logging.getLogger(__name__)

        # Preprocessing objects
        self.numeric_imputer = None
        self.categorical_imputer = None
        self.scaler = None
        self.encoders = {}
        self.feature_selector = None

        # Feature metadata
        self.numeric_features = []
        self.categorical_features = []
        self.selected_features = []
        self.feature_names = []

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit preprocessors and transform training data.

        Args:
            df: Training DataFrame

        Returns:
            Transformed DataFrame
        """
        self.logger.info("Fitting and transforming features")

        # Separate features and target
        X = df.drop(columns=[self.target_variable, 'customer_id'], errors='ignore')
        y = df[self.target_variable] if self.target_variable in df.columns else None

        # Identify feature types
        self._identify_feature_types(X)

        # Handle missing values
        X = self._handle_missing_values(X, fit=True)

        # Encode categorical variables
        X = self._encode_categorical(X, fit=True)

        # Scale features
        if self.config.get('scale_features', True):
            X = self._scale_features(X, fit=True)

        # Feature selection
        if self.config.get('feature_selection', False) and y is not None:
            X = self._select_features(X, y, fit=True)

        # Add back customer_id and target if they exist
        result = X.copy()
        if 'customer_id' in df.columns:
            result.insert(0, 'customer_id', df['customer_id'].values)
        if y is not None:
            result[self.target_variable] = y.values

        self.logger.info(f"Feature engineering complete. Final shape: {X.shape}")
        return result

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted preprocessors.

        Args:
            df: DataFrame to transform

        Returns:
            Transformed DataFrame
        """
        self.logger.info("Transforming features")

        # Separate features
        has_customer_id = 'customer_id' in df.columns
        has_target = self.target_variable in df.columns

        X = df.drop(columns=[self.target_variable, 'customer_id'], errors='ignore')

        # Handle missing values
        X = self._handle_missing_values(X, fit=False)

        # Encode categorical variables
        X = self._encode_categorical(X, fit=False)

        # Scale features
        if self.config.get('scale_features', True) and self.scaler is not None:
            X = self._scale_features(X, fit=False)

        # Apply feature selection
        if self.config.get('feature_selection', False) and self.feature_selector is not None:
            X = self._select_features(X, fit=False)

        # Add back customer_id and target if they exist
        result = X.copy()
        if has_customer_id:
            result.insert(0, 'customer_id', df['customer_id'].values)
        if has_target:
            result[self.target_variable] = df[self.target_variable].values

        self.logger.info(f"Transformation complete. Final shape: {X.shape}")
        return result

    def _identify_feature_types(self, df: pd.DataFrame):
        """Identify numeric and categorical features."""
        self.numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = df.select_dtypes(include=['object', 'category']).columns.tolist()

        self.logger.info(f"Identified {len(self.numeric_features)} numeric features")
        self.logger.info(f"Identified {len(self.categorical_features)} categorical features")

    def _handle_missing_values(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Handle missing values in the data."""
        df = df.copy()

        strategy = self.config.get('handle_missing', 'median')

        if len(self.numeric_features) > 0:
            if fit:
                if strategy == 'median':
                    self.numeric_imputer = SimpleImputer(strategy='median')
                elif strategy == 'mean':
                    self.numeric_imputer = SimpleImputer(strategy='mean')
                else:
                    self.numeric_imputer = SimpleImputer(strategy='constant', fill_value=0)

                df[self.numeric_features] = self.numeric_imputer.fit_transform(df[self.numeric_features])
            else:
                if self.numeric_imputer is not None:
                    df[self.numeric_features] = self.numeric_imputer.transform(df[self.numeric_features])

        if len(self.categorical_features) > 0:
            if fit:
                self.categorical_imputer = SimpleImputer(strategy='most_frequent')
                df[self.categorical_features] = self.categorical_imputer.fit_transform(df[self.categorical_features])
            else:
                if self.categorical_imputer is not None:
                    df[self.categorical_features] = self.categorical_imputer.transform(df[self.categorical_features])

        return df

    def _encode_categorical(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Encode categorical variables."""
        if len(self.categorical_features) == 0:
            return df

        df = df.copy()
        encoding_method = self.config.get('encode_categorical', 'onehot')

        if encoding_method == 'onehot':
            if fit:
                # Use OneHotEncoder
                for col in self.categorical_features:
                    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                    encoded = encoder.fit_transform(df[[col]])

                    # Create column names
                    feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0]]

                    # Add encoded columns
                    encoded_df = pd.DataFrame(encoded, columns=feature_names, index=df.index)
                    df = pd.concat([df, encoded_df], axis=1)

                    self.encoders[col] = encoder

                # Drop original categorical columns
                df = df.drop(columns=self.categorical_features)

            else:
                # Transform using fitted encoders
                for col in self.categorical_features:
                    if col in self.encoders:
                        encoder = self.encoders[col]
                        encoded = encoder.transform(df[[col]])

                        # Create column names
                        feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0]]

                        # Add encoded columns
                        encoded_df = pd.DataFrame(encoded, columns=feature_names, index=df.index)
                        df = pd.concat([df, encoded_df], axis=1)

                # Drop original categorical columns
                df = df.drop(columns=self.categorical_features)

        elif encoding_method == 'label':
            if fit:
                for col in self.categorical_features:
                    encoder = LabelEncoder()
                    df[col] = encoder.fit_transform(df[col].astype(str))
                    self.encoders[col] = encoder
            else:
                for col in self.categorical_features:
                    if col in self.encoders:
                        encoder = self.encoders[col]
                        # Handle unknown categories
                        df[col] = df[col].astype(str).map(
                            lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1
                        )

        return df

    def _scale_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Scale numeric features."""
        df = df.copy()

        # Get numeric columns (after encoding)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) == 0:
            return df

        if fit:
            self.scaler = StandardScaler()
            df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
        else:
            if self.scaler is not None:
                df[numeric_cols] = self.scaler.transform(df[numeric_cols])

        return df

    def _select_features(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        fit: bool = False
    ) -> pd.DataFrame:
        """Select important features."""
        if fit and y is not None:
            threshold = self.config.get('feature_selection_threshold', 0.01)

            self.logger.info(f"Performing feature selection with threshold {threshold}")

            # Use Random Forest for feature importance
            rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
            rf.fit(X, y)

            self.feature_selector = SelectFromModel(rf, threshold=threshold, prefit=True)
            X_selected = self.feature_selector.transform(X)

            # Get selected feature names
            selected_mask = self.feature_selector.get_support()
            self.selected_features = X.columns[selected_mask].tolist()

            self.logger.info(f"Selected {len(self.selected_features)} features out of {len(X.columns)}")

            return pd.DataFrame(X_selected, columns=self.selected_features, index=X.index)

        elif not fit and self.feature_selector is not None:
            X_selected = self.feature_selector.transform(X)
            return pd.DataFrame(X_selected, columns=self.selected_features, index=X.index)

        return X

    def save(self, save_dir: str):
        """Save fitted preprocessors."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        preprocessors = {
            'numeric_imputer': self.numeric_imputer,
            'categorical_imputer': self.categorical_imputer,
            'scaler': self.scaler,
            'encoders': self.encoders,
            'feature_selector': self.feature_selector,
            'numeric_features': self.numeric_features,
            'categorical_features': self.categorical_features,
            'selected_features': self.selected_features,
            'config': self.config,
            'target_variable': self.target_variable,
        }

        joblib.dump(preprocessors, save_path / 'feature_engineer.pkl')
        self.logger.info(f"Feature engineer saved to {save_path / 'feature_engineer.pkl'}")

    @classmethod
    def load(cls, save_dir: str) -> 'FeatureEngineer':
        """Load fitted preprocessors."""
        save_path = Path(save_dir)
        preprocessors = joblib.load(save_path / 'feature_engineer.pkl')

        engineer = cls(preprocessors['config'], preprocessors['target_variable'])
        engineer.numeric_imputer = preprocessors['numeric_imputer']
        engineer.categorical_imputer = preprocessors['categorical_imputer']
        engineer.scaler = preprocessors['scaler']
        engineer.encoders = preprocessors['encoders']
        engineer.feature_selector = preprocessors['feature_selector']
        engineer.numeric_features = preprocessors['numeric_features']
        engineer.categorical_features = preprocessors['categorical_features']
        engineer.selected_features = preprocessors['selected_features']

        return engineer
