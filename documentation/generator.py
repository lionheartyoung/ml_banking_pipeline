"""Automatic documentation generator for models."""

import pandas as pd
from typing import Dict, Any, Optional
import logging
from pathlib import Path
from datetime import datetime
import json


class DocumentationGenerator:
    """Generates comprehensive documentation for trained models."""

    def __init__(self, product_name: str):
        """
        Initialize documentation generator.

        Args:
            product_name: Name of the banking product
        """
        self.product_name = product_name
        self.logger = logging.getLogger(__name__)

    def generate_model_documentation(
        self,
        model_dir: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate comprehensive model documentation.

        Args:
            model_dir: Directory containing the trained model
            output_path: Optional path to save documentation

        Returns:
            Documentation as markdown string
        """
        self.logger.info(f"Generating documentation for {self.product_name}")

        model_path = Path(model_dir)

        # Load metadata
        with open(model_path / 'metadata.json', 'r') as f:
            metadata = json.load(f)

        # Load feature importance if available
        feature_importance = None
        if (model_path / 'feature_importance.csv').exists():
            feature_importance = pd.read_csv(model_path / 'feature_importance.csv')

        # Generate documentation
        doc = self._generate_markdown(metadata, feature_importance)

        # Save if path provided
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                f.write(doc)
            self.logger.info(f"Documentation saved to {output_path}")

        return doc

    def _generate_markdown(
        self,
        metadata: Dict[str, Any],
        feature_importance: Optional[pd.DataFrame]
    ) -> str:
        """Generate markdown documentation."""

        doc = f"""# Model Documentation: {self.product_name.replace('_', ' ').title()}

## Overview

**Product:** {self.product_name}
**Model Type:** {metadata.get('model_type', 'N/A')}
**Target Variable:** {metadata.get('target_variable', 'N/A')}
**Training Date:** {metadata.get('training_date', 'N/A')}

## Model Description

This model predicts the propensity of customers to adopt or use {self.product_name.replace('_', ' ')}.
The model was trained using historical customer data and various behavioral, demographic, and transactional features.

## Performance Metrics

### Overall Performance

"""

        metrics = metadata.get('metrics', {})

        doc += f"""| Metric | Value |
|--------|-------|
| AUC | {metrics.get('auc', 'N/A'):.4f} |
| Accuracy | {metrics.get('accuracy', 'N/A'):.4f} |
| Precision | {metrics.get('precision', 'N/A'):.4f} |
| Recall | {metrics.get('recall', 'N/A'):.4f} |
| F1 Score | {metrics.get('f1', 'N/A'):.4f} |

### Cross-Validation Results

| Metric | Value |
|--------|-------|
| CV AUC Mean | {metrics.get('cv_auc_mean', 'N/A'):.4f} |
| CV AUC Std | {metrics.get('cv_auc_std', 'N/A'):.4f} |

"""

        # Feature Importance
        if feature_importance is not None:
            doc += """## Feature Importance

The following features were identified as most important for model predictions:

### Top 20 Features

| Rank | Feature | Importance |
|------|---------|------------|
"""
            for idx, row in feature_importance.head(20).iterrows():
                doc += f"| {idx + 1} | {row['feature']} | {row['importance']:.6f} |\n"

            doc += "\n"

        # Model Usage
        doc += f"""## Model Usage

### Loading the Model

```python
from ml_banking_pipeline.scoring import CustomerScorer

# Initialize scorer
scorer = CustomerScorer('{self.product_name}')

# Load trained model
scorer.load_model('path/to/model/directory')
```

### Scoring Customers

```python
import pandas as pd

# Load customer data
customer_data = pd.read_csv('customer_data.csv')

# Score customers
scores = scorer.score_customers(customer_data)

# Get top prospects
top_customers = scorer.get_top_customers(
    scores,
    top_deciles=[9, 10]  # Top 20% of customers
)
```

## Data Requirements

### Required Features

The model requires the following types of features:

- **Customer Demographics**: Age, tenure, business type, etc.
- **Account Information**: Balance, account age, number of accounts
- **Transaction History**: Volume, frequency, average amounts
- **Product Holdings**: Current products and services
- **Risk Metrics**: Credit score, overdrafts, payment history

### Feature Engineering

All features are automatically preprocessed including:

- Missing value imputation
- Categorical encoding
- Feature scaling
- Feature selection

## Model Interpretation

### AUC Score

The Area Under the ROC Curve (AUC) of **{metrics.get('auc', 'N/A'):.4f}** indicates
{'strong' if metrics.get('auc', 0) > 0.8 else 'good' if metrics.get('auc', 0) > 0.7 else 'moderate'}
predictive performance. This means the model can effectively distinguish between customers
likely and unlikely to adopt {self.product_name.replace('_', ' ')}.

### Score Deciles

Customers are divided into 10 deciles based on their propensity scores:

- **Decile 10** (Top 10%): Highest propensity customers
- **Decile 9-10** (Top 20%): High propensity segment
- **Decile 7-10** (Top 40%): Above average propensity
- **Decile 1-3** (Bottom 30%): Low propensity segment

## Recommendations

### Target Audience

Focus marketing and sales efforts on:

1. **Decile 10 customers**: Highest conversion potential
2. **Decile 9 customers**: Strong prospects
3. **Decile 8 customers**: Good prospects for targeted campaigns

### Campaign Strategy

- Prioritize outreach to top decile customers
- Customize messaging based on customer features
- Monitor conversion rates by decile to optimize targeting

## Model Monitoring

### Performance Tracking

The model's performance should be monitored regularly:

- Track AUC on new data monthly
- Alert if AUC drops by more than 0.05
- Review feature importance for drift
- Retrain model quarterly or when performance degrades

### Validation

Model validation includes:

- Train/test split evaluation
- {metrics.get('cv_auc_mean', 5)}-fold cross-validation
- Minimum performance thresholds
- Business metric alignment

## Version History

| Version | Date | AUC | Notes |
|---------|------|-----|-------|
| 1.0 | {metadata.get('training_date', 'N/A')[:10]} | {metrics.get('auc', 'N/A'):.4f} | Initial model |

## Contact

For questions or issues with this model, contact the Data Science team.

---

*This documentation was automatically generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

        return doc

    def generate_training_report(
        self,
        data_summary: Dict[str, Any],
        metrics: Dict[str, Any],
        feature_importance: Optional[pd.DataFrame],
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate training report.

        Args:
            data_summary: Summary of training data
            metrics: Model performance metrics
            feature_importance: Feature importance DataFrame
            output_path: Optional path to save report

        Returns:
            Report as markdown string
        """
        doc = f"""# Model Training Report: {self.product_name.replace('_', ' ').title()}

**Training Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Data Summary

- **Total Samples:** {data_summary.get('num_rows', 'N/A'):,}
- **Number of Features:** {data_summary.get('num_columns', 'N/A')}
- **Target Variable:** {data_summary.get('target_variable', 'N/A')}
- **Positive Rate:** {data_summary.get('target_proportion', 0):.2%}

### Missing Values

"""
        missing_values = data_summary.get('missing_values', {})
        if missing_values:
            doc += "| Feature | Missing Count |\n|---------|---------------|\n"
            for feature, count in sorted(missing_values.items(), key=lambda x: x[1], reverse=True)[:10]:
                if count > 0:
                    doc += f"| {feature} | {count} |\n"
        else:
            doc += "No missing values found.\n"

        doc += f"""

## Model Performance

| Metric | Value |
|--------|-------|
| AUC | {metrics.get('auc', 'N/A'):.4f} |
| Accuracy | {metrics.get('accuracy', 'N/A'):.4f} |
| Precision | {metrics.get('precision', 'N/A'):.4f} |
| Recall | {metrics.get('recall', 'N/A'):.4f} |
| F1 Score | {metrics.get('f1', 'N/A'):.4f} |
| CV AUC Mean | {metrics.get('cv_auc_mean', 'N/A'):.4f} |
| CV AUC Std | {metrics.get('cv_auc_std', 'N/A'):.4f} |

"""

        if feature_importance is not None:
            doc += """## Top 15 Important Features

| Rank | Feature | Importance |
|------|---------|------------|
"""
            for idx, row in feature_importance.head(15).iterrows():
                doc += f"| {idx + 1} | {row['feature']} | {row['importance']:.6f} |\n"

        doc += "\n---\n*Report generated automatically*\n"

        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                f.write(doc)
            self.logger.info(f"Training report saved to {output_path}")

        return doc
