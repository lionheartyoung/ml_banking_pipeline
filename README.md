# ML Banking Pipeline

A comprehensive, production-ready machine learning pipeline for building propensity models for banking products.

## Features

- **Multiple Banking Products**: Support for Business Checking, Credit Card, Commercial Loan, Wires, RDC, Positive Pay, and ACH
- **End-to-End Pipeline**: Data collection, feature engineering, model training, validation, scoring, and monitoring
- **Flexible Data Sources**: Works with multiple databases (PostgreSQL, MySQL, SQL Server, Oracle, Snowflake)
- **Multiple Model Types**: LightGBM, XGBoost, Random Forest
- **Automated Feature Engineering**: Handles missing values, encoding, scaling, and feature selection
- **Model Validation**: Built-in validation with configurable thresholds
- **Performance Monitoring**: Track AUC curves and other metrics over time
- **Automatic Documentation**: Generates comprehensive model documentation
- **Production Ready**: Modular architecture, logging, error handling

## Architecture

```
ml_banking_pipeline/
├── config/              # Configuration files
│   ├── products.yaml    # Product definitions
│   ├── model_config.yaml # Model parameters
│   ├── database.yaml    # Database configuration
│   └── queries/         # SQL query templates
├── data/                # Data collection module
├── features/            # Feature engineering
├── models/              # Model training
├── scoring/             # Customer scoring
├── monitoring/          # Performance tracking
├── documentation/       # Auto-documentation
├── utils/               # Shared utilities
├── saved_models/        # Trained models
└── outputs/             # Logs and scores
```

## Installation

### Prerequisites

- Python 3.8+
- Database credentials (PostgreSQL, MySQL, SQL Server, Oracle, or Snowflake)

### Setup

1. Clone or download the repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure database credentials:
```bash
# Option 1: Environment variables
export DB_USERNAME="your_username"
export DB_PASSWORD="your_password"

# Option 2: Update config/database.yaml directly
```

4. Customize SQL queries:
   - Edit files in `config/queries/` to match your database schema
   - See `config/queries/README.md` for guidance

## Quick Start

### Training a Model

Train a model using sample data (no database required):

```bash
python train_pipeline.py business_checking --sample-data
```

Train with actual database:

```bash
python train_pipeline.py business_checking
```

Train with specific model type:

```bash
python train_pipeline.py credit_card --model-type xgboost
```

### Scoring Customers

Score customers using sample data:

```bash
python score_pipeline.py business_checking \
  --model-dir saved_models/business_checking \
  --sample-data
```

Score with actual database and filter top customers:

```bash
python score_pipeline.py credit_card \
  --model-dir saved_models/credit_card \
  --top-deciles 9 10 \
  --output-file outputs/scores/top_credit_card_prospects.csv
```

## Usage Examples

### 1. Train All Product Models

```bash
#!/bin/bash
# train_all.sh

for product in business_checking credit_card commercial_loan wires rdc positive_pay ach
do
  echo "Training model for $product..."
  python train_pipeline.py $product --sample-data
done
```

### 2. Python API Usage

#### Training

```python
from train_pipeline import train_model

# Train a model
output_dir = train_model(
    product_name='business_checking',
    model_type='lightgbm',
    use_sample_data=True
)

print(f"Model saved to: {output_dir}")
```

#### Scoring

```python
from score_pipeline import score_customers

# Score customers
output_file = score_customers(
    product_name='business_checking',
    model_dir='saved_models/business_checking',
    use_sample_data=True,
    top_deciles=[9, 10]  # Top 20%
)

print(f"Scores saved to: {output_file}")
```

#### Custom Workflow

```python
from utils import ConfigLoader, DatabaseConnector, setup_logger
from data import DataCollector
from features import FeatureEngineer
from models import ModelTrainer
from scoring import CustomerScorer
from monitoring import PerformanceMonitor
from documentation import DocumentationGenerator

# Setup
logger = setup_logger('custom_pipeline')
config_loader = ConfigLoader()

# Load configurations
product_config = config_loader.get_product('business_checking')
model_config = config_loader.get_model_config()
db_config = config_loader.get_database_config()

# Collect data
db_connector = DatabaseConnector(db_config)
db_connector.connect()

collector = DataCollector(db_connector, config_loader, 'business_checking')
df_train = collector.collect_training_data()

# Feature engineering
engineer = FeatureEngineer(
    model_config['feature_engineering'],
    product_config['target_variable']
)
df_transformed = engineer.fit_transform(df_train)

# Train model
trainer = ModelTrainer(model_config, 'business_checking', product_config['target_variable'])
model, metrics = trainer.train(df_transformed, model_type='lightgbm')

# Validate
if trainer.validate_model():
    print("Model passed validation!")

    # Save
    trainer.save('saved_models/business_checking')
    engineer.save('saved_models/business_checking')

    # Generate documentation
    doc_gen = DocumentationGenerator('business_checking')
    doc_gen.generate_model_documentation(
        'saved_models/business_checking',
        'saved_models/business_checking/DOCUMENTATION.md'
    )

# Score new customers
df_score = collector.collect_scoring_data()

scorer = CustomerScorer('business_checking')
scorer.load_model('saved_models/business_checking')
scores = scorer.score_customers(df_score)

top_customers = scorer.get_top_customers(scores, top_deciles=[9, 10])
print(f"Top {len(top_customers)} customers identified")

# Monitor performance
monitor = PerformanceMonitor('business_checking', model_config)

# If you have actual outcomes to compare
X_test = df_transformed.drop(columns=['has_business_checking', 'customer_id'])
y_test = df_transformed['has_business_checking']
y_pred = model.predict_proba(X_test)[:, 1]

metrics = monitor.evaluate_predictions(y_test, y_pred)
monitor.generate_performance_report(y_test, y_pred, 'outputs/reports')
```

## Configuration

### Adding New Products

Edit `config/products.yaml`:

```yaml
products:
  my_new_product:
    description: "My New Product Propensity Model"
    target_variable: "has_my_product"
    queries:
      training_data: "queries/my_product_training.sql"
      scoring_data: "queries/my_product_scoring.sql"
    model_type: "classification"
    evaluation_metrics:
      - "auc"
      - "precision"
      - "recall"
```

Create SQL queries in `config/queries/`:
- `my_product_training.sql` (with target variable)
- `my_product_scoring.sql` (without target variable)

### Model Hyperparameters

Edit `config/model_config.yaml` to adjust:
- Model parameters (LightGBM, XGBoost, Random Forest)
- Train/test split ratios
- Feature engineering settings
- Validation thresholds
- Monitoring settings

### Database Configuration

Edit `config/database.yaml`:

```yaml
database:
  type: "postgresql"
  host: "your-host.com"
  port: 5432
  database: "banking_db"
  schema: "analytics"
  username: "${DB_USERNAME}"
  password: "${DB_PASSWORD}"
```

Supported databases:
- PostgreSQL
- MySQL
- SQL Server
- Oracle
- Snowflake

## Pipeline Outputs

### Training Pipeline

After training, the following files are generated in `saved_models/{product_name}/`:

- `model.pkl` - Trained model
- `feature_engineer.pkl` - Fitted feature preprocessors
- `metadata.json` - Model metadata and version info
- `metrics.json` - Performance metrics
- `feature_importance.csv` - Feature importance rankings
- `MODEL_DOCUMENTATION.md` - Comprehensive model documentation
- `TRAINING_REPORT.md` - Training summary report
- `performance_reports/` - ROC curves, precision-recall curves, etc.

### Scoring Pipeline

Scoring generates a CSV file with:

- `customer_id` - Customer identifier
- `propensity_score` - Probability (0-1)
- `score_decile` - Decile rank (1-10)
- `product` - Product name
- `score_date` - Scoring date
- `model_version` - Model version used

## Performance Monitoring

### Tracking Model Performance

```python
from monitoring import PerformanceMonitor

monitor = PerformanceMonitor('business_checking', model_config)

# Evaluate predictions
metrics = monitor.evaluate_predictions(y_true, y_pred_proba)

# Generate visualizations
monitor.plot_roc_curve(y_true, y_pred_proba, 'outputs/roc_curve.png')
monitor.plot_precision_recall_curve(y_true, y_pred_proba, 'outputs/pr_curve.png')
monitor.plot_score_distribution(y_pred_proba, y_true, 'outputs/distribution.png')

# Track over time
monitor.save_history('outputs/performance_history.csv')

# Generate comprehensive report
monitor.generate_performance_report(y_true, y_pred_proba, 'outputs/reports')
```

### Automated Alerts

The monitoring system automatically alerts when:
- AUC drops by more than the configured threshold (default: 0.05)
- Performance degrades significantly

Configure in `config/model_config.yaml`:

```yaml
monitoring:
  alert_auc_drop_threshold: 0.05
  performance_report_frequency: "monthly"
```

## Best Practices

### 1. Data Quality

- Ensure SQL queries don't include future information (no data leakage)
- Use appropriate time windows for features
- Handle missing values appropriately
- Validate target variable distribution

### 2. Model Training

- Use sample data for development and testing
- Start with LightGBM (fast and effective)
- Monitor cross-validation scores
- Check feature importance for business logic
- Ensure models pass validation thresholds

### 3. Model Deployment

- Document model versions and changes
- Track performance over time
- Retrain regularly (quarterly recommended)
- Monitor for concept drift
- A/B test new model versions

### 4. Scoring

- Score regularly (monthly recommended)
- Focus on top deciles for campaigns
- Track conversion rates by decile
- Adjust targeting based on results

## Troubleshooting

### Database Connection Issues

```python
from utils import DatabaseConnector

db_connector = DatabaseConnector(db_config)
if db_connector.test_connection():
    print("Connection successful!")
else:
    print("Connection failed. Check credentials and network.")
```

### Missing SQL Queries

If SQL query files don't exist, the pipeline will generate sample data automatically for testing.

### Low Model Performance

- Check data quality and target distribution
- Adjust feature engineering settings
- Try different model types
- Add more relevant features
- Increase training data size

### Memory Issues

For large datasets:
- Use database query filters to reduce data size
- Adjust `fetch_size` in database config
- Use feature selection to reduce dimensionality

## Development

### Project Structure

- `utils/` - Configuration, logging, database connectivity
- `data/` - Data collection and management
- `features/` - Feature engineering and preprocessing
- `models/` - Model training and validation
- `scoring/` - Customer scoring
- `monitoring/` - Performance tracking
- `documentation/` - Auto-documentation generation

### Adding New Features

1. Extend `FeatureEngineer` class in `features/engineer.py`
2. Add configuration in `config/model_config.yaml`
3. Update SQL queries to include new features

### Adding New Model Types

1. Add model class import in `models/trainer.py`
2. Add configuration in `config/model_config.yaml`
3. Implement in `_train_model()` method

## License

This project is provided as-is for educational and commercial use.

## Support

For issues, questions, or contributions, please contact the development team.

## Changelog

### Version 1.0.0 (Current)
- Initial release
- Support for 7 banking products
- 3 model types (LightGBM, XGBoost, Random Forest)
- Complete training and scoring pipelines
- Performance monitoring and documentation
- Multi-database support

---

**Built for production ML workflows in banking and financial services.**
