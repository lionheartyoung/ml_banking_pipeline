# Quick Start Guide

Get started with the ML Banking Pipeline in 5 minutes.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Optional: Install as package
pip install -e .
```

## Test with Sample Data (No Database Required)

### 1. Train Your First Model

```bash
python train_pipeline.py business_checking --sample-data
```

This will:
- Generate sample training data
- Build and train a LightGBM model
- Validate the model
- Save the model to `saved_models/business_checking/`
- Generate documentation and performance reports

Expected output:
```
================================================================================
TRAINING PIPELINE COMPLETED SUCCESSFULLY!
================================================================================
Product: business_checking
Model Type: lightgbm
AUC Score: 0.7XXX
Validation: PASSED
Output Directory: saved_models/business_checking
================================================================================
```

### 2. Score Customers

```bash
python score_pipeline.py business_checking \
  --model-dir saved_models/business_checking \
  --sample-data \
  --top-deciles 9 10
```

This will:
- Generate sample customer data
- Load the trained model
- Score all customers
- Filter to top 20% (deciles 9 and 10)
- Save scores to `outputs/scores/`

Expected output:
```
================================================================================
SCORING PIPELINE COMPLETED SUCCESSFULLY!
================================================================================
Product: business_checking
Customers Scored: 1000
Output File: outputs/scores/business_checking_scores_YYYYMMDD_HHMMSS.csv
Score Statistics:
  Mean Score: 0.XXXX
  Median Score: 0.XXXX
================================================================================
```

### 3. Review Results

Check the generated files:

**Model Files** (`saved_models/business_checking/`):
```
model.pkl                      # Trained model
feature_engineer.pkl           # Feature preprocessors
metadata.json                  # Model metadata
metrics.json                   # Performance metrics
feature_importance.csv         # Feature rankings
MODEL_DOCUMENTATION.md         # Full documentation
TRAINING_REPORT.md            # Training summary
performance_reports/          # Visualizations
  ├── roc_curve.png
  ├── precision_recall_curve.png
  └── score_distribution.png
```

**Score Files** (`outputs/scores/`):
```csv
customer_id,propensity_score,score_decile,product,score_date,model_version
1,0.8523,10,business_checking,2024-01-15,2024-01-15T10:30:00
2,0.7891,9,business_checking,2024-01-15,2024-01-15T10:30:00
...
```

## Run Example Script

```bash
python example_usage.py
```

This demonstrates:
- Simple training and scoring
- Custom workflows
- Filtering scored customers
- Performance monitoring
- Training multiple products

## Using Python API

```python
from train_pipeline import train_model
from score_pipeline import score_customers

# Train a model
train_model(
    product_name='business_checking',
    model_type='lightgbm',
    use_sample_data=True
)

# Score customers
score_customers(
    product_name='business_checking',
    model_dir='saved_models/business_checking',
    use_sample_data=True,
    top_deciles=[9, 10]
)
```

## Using with Real Database

### 1. Configure Database

Set environment variables:
```bash
export DB_USERNAME="your_username"
export DB_PASSWORD="your_password"
```

Or edit `config/database.yaml`:
```yaml
database:
  type: "postgresql"
  host: "your-host.com"
  port: 5432
  database: "banking_db"
  username: "your_username"
  password: "your_password"
```

### 2. Customize SQL Queries

Edit query files in `config/queries/` to match your database schema:
- `business_checking_training.sql`
- `business_checking_scoring.sql`

See `config/queries/README.md` for guidance.

### 3. Train with Real Data

```bash
# Remove --sample-data flag to use database
python train_pipeline.py business_checking
```

### 4. Score with Real Data

```bash
python score_pipeline.py business_checking \
  --model-dir saved_models/business_checking \
  --top-deciles 9 10
```

## Train All Products

```bash
# Business Checking
python train_pipeline.py business_checking --sample-data

# Credit Card
python train_pipeline.py credit_card --sample-data

# Commercial Loan
python train_pipeline.py commercial_loan --sample-data

# Wires
python train_pipeline.py wires --sample-data

# RDC (Remote Deposit Capture)
python train_pipeline.py rdc --sample-data

# Positive Pay
python train_pipeline.py positive_pay --sample-data

# ACH
python train_pipeline.py ach --sample-data
```

Or use a script:
```bash
for product in business_checking credit_card commercial_loan wires rdc positive_pay ach
do
  echo "Training $product..."
  python train_pipeline.py $product --sample-data
done
```

## Common Options

### Training Options

```bash
# Specify model type
python train_pipeline.py business_checking --model-type xgboost

# Custom output directory
python train_pipeline.py business_checking --output-dir /path/to/models

# Use sample data
python train_pipeline.py business_checking --sample-data
```

### Scoring Options

```bash
# Top N customers
python score_pipeline.py business_checking \
  --model-dir saved_models/business_checking \
  --top-n 100

# Minimum score threshold
python score_pipeline.py business_checking \
  --model-dir saved_models/business_checking \
  --min-score 0.7

# Specific deciles
python score_pipeline.py business_checking \
  --model-dir saved_models/business_checking \
  --top-deciles 9 10

# Custom output file
python score_pipeline.py business_checking \
  --model-dir saved_models/business_checking \
  --output-file my_scores.csv
```

## Next Steps

1. **Review Documentation**: Check `MODEL_DOCUMENTATION.md` in your model directory
2. **Customize Queries**: Edit SQL files in `config/queries/` for your database
3. **Adjust Parameters**: Modify `config/model_config.yaml` for hyperparameters
4. **Add Products**: Add new products in `config/products.yaml`
5. **Deploy**: Integrate scoring into your production systems
6. **Monitor**: Track model performance over time

## Troubleshooting

**Import errors?**
```bash
pip install -r requirements.txt
```

**Database connection failed?**
```bash
# Test with sample data first
python train_pipeline.py business_checking --sample-data
```

**Low model performance?**
- Check data quality and feature engineering settings in `config/model_config.yaml`
- Try different model types: `--model-type xgboost` or `--model-type random_forest`
- Review feature importance in `feature_importance.csv`

**Need help?**
- Read the full `README.md`
- Check `example_usage.py` for detailed examples
- Review generated documentation files

---

**You're all set! Start building production ML models for banking products.**
