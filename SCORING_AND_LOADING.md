# Model Scoring and PostgreSQL Loading

This guide explains how to score customers with multiple models and load the results into a monthly partitioned PostgreSQL table.

## Overview

The scoring and loading pipeline:
1. Scores customers for multiple banking products using trained models
2. Combines all scores into a single CSV file (one row per customer)
3. Loads the scores into a monthly partitioned PostgreSQL table

## Table Structure

The `customer_model_scores` table stores scores for all products with monthly partitions:

```sql
customer_model_scores
├── customer_id (VARCHAR) - Primary Key
├── score_date (DATE) - When scoring was performed
├── score_month (DATE) - First day of month (partition key)
├── business_checking_score (NUMERIC)
├── business_checking_decile (INTEGER)
├── credit_card_score (NUMERIC)
├── credit_card_decile (INTEGER)
├── commercial_loan_score (NUMERIC)
├── commercial_loan_decile (INTEGER)
├── ... (more products)
├── created_at (TIMESTAMP)
└── updated_at (TIMESTAMP)
```

## Setup

### 1. Create the PostgreSQL Table

Run the SQL script to create the partitioned table:

```bash
psql -U your_user -d your_database -f sql/create_score_tables.sql
```

This will:
- Create the parent table `customer_model_scores`
- Set up monthly partitioning
- Create partitions for the next 12 months
- Create a view `customer_latest_scores` for quick access to latest scores
- Add necessary indexes and triggers

### 2. Install Required Python Packages

Ensure you have the required packages installed:

```bash
pip install pandas sqlalchemy psycopg2-binary
```

## Usage

### Batch Score Multiple Products

Score multiple products and load results to PostgreSQL:

```bash
python batch_score_and_load.py \
  --products business_checking credit_card commercial_loan \
  --model-dirs saved_models/business_checking_20250127 \
              saved_models/credit_card_20250127 \
              saved_models/commercial_loan_20250127
```

### Command-Line Options

```bash
python batch_score_and_load.py --help
```

**Required Arguments:**
- `--products`: List of product names to score
- `--model-dirs`: List of model directories (must match order of products)

**Optional Arguments:**
- `--sample-data`: Use sample data instead of database for scoring
- `--output-csv PATH`: Custom path for output CSV (default: auto-generated)
- `--no-load-db`: Skip loading to PostgreSQL (only save CSV)
- `--score-date YYYY-MM-DD`: Specify score date (default: today)

### Examples

**Score with sample data and save to specific CSV:**
```bash
python batch_score_and_load.py \
  --products business_checking \
  --model-dirs saved_models/business_checking_20250127 \
  --sample-data \
  --output-csv my_scores.csv
```

**Score and save CSV only (don't load to database):**
```bash
python batch_score_and_load.py \
  --products business_checking credit_card \
  --model-dirs saved_models/business_checking_20250127 \
              saved_models/credit_card_20250127 \
  --no-load-db
```

**Score with custom date:**
```bash
python batch_score_and_load.py \
  --products business_checking \
  --model-dirs saved_models/business_checking_20250127 \
  --score-date 2025-01-15
```

## Programmatic Usage

You can also use the scoring and loading functionality in your Python code:

```python
from utils import DatabaseConnector, ConfigLoader
from scoring import ScoreLoader, CustomerScorer
from data import DataCollector

# Initialize
config_loader = ConfigLoader()
db_config = config_loader.get_database_config()
db_connector = DatabaseConnector(db_config)
db_connector.connect()

# Score customers for a product
collector = DataCollector(db_connector, config_loader, 'business_checking')
df_score = collector.collect_scoring_data()

scorer = CustomerScorer('business_checking')
scorer.load_model('saved_models/business_checking_20250127')
scores_df = scorer.score_customers(df_score)

# Combine scores from multiple products
all_scores = {
    'business_checking': scores_df1,
    'credit_card': scores_df2,
    'commercial_loan': scores_df3
}

# Load to PostgreSQL
loader = ScoreLoader(db_connector)
combined_df = loader.prepare_scores_for_loading(all_scores)
loader.save_to_csv(combined_df, 'combined_scores.csv')
loader.load_from_dataframe(combined_df, create_partition=True)
```

## Querying Scores

### Get Latest Scores for All Customers

```sql
SELECT * FROM customer_latest_scores;
```

### Get Scores for Specific Customers

```sql
SELECT *
FROM customer_latest_scores
WHERE customer_id IN ('CUST001', 'CUST002', 'CUST003');
```

### Get All Scores for a Specific Month

```sql
SELECT *
FROM customer_model_scores
WHERE score_month = '2025-01-01'
ORDER BY business_checking_score DESC;
```

### Get High-Scoring Customers for Multiple Products

```sql
SELECT
    customer_id,
    business_checking_score,
    credit_card_score,
    commercial_loan_score
FROM customer_latest_scores
WHERE business_checking_decile >= 8
  AND credit_card_decile >= 8
ORDER BY business_checking_score DESC;
```

## Partition Management

### View Existing Partitions

```sql
SELECT
    tablename,
    schemaname
FROM pg_tables
WHERE tablename LIKE 'customer_model_scores_%'
ORDER BY tablename;
```

### Create Partition for a Specific Month

```sql
SELECT create_monthly_partition('2025-06-01'::DATE);
```

### Drop Old Partitions

To remove old data, you can drop partitions:

```sql
-- Drop partition for January 2024
DROP TABLE IF EXISTS customer_model_scores_2024_01;
```

## Monitoring

Check the load status:

```python
from utils import DatabaseConnector, ConfigLoader
from scoring import ScoreLoader

config_loader = ConfigLoader()
db_config = config_loader.get_database_config()
db_connector = DatabaseConnector(db_config)
db_connector.connect()

loader = ScoreLoader(db_connector)

# Get scores for a specific month
scores = loader.get_scores_for_month(year=2025, month=1)
print(f"Total customers scored in Jan 2025: {len(scores)}")

# Get latest scores for specific customers
latest = loader.get_latest_scores(
    customer_ids=['CUST001', 'CUST002']
)
print(latest)
```

## Output Format

The CSV output contains one row per customer with all model scores:

```csv
customer_id,business_checking_score,business_checking_decile,credit_card_score,credit_card_decile,score_date,score_month
CUST001,0.856234,10,0.723456,9,2025-01-27,2025-01-01
CUST002,0.634521,7,0.891234,10,2025-01-27,2025-01-01
CUST003,0.423789,5,0.567890,6,2025-01-27,2025-01-01
```

## Best Practices

1. **Regular Scoring**: Schedule the batch scoring pipeline to run monthly or as needed
2. **Partition Management**: Create new partitions in advance and drop old ones to manage storage
3. **Incremental Loading**: The loader automatically handles upserts (deletes + inserts) for the same customer_id and score_month
4. **Backup CSV Files**: Always keep the CSV files as backup before loading to PostgreSQL
5. **Monitor Performance**: Use indexes and partition pruning for efficient queries

## Troubleshooting

### "Partition does not exist" Error

The script automatically creates partitions, but if you see this error:
```sql
SELECT create_monthly_partition('2025-01-01'::DATE);
```

### "Table does not exist" Error

Run the table creation script:
```bash
psql -U your_user -d your_database -f sql/create_score_tables.sql
```

### Connection Issues

Check your database configuration in `config/database.yaml`:
```yaml
database:
  type: postgresql
  host: localhost
  port: 5432
  username: your_user
  password: your_password
  database: your_database
```

## Adding New Products

To add a new product to the scoring table:

1. Edit `sql/create_score_tables.sql` and add columns:
   ```sql
   new_product_score NUMERIC(10, 6),
   new_product_decile INTEGER,
   ```

2. Re-run the ALTER TABLE command or recreate the table

3. Score the new product and load:
   ```bash
   python batch_score_and_load.py \
     --products new_product \
     --model-dirs saved_models/new_product_20250127
   ```

The system will automatically create appropriately named columns based on the product name.
