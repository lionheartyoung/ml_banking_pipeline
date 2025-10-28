# SQL Query Templates

This directory contains SQL query templates for each banking product.

## How to Use

1. **Customize the queries** to match your database schema
2. Update table names, column names, and join conditions
3. Ensure the training query includes the target variable
4. Ensure the scoring query excludes the target variable
5. Test queries in your database before running the pipeline

## Query Types

- **training_data**: Queries for model training (include target variable)
- **scoring_data**: Queries for scoring new customers (exclude target variable)

## Required Elements

Each training query should:
- Select customer_id as the primary key
- Include all feature columns
- Include the target variable (defined in products.yaml)
- Filter for relevant customer segments
- Ensure data quality (no future leakage, appropriate time windows)

Each scoring query should:
- Have the same features as the training query
- Exclude the target variable
- Filter for customers eligible for scoring (typically those without the product)

## Example Products

Template queries are provided for:
- Business Checking
- Credit Card
- Commercial Loan
- Wire Transfers
- Remote Deposit Capture (RDC)
- Positive Pay
- ACH Services

For other products, duplicate and modify an existing template.
