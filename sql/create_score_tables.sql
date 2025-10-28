-- Create monthly partitioned table for model scores
-- This table stores customer scores from all models with monthly partitions

-- Create the parent table
CREATE TABLE IF NOT EXISTS customer_model_scores (
    customer_id VARCHAR(50) NOT NULL,
    score_date DATE NOT NULL,
    score_month DATE NOT NULL,  -- First day of the month for partitioning

    -- Model scores (add more columns as you add more products)
    business_checking_score NUMERIC(10, 6),
    business_checking_decile INTEGER,

    credit_card_score NUMERIC(10, 6),
    credit_card_decile INTEGER,

    commercial_loan_score NUMERIC(10, 6),
    commercial_loan_decile INTEGER,

    personal_loan_score NUMERIC(10, 6),
    personal_loan_decile INTEGER,

    savings_account_score NUMERIC(10, 6),
    savings_account_decile INTEGER,

    -- Metadata
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (customer_id, score_month)
) PARTITION BY RANGE (score_month);

-- Create indexes on the parent table
CREATE INDEX IF NOT EXISTS idx_customer_scores_score_date ON customer_model_scores(score_date);
CREATE INDEX IF NOT EXISTS idx_customer_scores_customer_id ON customer_model_scores(customer_id);

-- Function to create monthly partitions automatically
CREATE OR REPLACE FUNCTION create_monthly_partition(partition_date DATE)
RETURNS void AS $$
DECLARE
    partition_name TEXT;
    start_date DATE;
    end_date DATE;
BEGIN
    -- Calculate partition boundaries
    start_date := DATE_TRUNC('month', partition_date);
    end_date := start_date + INTERVAL '1 month';

    -- Generate partition name (e.g., customer_model_scores_2025_01)
    partition_name := 'customer_model_scores_' || TO_CHAR(start_date, 'YYYY_MM');

    -- Create partition if it doesn't exist
    IF NOT EXISTS (
        SELECT 1 FROM pg_tables
        WHERE tablename = partition_name
    ) THEN
        EXECUTE format(
            'CREATE TABLE %I PARTITION OF customer_model_scores
             FOR VALUES FROM (%L) TO (%L)',
            partition_name,
            start_date,
            end_date
        );

        RAISE NOTICE 'Created partition: %', partition_name;
    ELSE
        RAISE NOTICE 'Partition % already exists', partition_name;
    END IF;
END;
$$ LANGUAGE plpgsql;

-- Create partitions for the next 12 months
DO $$
DECLARE
    i INTEGER;
    partition_date DATE;
BEGIN
    FOR i IN 0..11 LOOP
        partition_date := DATE_TRUNC('month', CURRENT_DATE) + (i || ' months')::INTERVAL;
        PERFORM create_monthly_partition(partition_date);
    END LOOP;
END;
$$;

-- Create a view for the latest scores per customer
CREATE OR REPLACE VIEW customer_latest_scores AS
SELECT DISTINCT ON (customer_id)
    customer_id,
    score_date,
    business_checking_score,
    business_checking_decile,
    credit_card_score,
    credit_card_decile,
    commercial_loan_score,
    commercial_loan_decile,
    personal_loan_score,
    personal_loan_decile,
    savings_account_score,
    savings_account_decile,
    created_at
FROM customer_model_scores
ORDER BY customer_id, score_date DESC, created_at DESC;

-- Create a trigger to update the updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_customer_model_scores_updated_at
    BEFORE UPDATE ON customer_model_scores
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Grant permissions (adjust as needed)
-- GRANT SELECT, INSERT, UPDATE ON customer_model_scores TO your_app_user;
-- GRANT SELECT ON customer_latest_scores TO your_app_user;

COMMENT ON TABLE customer_model_scores IS 'Monthly partitioned table storing model scores for all customers and products';
COMMENT ON COLUMN customer_model_scores.score_month IS 'First day of the month, used for partitioning';
COMMENT ON COLUMN customer_model_scores.score_date IS 'Actual date when the scoring was performed';
