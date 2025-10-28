-- Business Checking Training Data Query Template
-- Customize this query based on your database schema

SELECT
    c.customer_id,
    c.customer_age,
    c.customer_tenure_months,
    c.primary_business_type,
    c.annual_revenue,
    c.num_employees,

    -- Account features
    a.total_deposit_balance,
    a.num_accounts,
    a.account_age_days,

    -- Transaction features
    t.total_transactions_3m,
    t.avg_transaction_amount_3m,
    t.total_deposit_amount_3m,
    t.total_withdrawal_amount_3m,
    t.num_business_transactions_3m,

    -- Product usage features
    p.num_products,
    p.has_savings,
    p.has_credit_card,
    p.has_loan,

    -- Risk features
    r.credit_score,
    r.num_overdrafts_12m,
    r.avg_balance_12m,

    -- Target variable (1 = has business checking, 0 = does not have)
    CASE
        WHEN bc.account_id IS NOT NULL THEN 1
        ELSE 0
    END AS has_business_checking

FROM customers c
LEFT JOIN accounts a ON c.customer_id = a.customer_id
LEFT JOIN transactions_summary t ON c.customer_id = t.customer_id
LEFT JOIN product_holdings p ON c.customer_id = p.customer_id
LEFT JOIN risk_metrics r ON c.customer_id = r.customer_id
LEFT JOIN business_checking_accounts bc ON c.customer_id = bc.customer_id

WHERE c.is_active = 1
  AND c.customer_type IN ('BUSINESS', 'COMMERCIAL')
  AND a.account_open_date >= DATEADD(month, -24, GETDATE())

ORDER BY c.customer_id;
