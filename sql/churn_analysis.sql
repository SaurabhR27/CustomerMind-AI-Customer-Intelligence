-- CustomerMind AI: customer analytics SQL examples

-- Overall churn rate
SELECT COUNT(*) AS customers,
       SUM(churned) AS churned_customers,
       ROUND(100.0*SUM(churned)/COUNT(*),2) AS churn_rate_pct
FROM customers;

-- Churn by contract type
SELECT contract_type, COUNT(*) AS customers,
       ROUND(100.0*SUM(churned)/COUNT(*),2) AS churn_rate_pct
FROM customers GROUP BY contract_type ORDER BY churn_rate_pct DESC;

-- Churn by tenure band
SELECT CASE WHEN tenure_months < 12 THEN '0-11 months'
            WHEN tenure_months < 24 THEN '12-23 months'
            WHEN tenure_months < 48 THEN '24-47 months'
            ELSE '48+ months' END AS tenure_band,
       COUNT(*) AS customers,
       ROUND(100.0*SUM(churned)/COUNT(*),2) AS churn_rate_pct
FROM customers GROUP BY tenure_band ORDER BY churn_rate_pct DESC;

-- Service friction by churn outcome
SELECT churned, ROUND(AVG(support_tickets),2) AS avg_support_tickets,
       ROUND(AVG(late_payments),2) AS avg_late_payments,
       ROUND(AVG(monthly_charges),2) AS avg_monthly_charges
FROM customers GROUP BY churned;
