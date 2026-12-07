CREATE DATABASE telco_churn;
USE telco_churn;
RENAME TABLE `wa_fn-usec_-telco-customer-churn`
TO customers;

SELECT 
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS churn_rate_pct
FROM customers;

SELECT 
    Contract,
    COUNT(*) AS total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END) * 100, 2) AS churn_pct
FROM customers
GROUP BY Contract
ORDER BY churn_pct DESC;
SELECT 
    ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue_lost
FROM customers
WHERE Churn = 'Yes';

SELECT 
    CASE 
        WHEN tenure <= 12  THEN '0-12 months'
        WHEN tenure <= 24  THEN '13-24 months'
        WHEN tenure <= 48  THEN '25-48 months'
        ELSE '48+ months'
    END AS tenure_band,
    COUNT(*) AS total,
    ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END) * 100, 2) AS churn_pct
FROM customers
GROUP BY tenure_band
ORDER BY churn_pct DESC;

SELECT PaymentMethod, COUNT(*) AS total,
    ROUND(AVG(CASE WHEN Churn='Yes' THEN 1.0 ELSE 0 END)*100,2) AS churn_pct
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_pct DESC;

