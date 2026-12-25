# Telco Customer Churn Prediction Report

## 1. Objective & Dataset
Predicted customer churn using the Telco Customer Churn dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`). A 20% stratified test set was held out before any preprocessing or modeling.

## 2. Feature Engineering & Pipeline
Added four domain features inside a reproducible `ColumnTransformer` + `Pipeline`:
- `tenure_group` (0-1yr, 1-2yr, 2-4yr, 4-6yr)
- `avg_spend_per_month` (`TotalCharges / max(tenure, 1)`)
- `num_services` (count of subscribed services)
- `is_mtm_echeck` (month-to-month contract + electronic check indicator)

## 3. Model Comparison (5-Fold Cross-Validation)
| Model | CV ROC-AUC | CV F1 |
| :--- | :---: | :---: |
| **XGBoost (Tuned)** | **0.8483** | **0.6327** |
| Random Forest (Tuned) | 0.8467 | 0.6315 |
| Logistic Regression | 0.8462 | 0.6276 |

## 4. Final Held-Out Test Set Results
- **Selected Model:** XGBoost (Tuned)
- **Chosen Threshold (for >=75% Recall):** `0.5603` (Precision: `0.5522`)
- **Test ROC-AUC:** `0.8460`
- **Test F1 Score:** `0.6298`

## 5. Artifacts Generated
- `churn_model_pipeline.joblib` — saved best pipeline & threshold
- `predict_new.py` — inference script for new customer data
- `predictions.csv` — 20 sample customer churn predictions
- `eda_5_charts.png`, `model_roc_comparison.png`, `final_confusion_matrix.png`'n---'Sumitted for Week 2 Day % review.
