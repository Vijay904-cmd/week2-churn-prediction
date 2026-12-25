import sys
import joblib
import numpy as np
import pandas as pd


def add_features(data):
    d = data.copy()
    d['TotalCharges'] = pd.to_numeric(d['TotalCharges'], errors='coerce')
    d['TotalCharges'] = d['TotalCharges'].fillna(d['TotalCharges'].median())
    d['tenure_group'] = pd.cut(
        d['tenure'], bins=[-1, 12, 24, 48, 72],
        labels=['0-1yr', '1-2yr', '2-4yr', '4-6yr']
    ).astype(str)
    d['avg_spend_per_month'] = d['TotalCharges'] / np.maximum(d['tenure'], 1)
    service_cols = [
        'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    d['num_services'] = sum((d[col] == 'Yes').astype(int) for col in service_cols if col in d.columns)
    d['is_mtm_echeck'] = (
        (d['Contract'] == 'Month-to-month') & (d['PaymentMethod'] == 'Electronic check')
    ).astype(int)
    return d


def main():
    input_csv = sys.argv[1] if len(sys.argv) > 1 else 'new_customers_sample.csv'
    output_csv = sys.argv[2] if len(sys.argv) > 2 else 'predictions.csv'

    artifact = joblib.load('churn_model_pipeline.joblib')
    model, threshold = artifact['model'], artifact['threshold']

    raw_df = pd.read_csv(input_csv)
    fe_df = add_features(raw_df)
    drop_cols = [c for c in ['customerID', 'Churn', 'Churn_Binary'] if c in fe_df.columns]
    X_new = fe_df.drop(columns=drop_cols)

    probs = model.predict_proba(X_new)[:, 1]
    preds = (probs >= threshold).astype(int)

    out_df = raw_df.copy()
    out_df['churn_probability'] = np.round(probs, 4)
    out_df['predicted_churn'] = np.where(preds == 1, 'Yes', 'No')
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(out_df)} predictions to {output_csv}")


if __name__ == '__main__':
    main()