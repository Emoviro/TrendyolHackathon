import yaml
import joblib
import pandas as pd
import numpy as np
from src.data_processor import load_and_preprocess_sessions, create_features
from src.model import LightGBMModel, XGBoostModel

def main():
    """
    Main function to generate predictions for the test set using an ensemble of models.
    """
    # --- Load Configuration ---
    print("Loading configuration...")
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    submission_path = 'submission.csv'

    # --- Load Models ---
    print("Loading final models...")
    lgbm_ordered = joblib.load('models/model_lgbm_ordered.pkl')
    lgbm_clicked = joblib.load('models/model_lgbm_clicked.pkl')
    xgb_ordered = joblib.load('models/model_xgb_ordered.pkl')
    xgb_clicked = joblib.load('models/model_xgb_clicked.pkl')
    print("Final models loaded successfully.")

    # --- Load and Preprocess Test Data ---
    print("Loading and preprocessing test data...")
    # Pass the data path from the config file
    data_path = config.get('data_path', 'data')
    test_lazy_df, test_log_dfs = load_and_preprocess_sessions(data_path, file_type="test")
    test_df = create_features(test_lazy_df, test_log_dfs)
    test_df = test_df.to_pandas()

    # --- Generate Recommendations ---
    print("Generating recommendations for the test set...")
    predictions = []

    for session_id, group in test_df.groupby('session_id'):
        # Predictions from LightGBM
        lgbm_preds_ordered = lgbm_ordered.predict_proba(group)[:, 1]
        lgbm_preds_clicked = lgbm_clicked.predict_proba(group)[:, 1]

        # Predictions from XGBoost
        xgb_preds_ordered = xgb_ordered.predict_proba(group)[:, 1]
        xgb_preds_clicked = xgb_clicked.predict_proba(group)[:, 1]

        # Average predictions for each target
        avg_preds_ordered = (lgbm_preds_ordered + xgb_preds_ordered) / 2
        avg_preds_clicked = (lgbm_preds_clicked + xgb_preds_clicked) / 2

        # Combine averaged predictions
        combined_probabilities = 0.7 * avg_preds_ordered + 0.3 * avg_preds_clicked
        
        group_with_scores = group.copy()
        group_with_scores['prediction_score'] = combined_probabilities
        
        ranked_items = group_with_scores.sort_values(by='prediction_score', ascending=False)['content_id_hashed'].tolist()
        
        predictions.append({
            'session_id': session_id,
            'prediction': ' '.join(ranked_items)
        })

    # --- Save Submission File ---
    submission_df = pd.DataFrame(predictions)
    print(f"Saving submission file to {submission_path}...")
    submission_df.to_csv(submission_path, index=False)
    print("Submission file saved successfully.")
    print("\n--- Top 5 Rows of Submission ---")
    print(submission_df.head())
    print("---------------------------------")

if __name__ == "__main__":
    main()