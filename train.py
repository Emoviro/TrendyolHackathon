
import yaml
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_processor import load_and_preprocess_sessions, create_features
from src.model import LightGBMModel, XGBoostModel
import numpy as np
from typing import List, Dict, Any
from sklearn.metrics import roc_auc_score
import optuna

class ParticipantVisibleError(Exception):
    pass

def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    # ... (score function implementation)
    # (Same as before)
    # Validate input data
    if row_id_column_name not in solution.columns or row_id_column_name not in submission.columns:
        raise ParticipantVisibleError(f"Row ID column '{row_id_column_name}' not found in both dataframes")
    
    if "prediction" not in submission.columns:
        raise ParticipantVisibleError("Submission must contain a 'prediction' column")
    
    if "ordered_items" not in solution.columns or "clicked_items" not in solution.columns:
        raise ParticipantVisibleError("Solution must contain 'ordered_items' and 'clicked_items' columns")
    
    if "all_items" not in solution.columns:
        raise ParticipantVisibleError("Solution must contain 'all_items' column")
    
    # Process submission: expand predictions into lists
    submission_dict = {}
    for _, row in submission.iterrows():
        session_id = row[row_id_column_name]
        
        # Split predictions and strip whitespace
        predictions = [p.strip() for p in row["prediction"].split()]
        
        # Remove duplicates while preserving order
        seen = set()
        unique_predictions = []
        for pred in predictions:
            if pred not in seen:
                seen.add(pred)
                unique_predictions.append(pred)
        
        submission_dict[session_id] = unique_predictions
    
    # Calculate AUC for each session
    ordered_aucs = []
    clicked_aucs = []
    
    for _, row in solution.iterrows():
        session_id = row[row_id_column_name]
        
        # Skip if session not in submission
        if session_id not in submission_dict:
            continue
            
        predictions = submission_dict[session_id]
        
        # Get all ground truth items
        all_items = []
        if isinstance(row["all_items"], str) and row["all_items"].strip():
            all_items = [item.strip() for item in row["all_items"].split()]
        
        # Check if the set of predicted and ground truth items are exactly the same
        predicted_set = set(predictions)
        gt_set = set(all_items)
        
        if predicted_set != gt_set:
            missing_in_predictions = gt_set - predicted_set
            extra_in_predictions = predicted_set - gt_set
            
            error_msg = f"Session {session_id}: predicted and ground truth item sets must be exactly the same."
            if missing_in_predictions:
                error_msg += f" Missing from predictions: {list(missing_in_predictions)}."
            if extra_in_predictions:
                error_msg += f" Extra in predictions: {list(extra_in_predictions)}."
            
            raise ParticipantVisibleError(error_msg)
        
        # Process ordered items
        ordered_items = []
        if isinstance(row["ordered_items"], str) and row["ordered_items"].strip():
            ordered_items = [item.strip() for item in row["ordered_items"].split()]
        
        if ordered_items and len(predictions) > 0:
            # Create binary labels and scores for ordered items
            y_true_ordered = []
            y_scores_ordered = []
            
            # Add all predicted items with their ranking scores (higher rank = higher score)
            for i, pred in enumerate(predictions):
                y_true_ordered.append(1 if pred in ordered_items else 0)
                y_scores_ordered.append(len(predictions) - i)  # Higher rank gets higher score
            
            # Only calculate AUC if we have both positive and negative examples
            if len(set(y_true_ordered)) > 1:
                try:
                    ordered_auc = roc_auc_score(y_true_ordered, y_scores_ordered)
                    ordered_aucs.append(ordered_auc)
                except ValueError:
                    # In case of any AUC calculation issues, skip this session
                    pass
        
        # Process clicked items
        clicked_items = []
        if isinstance(row["clicked_items"], str) and row["clicked_items"].strip():
            clicked_items = [item.strip() for item in row["clicked_items"].split()]
        
        if clicked_items and len(predictions) > 0:
            # Create binary labels and scores for clicked items
            y_true_clicked = []
            y_scores_clicked = []
            
            # Add all predicted items with their ranking scores (higher rank = higher score)
            for i, pred in enumerate(predictions):
                y_true_clicked.append(1 if pred in clicked_items else 0)
                y_scores_clicked.append(len(predictions) - i)  # Higher rank gets higher score
            
            # Only calculate AUC if we have both positive and negative examples
            if len(set(y_true_clicked)) > 1:
                try:
                    clicked_auc = roc_auc_score(y_true_clicked, y_scores_clicked)
                    clicked_aucs.append(clicked_auc)
                except ValueError:
                    # In case of any AUC calculation issues, skip this session
                    pass
    
    # Calculate mean AUCs
    ordered_auc = np.mean(ordered_aucs) if ordered_aucs else 0.5
    clicked_auc = np.mean(clicked_aucs) if clicked_aucs else 0.5
    
    # Final score is the weighted mean of ordered and clicked AUC
    final_score = 0.7 * ordered_auc + 0.3 * clicked_auc
    
    return final_score

# ... (Global variables remain the same)

def objective_lgbm(trial: optuna.Trial) -> float:
    # ... (lgbm_params remain the same)
    lgbm_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'max_depth': trial.suggest_int('max_depth', 5, 20),
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
        'random_state': 42,
        'n_jobs': 4,
        'verbose': -1,
    }

    model_ordered = LightGBMModel(params=lgbm_params)
    model_ordered.train(X_train_GLOBAL, y_ordered_train_GLOBAL, X_val_GLOBAL, y_ordered_val_GLOBAL)

    model_clicked = LightGBMModel(params=lgbm_params)
    model_clicked.train(X_train_GLOBAL, y_clicked_train_GLOBAL, X_val_GLOBAL, y_clicked_val_GLOBAL)

    val_predictions_ordered = model_ordered.predict_proba(X_val_GLOBAL)[:, 1]
    val_predictions_clicked = model_clicked.predict_proba(X_val_GLOBAL)[:, 1]

    val_results = val_original_data_GLOBAL.copy()
    val_results['prediction_score'] = 0.7 * val_predictions_ordered + 0.3 * val_predictions_clicked

    # Simplified and robust DataFrame creation
    def create_submission_data(group):
        ranked_items = group.sort_values('prediction_score', ascending=False)['content_id_hashed'].tolist()
        ordered_items = group[group['ordered'] == 1]['content_id_hashed'].tolist()
        clicked_items = group[group['clicked'] == 1]['content_id_hashed'].tolist()
        all_items = group['content_id_hashed'].tolist()
        return pd.Series({
            'prediction': ' '.join(ranked_items),
            'ordered_items': ' '.join(ordered_items),
            'clicked_items': ' '.join(clicked_items),
            'all_items': ' '.join(all_items)
        })

    submission_data = val_results.groupby('session_id').apply(create_submission_data).reset_index()
    
    solution_df = submission_data[['session_id', 'ordered_items', 'clicked_items', 'all_items']]
    submission_df = submission_data[['session_id', 'prediction']]

    return score(solution_df, submission_df, "session_id")

def objective_xgb(trial: optuna.Trial) -> float:
    # ... (xgb_params remain the same)
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'use_label_encoder': False,
        'seed': 42
    }

    model_ordered = XGBoostModel(params=xgb_params)
    model_ordered.train(X_train_GLOBAL, y_ordered_train_GLOBAL, X_val_GLOBAL, y_ordered_val_GLOBAL)

    model_clicked = XGBoostModel(params=xgb_params)
    model_clicked.train(X_train_GLOBAL, y_clicked_train_GLOBAL, X_val_GLOBAL, y_clicked_val_GLOBAL)

    val_predictions_ordered = model_ordered.predict_proba(X_val_GLOBAL)[:, 1]
    val_predictions_clicked = model_clicked.predict_proba(X_val_GLOBAL)[:, 1]

    val_results = val_original_data_GLOBAL.copy()
    val_results['prediction_score'] = 0.7 * val_predictions_ordered + 0.3 * val_predictions_clicked

    # Simplified and robust DataFrame creation
    def create_submission_data(group):
        ranked_items = group.sort_values('prediction_score', ascending=False)['content_id_hashed'].tolist()
        ordered_items = group[group['ordered'] == 1]['content_id_hashed'].tolist()
        clicked_items = group[group['clicked'] == 1]['content_id_hashed'].tolist()
        all_items = group['content_id_hashed'].tolist()
        return pd.Series({
            'prediction': ' '.join(ranked_items),
            'ordered_items': ' '.join(ordered_items),
            'clicked_items': ' '.join(clicked_items),
            'all_items': ' '.join(all_items)
        })

    submission_data = val_results.groupby('session_id').apply(create_submission_data).reset_index()
    
    solution_df = submission_data[['session_id', 'ordered_items', 'clicked_items', 'all_items']]
    submission_df = submission_data[['session_id', 'prediction']]

    return score(solution_df, submission_df, "session_id")


def main():
    """
    Main function to train and evaluate the recommendation model using Optuna for hyperparameter tuning.
    """
    print("--- Starting Training Script ---")
    global X_GLOBAL, y_ordered_GLOBAL, y_clicked_GLOBAL, X_train_GLOBAL, \
           y_ordered_train_GLOBAL, y_clicked_train_GLOBAL, X_val_GLOBAL, \
           y_ordered_val_GLOBAL, y_clicked_val_GLOBAL, val_original_data_GLOBAL, \
           feature_columns_GLOBAL

    # --- Load Configuration ---
    print("--- Loading Configuration ---")
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    data_path = config.get('data_path', 'data')

    # --- Load and Preprocess Data ---
    print("--- Loading and Preprocessing Data ---")
    train_lazy_df, train_log_dfs = load_and_preprocess_sessions(data_path, file_type="train")

    # --- Creating Features ---
    print("--- Creating Features ---")
    train_df = create_features(train_lazy_df, train_log_dfs, train_df_pd=train_lazy_df.collect().to_pandas())
    train_pd_df = train_df.to_pandas()

    # --- Splitting Data ---
    print("--- Splitting Data ---")
    feature_columns = [col for col in train_pd_df.columns if col not in ['session_id', 'user_id_hashed', 'content_id_hashed', 'ordered', 'clicked']]
    available_features = [col for col in feature_columns if col in train_pd_df.columns and pd.api.types.is_numeric_dtype(train_pd_df[col])]
    
    X_GLOBAL = train_pd_df[available_features]
    y_ordered_GLOBAL = train_pd_df['ordered']
    y_clicked_GLOBAL = train_pd_df['clicked']

    session_ids = train_pd_df['session_id'].unique()
    train_session_ids, val_session_ids = train_test_split(session_ids, test_size=0.2, random_state=42)

    train_mask = train_pd_df['session_id'].isin(train_session_ids)
    val_mask = train_pd_df['session_id'].isin(val_session_ids)

    X_train_GLOBAL = X_GLOBAL[train_mask]
    y_ordered_train_GLOBAL = y_ordered_GLOBAL[train_mask]
    y_clicked_train_GLOBAL = y_clicked_GLOBAL[train_mask]
    X_val_GLOBAL = X_GLOBAL[val_mask]
    y_ordered_val_GLOBAL = y_ordered_GLOBAL[val_mask]
    y_clicked_val_GLOBAL = y_clicked_GLOBAL[val_mask]

    val_original_data_GLOBAL = train_pd_df.loc[val_mask, ['session_id', 'content_id_hashed', 'ordered', 'clicked']]
    feature_columns_GLOBAL = available_features

    # --- Optuna Study for LightGBM ---
    print("--- Starting Optuna Study for LightGBM ---")
    study_lgbm = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study_lgbm.optimize(objective_lgbm, n_trials=20, timeout=600)

    # --- Optuna Study for XGBoost ---
    print("--- Starting Optuna Study for XGBoost ---")
    study_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study_xgb.optimize(objective_xgb, n_trials=20, timeout=600)

    # --- Training Final Models ---
    print("--- Training Final Models ---")
    lgbm_params = study_lgbm.best_trial.params
    xgb_params = study_xgb.best_trial.params

    lgbm_ordered = LightGBMModel(params=lgbm_params)
    lgbm_ordered.train(X_train_GLOBAL, y_ordered_train_GLOBAL, X_val_GLOBAL, y_ordered_val_GLOBAL)
    lgbm_clicked = LightGBMModel(params=lgbm_params)
    lgbm_clicked.train(X_train_GLOBAL, y_clicked_train_GLOBAL, X_val_GLOBAL, y_clicked_val_GLOBAL)

    xgb_ordered = XGBoostModel(params=xgb_params)
    xgb_ordered.train(X_train_GLOBAL, y_ordered_train_GLOBAL, X_val_GLOBAL, y_ordered_val_GLOBAL)
    xgb_clicked = XGBoostModel(params=xgb_params)
    xgb_clicked.train(X_train_GLOBAL, y_clicked_train_GLOBAL, X_val_GLOBAL, y_clicked_val_GLOBAL)

    # --- Saving Models ---
    print("--- Saving Models ---")
    joblib.dump(lgbm_ordered, 'models/model_lgbm_ordered.pkl')
    joblib.dump(lgbm_clicked, 'models/model_lgbm_clicked.pkl')
    joblib.dump(xgb_ordered, 'models/model_xgb_ordered.pkl')
    joblib.dump(xgb_clicked, 'models/model_xgb_clicked.pkl')
    print("--- Training Script Finished ---")
if __name__ == "__main__":
    main()
