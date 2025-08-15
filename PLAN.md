# Model Development Plan for Ecommerce Datathon

## Objective
To build a highly accurate machine learning model that predicts user clicks and orders within search sessions, optimizing for the weighted AUC metric as defined by the datathon.

## Phases and Detailed Steps

### Phase 1: Data Preparation and Feature Engineering

**Goal:** Efficiently load, clean, and transform raw data into a rich set of features suitable for machine learning models.

1.  **Efficient Data Loading with Polars:**
    *   Utilize `pl.scan_parquet()` for lazy loading of all `.parquet` files (`train_sessions`, `test_sessions`, `content_metadata`, `content_price_rate_review_data`, `content_search_log`, `content_sitewide_log`, `content_top_terms_log`, `term_search_log`, `user_metadata`, `user_search_log`, `user_sitewide_log`, `user_top_terms_log`, `user_fashion_search_log`, `user_fashion_sitewide_log`).
    *   Apply `predicate pushdown` and `column selection` early in the query plan to minimize memory usage and speed up processing.
    *   Ensure `ts_hour`, `update_date`, `date`, and `content_creation_date` columns are correctly cast to datetime/date types.

2.  **Feature Engineering - Session-level Features:**
    *   **From `train_sessions.parquet` and `test_sessions.parquet`:**
        *   Time-based features: Day of week, hour of day, time since session start (if applicable).
        *   Session length (number of interactions).
        *   Number of unique search terms per session.
        *   Number of unique content IDs per session.
    *   **Aggregations from other logs (joined with sessions on `session_id`, `user_id_hashed`, `content_id_hashed`, and time-based keys):**
        *   For each `content_id_hashed` within a session:
            *   Aggregated `total_search_impression`, `total_search_click` from `content_search_log`.
            *   Aggregated `total_click`, `total_cart`, `total_fav`, `total_order` from `content_sitewide_log`.
            *   Average/max/min `original_price`, `selling_price`, `discounted_price`, `content_review_count`, `content_rate_avg` from `content_price_rate_review_data`.
        *   For each `user_id_hashed` within a session:
            *   Aggregated `total_search_impression`, `total_search_click` from `user_search_log`.
            *   Aggregated `total_click`, `total_cart`, `total_fav`, `total_order` from `user_sitewide_log`.
            *   Aggregated `total_search_impression`, `total_search_click` from `user_fashion_search_log`.
            *   Aggregated `total_click`, `total_cart`, `total_fav`, `total_order` from `user_fashion_sitewide_log`.
            *   User's historical average/sum of clicks, orders, carts, favs.
            *   User's historical average/sum of search impressions/clicks.

3.  **Feature Engineering - User-level Features (Static/Slowly Changing):**
    *   From `user_metadata.parquet`: `user_gender`, `user_birth_year`, `user_tenure_in_days`.
    *   Consider creating age from `user_birth_year`.

4.  **Feature Engineering - Content-level Features (Static/Slowly Changing):**
    *   From `content_metadata.parquet`: `level1_category_name`, `level2_category_name`, `leaf_category_name`, `attribute_type_count`, `total_attribute_option_count`, `merchant_count`, `filterable_label_count`, `content_creation_date`, `cv_tags`.
    *   Time since content creation.

5.  **Categorical Feature Encoding:**
    *   Apply appropriate encoding techniques (e.g., One-Hot Encoding for low cardinality, Target Encoding or CatBoost Encoding for high cardinality) to categorical features like `level1_category_name`, `level2_category_name`, `leaf_category_name`, `user_gender`, `search_term_normalized`.

### Phase 2: Model Development and Training

**Goal:** Train robust machine learning models to predict `clicked` and `ordered` probabilities.

1.  **Model Choice:**
    *   Start with `LightGBM` as a strong gradient boosting model, building upon the benchmark.
    *   Consider training two separate models: one for `clicked` and one for `ordered`, given the different weights in the final score.

2.  **Hyperparameter Tuning:**
    *   Perform systematic hyperparameter tuning for LightGBM using techniques like `GridSearchCV`, `RandomizedSearchCV`, or `Optuna` to find optimal parameters for AUC.

3.  **Cross-Validation Strategy:**
    *   Implement a time-aware cross-validation strategy (e.g., `TimeSeriesSplit` or custom splitting based on `ts_hour`) to ensure the model generalizes well to future data.
    *   Validate performance on the `ordered` and `clicked` AUC metrics.

4.  **Training:**
    *   Train the optimized LightGBM models on the engineered features.

### Phase 3: Evaluation and Submission

**Goal:** Evaluate model performance accurately and generate predictions in the required format.

1.  **Local Evaluation:**
    *   Utilize the provided `trendyol_metric_group_auc.py` script to calculate the weighted AUC score on the validation set.
    *   Monitor both `clicked` AUC and `ordered` AUC separately.

2.  **Prediction Generation:**
    *   Use the trained models to predict probabilities for `clicked` and `ordered` for each `content_id_hashed` within each `session_id` in the `test_sessions.parquet`.
    *   Rank `content_id_hashed` within each session based on these probabilities (potentially a weighted sum of click and order probabilities, or separate rankings combined).
    *   Format the predictions into the space-separated string as required for `submission.csv`.

### Phase 4: Iterative Improvement and Advanced Techniques (if time permits)

**Goal:** Continuously improve model performance.

1.  **Error Analysis:** Analyze misclassifications and low-performing sessions to identify areas for further feature engineering or model adjustments.
2.  **Ensemble Methods:** Experiment with ensembling multiple models (e.g., different seeds, different feature sets, different model types like XGBoost, CatBoost) to boost performance.
3.  **Feature Importance Analysis:** Use feature importance from LightGBM to understand which features contribute most to predictions and guide further feature engineering.
4.  **More Complex Models:** If significant gains are still needed, explore more advanced models or deep learning approaches, especially for sequential data.

This plan provides a structured approach to developing a high-performing model for the datathon. I will proceed with Phase 1, starting with efficient data loading and initial feature engineering.
