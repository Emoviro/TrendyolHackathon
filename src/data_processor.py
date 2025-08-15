import polars as pl
import pandas as pd
import os
import joblib
import numpy as np

def load_and_preprocess_sessions(data_path, file_type="train"):
    """
    Loads session data and joins with content metadata and price data.
    Uses lazy loading for efficiency.
    """
    if file_type == "train":
        sessions_df = pl.scan_parquet(f"{data_path}/train_sessions.parquet")
    elif file_type == "test":
        sessions_df = pl.scan_parquet(f"{data_path}/test_sessions.parquet")
    else:
        raise ValueError("file_type must be 'train' or 'test'")

    content_metadata = pl.scan_parquet(f"{data_path}/content_metadata.parquet")
    content_price_data = pl.scan_parquet(f"{data_path}/content_price_rate_review_data.parquet")
    user_metadata = pl.scan_parquet(f"{data_path}/user_metadata.parquet")
    
    # Load all log files
    content_search_log = pl.scan_parquet(f"{data_path}/content_search_log.parquet")
    content_sitewide_log = pl.scan_parquet(f"{data_path}/content_sitewide_log.parquet")
    content_top_terms_log = pl.scan_parquet(f"{data_path}/content_top_terms_log.parquet")
    term_search_log = pl.scan_parquet(f"{data_path}/term_search_log.parquet")
    user_fashion_search_log = pl.scan_parquet(f"{data_path}/user_fashion_search_log.parquet")
    user_fashion_sitewide_log = pl.scan_parquet(f"{data_path}/user_fashion_sitewide_log.parquet")
    user_search_log = pl.scan_parquet(f"{data_path}/user_search_log.parquet")
    user_sitewide_log = pl.scan_parquet(f"{data_path}/user_sitewide_log.parquet")
    user_top_terms_log = pl.scan_parquet(f"{data_path}/user_top_terms_log.parquet")

    # Cast ts_hour and update_date to Date for joining
    sessions_df = sessions_df.with_columns(pl.col("ts_hour").cast(pl.Date).alias("ts_date"))
    content_price_data = content_price_data.with_columns(pl.col("update_date").cast(pl.Date).alias("ts_date"))

    # Join with content metadata
    sessions_df = sessions_df.join(content_metadata, on="content_id_hashed", how="left")

    # Join with content price data
    sessions_df = sessions_df.join(content_price_data, on=["content_id_hashed", "ts_date"], how="left")
    sessions_df = sessions_df.join(user_metadata, on="user_id_hashed", how="left")

    return sessions_df, {
        "content_search_log": content_search_log,
        "content_sitewide_log": content_sitewide_log,
        "content_top_terms_log": content_top_terms_log,
        "term_search_log": term_search_log,
        "user_fashion_search_log": user_fashion_search_log,
        "user_fashion_sitewide_log": user_fashion_sitewide_log,
        "user_search_log": user_search_log,
        "user_sitewide_log": user_sitewide_log,
        "user_top_terms_log": user_top_terms_log,
    }

def create_features(df, log_dfs, train_df_pd=None):
    """
    Creates basic features from the joined DataFrame.
    This is a placeholder for more advanced feature engineering.
    """
    df = df.with_columns([
        # Time-based features
        pl.col("ts_hour").dt.hour().alias("hour_of_day"),
        pl.col("ts_hour").dt.weekday().alias("day_of_week"),
        pl.col("ts_hour").dt.day().alias("day_of_month"),
        pl.col("ts_hour").dt.week().alias("week_of_year"),
        pl.col("ts_hour").dt.month().alias("month_of_year"),
        pl.col("ts_hour").dt.year().alias("year"),

        # New: Time Since Content Creation
        (pl.col("ts_hour").cast(pl.Date) - pl.col("content_creation_date").cast(pl.Date)).dt.total_days().alias("content_age_days"),

        # New: Cyclical Time Features
        (pl.col("ts_hour").dt.hour() * 2 * np.pi / 24).sin().alias("hour_of_day_sin"),
        (pl.col("ts_hour").dt.hour() * 2 * np.pi / 24).cos().alias("hour_of_day_cos"),
        (pl.col("ts_hour").dt.weekday() * 2 * np.pi / 7).sin().alias("day_of_week_sin"),
        (pl.col("ts_hour").dt.weekday() * 2 * np.pi / 7).cos().alias("day_of_week_cos"),
        (pl.col("ts_hour").dt.month() * 2 * np.pi / 12).sin().alias("month_of_year_sin"),
        (pl.col("ts_hour").dt.month() * 2 * np.pi / 12).cos().alias("month_of_year_cos"),

        # Example: Price-related features
        (pl.col("original_price") - pl.col("discounted_price")).alias("price_discount_amount"),
        (pl.col("discounted_price") / pl.col("original_price")).alias("price_discount_ratio"),

        # Example: Interaction features (simple aggregations)
        pl.col("content_review_count").log1p().alias("log_content_review_count"),
        pl.col("content_rate_avg").alias("content_rate_avg"), # Keep as is for now

        # New User-level features
        (pl.lit(2025) - pl.col("user_birth_year")).alias("user_age"), # Assuming current year is 2025 for age calculation
        pl.col("user_tenure_in_days").log1p().alias("log_user_tenure_in_days"),
    ])

    # --- Advanced Feature Engineering from Log Files ---

    # User-level aggregations from user_search_log
    user_search_agg = log_dfs["user_search_log"].group_by("user_id_hashed").agg([
        pl.col("total_search_impression").sum().alias("user_total_search_impression"),
        pl.col("total_search_click").sum().alias("user_total_search_click"),
        pl.col("total_search_click").mean().alias("user_mean_search_click"),
        pl.col("total_search_click").std().alias("user_std_search_click"),
        pl.col("ts_hour").count().alias("user_search_count"),
    ])

    df = df.join(user_search_agg, on="user_id_hashed", how="left")

    # User-level aggregations from user_sitewide_log
    user_sitewide_agg = log_dfs["user_sitewide_log"].group_by("user_id_hashed").agg([
        pl.col("total_click").sum().alias("user_total_sitewide_click"),
        pl.col("total_cart").sum().alias("user_total_sitewide_cart"),
        pl.col("total_fav").sum().alias("user_total_sitewide_fav"),
        pl.col("total_order").sum().alias("user_total_sitewide_order"),
        pl.col("total_order").mean().alias("user_mean_sitewide_order"),
        pl.col("total_order").std().alias("user_std_sitewide_order"),
        pl.col("ts_hour").count().alias("user_sitewide_count"),
    ])

    df = df.join(user_sitewide_agg, on="user_id_hashed", how="left")

    # Content-level aggregations from content_search_log
    content_search_agg = log_dfs["content_search_log"].group_by("content_id_hashed").agg([
        pl.col("total_search_impression").sum().alias("content_total_search_impression"),
        pl.col("total_search_click").sum().alias("content_total_search_click"),
        pl.col("total_search_click").mean().alias("content_mean_search_click"),
        pl.col("total_search_click").std().alias("content_std_search_click"),
        pl.col("date").count().alias("content_search_count"),
    ])

    df = df.join(content_search_agg, on="content_id_hashed", how="left")

    # Content-level aggregations from content_sitewide_log
    content_sitewide_agg = log_dfs["content_sitewide_log"].group_by("content_id_hashed").agg([
        pl.col("total_click").sum().alias("content_total_sitewide_click"),
        pl.col("total_cart").sum().alias("content_total_sitewide_cart"),
        pl.col("total_fav").sum().alias("content_total_sitewide_fav"),
        pl.col("total_order").sum().alias("content_total_sitewide_order"),
        pl.col("total_order").mean().alias("content_mean_sitewide_order"),
        pl.col("total_order").std().alias("content_std_sitewide_order"),
        pl.col("date").count().alias("content_sitewide_count"),
    ])

    df = df.join(content_sitewide_agg, on="content_id_hashed", how="left")

    # --- Interaction Features ---
    df = df.with_columns([
        (pl.col("user_age") * pl.col("content_rate_avg")).alias("user_age_x_content_rate_avg"),
        (pl.col("log_user_tenure_in_days") * pl.col("log_content_review_count")).alias("user_tenure_x_review_count"),
        (pl.col("selling_price") / (pl.col("user_total_sitewide_order") + 1)).alias("price_per_user_order"),
    ])

    # --- Time-based Aggregations ---
    user_sitewide_log_with_date = log_dfs["user_sitewide_log"].with_columns(pl.col("ts_hour").cast(pl.Date).alias("date"))
    user_time_agg = user_sitewide_log_with_date.group_by("user_id_hashed").agg([
        pl.col("total_click").filter(pl.col("date") > (pl.col("date").max() - pl.duration(days=7))).sum().alias("user_clicks_last_7_days"),
        pl.col("total_order").filter(pl.col("date") > (pl.col("date").max() - pl.duration(days=7))).sum().alias("user_orders_last_7_days"),
        pl.col("total_click").filter(pl.col("date") > (pl.col("date").max() - pl.duration(days=30))).sum().alias("user_clicks_last_30_days"),
        pl.col("total_order").filter(pl.col("date") > (pl.col("date").max() - pl.duration(days=30))).sum().alias("user_orders_last_30_days"),
    ])

    df = df.join(user_time_agg, on="user_id_hashed", how="left")

    # Content-level time-based aggregations
    content_sitewide_log_with_date = log_dfs["content_sitewide_log"].with_columns(pl.col("date").cast(pl.Date).alias("date"))
    content_time_agg = content_sitewide_log_with_date.group_by("content_id_hashed").agg([
        pl.col("total_click").filter(pl.col("date") > (pl.col("date").max() - pl.duration(days=7))).sum().alias("content_clicks_last_7_days"),
        pl.col("total_order").filter(pl.col("date") > (pl.col("date").max() - pl.duration(days=7))).sum().alias("content_orders_last_7_days"),
        pl.col("total_click").filter(pl.col("date") > (pl.col("date").max() - pl.duration(days=30))).sum().alias("content_clicks_last_30_days"),
        pl.col("total_order").filter(pl.col("date") > (pl.col("date").max() - pl.duration(days=30))).sum().alias("content_orders_last_30_days"),
    ])

    df = df.join(content_time_agg, on="content_id_hashed", how="left")

    # --- Categorical and Text Feature Engineering ---

    # Collect the DataFrame to perform pandas/scikit-learn operations
    df_pd = df.collect().to_pandas()

    # One-hot encode user_gender
    df_pd['user_gender'] = pd.Categorical(df_pd['user_gender'], categories=['F', 'M', 'X'])
    df_pd = pd.get_dummies(df_pd, columns=['user_gender'], prefix='gender', dummy_na=False)

    # Target encode high-cardinality categorical features
    if train_df_pd is not None:
        for col in ['level1_category_name', 'level2_category_name', 'leaf_category_name']:
            target_mean = train_df_pd.groupby(col)['ordered'].mean()
            df_pd[f'{col}_target_encoded'] = df_pd[col].map(target_mean)
            joblib.dump(target_mean, f'{col}_target_mean.pkl')
    else:
        for col in ['level1_category_name', 'level2_category_name', 'leaf_category_name']:
            target_mean = joblib.load(f'{col}_target_mean.pkl')
            df_pd[f'{col}_target_encoded'] = df_pd[col].map(target_mean)

    # TF-IDF for search_term_normalized
    from sklearn.feature_extraction.text import TfidfVectorizer
    if train_df_pd is not None:
        tfidf_search_term = TfidfVectorizer(max_features=100, stop_words='english')
        tfidf_search_term_features = tfidf_search_term.fit_transform(df_pd['search_term_normalized'].fillna(''))
        joblib.dump(tfidf_search_term, 'tfidf_search_term.pkl')
    else:
        tfidf_search_term = joblib.load('tfidf_search_term.pkl')
        tfidf_search_term_features = tfidf_search_term.transform(df_pd['search_term_normalized'].fillna(''))

    tfidf_search_term_df = pd.DataFrame(tfidf_search_term_features.toarray(), columns=[f'search_term_tfidf_{i}' for i in range(100)])
    df_pd = pd.concat([df_pd, tfidf_search_term_df], axis=1)

    # TF-IDF for cv_tags
    if train_df_pd is not None:
        tfidf_cv_tags = TfidfVectorizer(max_features=100, stop_words='english')
        tfidf_cv_tags_features = tfidf_cv_tags.fit_transform(df_pd['cv_tags'].fillna(''))
        joblib.dump(tfidf_cv_tags, 'tfidf_cv_tags.pkl')
    else:
        tfidf_cv_tags = joblib.load('tfidf_cv_tags.pkl')
        tfidf_cv_tags_features = tfidf_cv_tags.transform(df_pd['cv_tags'].fillna(''))

    tfidf_cv_tags_df = pd.DataFrame(tfidf_cv_tags_features.toarray(), columns=[f'cv_tags_tfidf_{i}' for i in range(100)])
    df_pd = pd.concat([df_pd, tfidf_cv_tags_df], axis=1)

    # Convert back to Polars DataFrame
    df = pl.from_pandas(df_pd)

    # Fill NaN values created by joins with 0 for numerical columns
    # This is important before passing to LightGBM
    numeric_cols = [col for col, dtype in df.collect_schema().items() if dtype in [pl.Int64, pl.Float64]]
    df = df.fill_null(0) # Fill all nulls with 0 for simplicity, can be refined later

    print(f"Type of DataFrame before returning from create_features: {type(df)}")
    return df

if __name__ == "__main__":
    # Example usage:
    print("Loading and preprocessing training data...")
    train_lazy_df, train_log_dfs = load_and_preprocess_sessions(file_type="train")
    train_lazy_df = create_features(train_lazy_df, train_log_dfs)

    # To trigger computation and see results (for debugging/testing)
    # In a real scenario, you would collect only when needed, e.g., before model training
    print("Collecting a small sample of training data...")
    sample_train_df = train_lazy_df.limit(5).collect()
    print(sample_train_df)

    print("\nLoading and preprocessing test data...")
    test_lazy_df, test_log_dfs = load_and_preprocess_sessions(file_type="test")
    test_lazy_df = create_features(test_lazy_df, test_log_dfs)

    print("Collecting a small sample of test data...")
    sample_test_df = test_lazy_df.limit(5).collect()
    print(sample_test_df)

    print("\nData processing script finished.")
