import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

def process_temporal_features(df: pd.DataFrame, decay_rate: float = 0.05) -> pd.DataFrame:
    """
    Processes temporal features from the timestamp column, including time-decayed weight.
    """
    print("Processing temporal features...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Time-decayed weight
    max_timestamp = df['timestamp'].max()
    df['days_diff'] = (max_timestamp - df['timestamp']).dt.total_seconds() / (24 * 3600)
    df['weight'] = np.exp(-decay_rate * df['days_diff'])
    df.drop(columns=['days_diff'], inplace=True)

    # Extract time-based features
    df['hour_of_day'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['year'] = df['timestamp'].dt.year

    print("Temporal features processed successfully.")
    return df

def get_last_session_items(df: pd.DataFrame, max_gap_minutes: int = 30) -> dict:
    """
    Identifies the last session for each user and returns the items in that session.

    A session is defined as a sequence of interactions where the time between
    consecutive events is less than `max_gap_minutes`.

    Args:
        df (pd.DataFrame): The input DataFrame with user_id, product_id, and timestamp.
        max_gap_minutes (int): The maximum time gap in minutes to define a session break.

    Returns:
        dict: A dictionary mapping each user_id to a list of product_ids from their last session.
    """
    print(f"Identifying last session items (session gap: {max_gap_minutes} minutes)...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by=['user_id', 'timestamp'])
    
    # Calculate the time difference between consecutive events for each user
    df['time_diff'] = df.groupby('user_id')['timestamp'].diff().dt.total_seconds() / 60
    
    # A new session starts if the time difference is greater than the max gap
    df['session_id'] = (df['time_diff'] > max_gap_minutes).cumsum()
    
    # Get the last session for each user
    last_session_df = df.groupby('user_id')['session_id'].transform('max')
    df_last_session = df[df['session_id'] == last_session_df]
    
    # Create the final dictionary
    last_session_items = df_last_session.groupby('user_id')['product_id'].apply(list).to_dict()
    
    print("Last session items identified successfully.")
    return last_session_items

def process_content_features(content_metadata_df: pd.DataFrame) -> pd.DataFrame:
    """
    Processes content metadata to create features for content-based recommendations.
    """
    print("Processing content features...")
    content_features = content_metadata_df.copy()

    # Handle categorical features
    for col in ['level1_category_name', 'level2_category_name', 'leaf_category_name']:
        if col in content_features.columns:
            content_features[col] = content_features[col].astype('category')

    # Handle 'cv_tags' using TF-IDF
    if 'cv_tags' in content_features.columns:
        content_features['cv_tags'] = content_features['cv_tags'].fillna('')
        # Join tags back into a single string for TF-IDF
        content_features['cv_tags_str'] = content_features['cv_tags'].apply(lambda x: ' '.join(x.split('|')) if isinstance(x, str) else '')
        
        tfidf_vectorizer = TfidfVectorizer(max_features=1000) # Limit features to 1000 to manage memory
        tfidf_matrix = tfidf_vectorizer.fit_transform(content_features['cv_tags_str'])
        
        # Create a DataFrame from the sparse TF-IDF matrix
        # We will not convert to dense array here to save memory
        # Instead, we will store the sparse matrix or process it further
        # For now, let's just drop the original cv_tags and cv_tags_str
        content_features.drop(columns=['cv_tags', 'cv_tags_str'], inplace=True)
        # You might want to return tfidf_matrix separately or integrate it differently
        # For now, we'll assume it's handled by the model directly or through other means
        # For the purpose of combining features, we will not add it directly to content_features_df
        # as it's a sparse matrix and merging it directly can be problematic.
        # This will require changes in the model to handle sparse features.
        # For now, we will just ensure the content_features_df is created without the dense TF-IDF.
        # If the model needs these features, they will need to be passed separately or handled within the model.
        print("TF-IDF matrix for cv_tags generated (sparse). Not directly merged into content_features_df to save memory.")

    # Handle numerical features (e.g., attribute_type_count, total_attribute_option_count, merchant_count, filterable_label_count)
    # Ensure they are numeric and fill NaNs if necessary
    numerical_cols = ['attribute_type_count', 'total_attribute_option_count', 'merchant_count', 'filterable_label_count']
    for col in numerical_cols:
        if col in content_features.columns:
            content_features[col] = pd.to_numeric(content_features[col], errors='coerce').fillna(0) # Fill NaN with 0 or mean/median

    # Drop original content_creation_date if not used directly as a feature
    if 'content_creation_date' in content_features.columns:
        content_features.drop(columns=['content_creation_date'], inplace=True)

    print("Content features processed.")
    return content_features

def process_user_features(user_metadata_df: pd.DataFrame) -> pd.DataFrame:
    """
    Processes user metadata to create features.
    """
    print("Processing user features...")
    user_features = user_metadata_df.copy()

    # Handle categorical features like gender
    if 'user_gender' in user_features.columns:
        user_features = pd.concat([user_features, pd.get_dummies(user_features['user_gender'], prefix='user_gender')], axis=1)
        user_features.drop(columns=['user_gender'], inplace=True)

    # Handle numerical features like birth year and tenure
    numerical_cols = ['user_birth_year', 'user_tenure_in_days']
    for col in numerical_cols:
        if col in user_features.columns:
            user_features[col] = pd.to_numeric(user_features[col], errors='coerce').fillna(0) # Fill NaN with 0 or mean/median

    print("User features processed.")
    return user_features

def process_content_log_features(content_log_df: pd.DataFrame, group_col: str, prefix: str) -> pd.DataFrame:
    """
    Aggregates content log data to create item-level features.
    """
    print(f"Processing {prefix} content log features...")
    # Ensure product_id is the grouping column
    if 'product_id' not in content_log_df.columns:
        raise ValueError("'product_id' column not found in content log DataFrame.")

    # Aggregate numerical columns
    numerical_cols = content_log_df.select_dtypes(include=np.number).columns.tolist()
    if 'timestamp' in numerical_cols:
        numerical_cols.remove('timestamp') # Remove timestamp if it's numeric

    agg_funcs = {col: ['sum', 'mean', 'max'] for col in numerical_cols if col != group_col}
    
    if agg_funcs:
        aggregated_df = content_log_df.groupby(group_col).agg(agg_funcs).reset_index()
        aggregated_df.columns = [group_col] + [f'{prefix}_{col[0]}_{col[1]}' for col in aggregated_df.columns[1:]]
    else:
        aggregated_df = content_log_df[[group_col]].drop_duplicates()

    print(f"{prefix} content log features processed.")
    return aggregated_df

def process_user_log_features(user_log_df: pd.DataFrame, group_col: str, prefix: str) -> pd.DataFrame:
    """
    Aggregates user log data to create user-level features.
    """
    print(f"Processing {prefix} user log features...")
    # Ensure user_id is the grouping column
    if 'user_id' not in user_log_df.columns:
        raise ValueError("'user_id' column not found in user log DataFrame.")

    # Aggregate numerical columns
    numerical_cols = user_log_df.select_dtypes(include=np.number).columns.tolist()
    if 'timestamp' in numerical_cols:
        numerical_cols.remove('timestamp') # Remove timestamp if it's numeric

    agg_funcs = {col: ['sum', 'mean', 'max'] for col in numerical_cols if col != group_col}

    if agg_funcs:
        aggregated_df = user_log_df.groupby(group_col).agg(agg_funcs).reset_index()
        aggregated_df.columns = [group_col] + [f'{prefix}_{col[0]}_{col[1]}' for col in aggregated_df.columns[1:]]
    else:
        aggregated_df = user_log_df[[group_col]].drop_duplicates()

    print(f"{prefix} user log features processed.")
    return aggregated_df

def combine_features(interactions_df: pd.DataFrame, all_data: dict) -> pd.DataFrame:
    """
    Combines interaction data with all other processed features.
    """
    print("Combining all features...")
    merged_df = interactions_df.copy()

    # Merge content features
    if 'content_metadata' in all_data:
        content_features_df = process_content_features(all_data['content_metadata'])
        merged_df = pd.merge(merged_df, content_features_df, on='product_id', how='left')

    # Merge user features
    if 'user_metadata' in all_data:
        user_features_df = process_user_features(all_data['user_metadata'])
        merged_df = pd.merge(merged_df, user_features_df, on='user_id', how='left')

    # Merge content log features
    if 'content_price_rate_review' in all_data:
        merged_df = pd.merge(merged_df, process_content_log_features(all_data['content_price_rate_review'], 'product_id', 'content_price_rate_review'), on='product_id', how='left')
    if 'content_search_log' in all_data:
        merged_df = pd.merge(merged_df, process_content_log_features(all_data['content_search_log'], 'product_id', 'content_search'), on='product_id', how='left')
    if 'content_sitewide_log' in all_data:
        merged_df = pd.merge(merged_df, process_content_log_features(all_data['content_sitewide_log'], 'product_id', 'content_sitewide'), on='product_id', how='left')
    if 'content_top_terms_log' in all_data:
        merged_df = pd.merge(merged_df, process_content_log_features(all_data['content_top_terms_log'], 'product_id', 'content_top_terms'), on='product_id', how='left')

    # Merge user log features
    if 'user_fashion_search_log' in all_data:
        merged_df = pd.merge(merged_df, process_user_log_features(all_data['user_fashion_search_log'], 'user_id', 'user_fashion_search'), on='user_id', how='left')
    if 'user_fashion_sitewide_log' in all_data:
        merged_df = pd.merge(merged_df, process_user_log_features(all_data['user_fashion_sitewide_log'], 'user_id', 'user_fashion_sitewide'), on='user_id', how='left')
    if 'user_search_log' in all_data:
        merged_df = pd.merge(merged_df, process_user_log_features(all_data['user_search_log'], 'user_id', 'user_search'), on='user_id', how='left')
    if 'user_sitewide_log' in all_data:
        merged_df = pd.merge(merged_df, process_user_log_features(all_data['user_sitewide_log'], 'user_id', 'user_sitewide'), on='user_id', how='left')
    if 'user_top_terms_log' in all_data:
        merged_df = pd.merge(merged_df, process_user_log_features(all_data['user_top_terms_log'], 'user_id', 'user_top_terms'), on='user_id', how='left')

    print("All features combined successfully.")
    return merged_df

def prepare_data_for_lightgbm(interactions_df: pd.DataFrame, all_data: dict, num_negative_samples: int = 5) -> pd.DataFrame:
    """
    Prepares data for LightGBM by generating negative samples and combining all features.

    Args:
        interactions_df (pd.DataFrame): The main interactions DataFrame.
        all_data (dict): Dictionary containing all loaded dataframes.
        num_negative_samples (int): Number of negative samples to generate per positive interaction.

    Returns:
        pd.DataFrame: DataFrame ready for LightGBM training.
    """
    print(f"Preparing data for LightGBM with {num_negative_samples} negative samples per positive interaction...")
    
    # Ensure all necessary features are combined
    df_combined = combine_features(interactions_df, all_data)

    # Create positive samples (target = 1)
    positive_samples = df_combined.copy()
    positive_samples['target'] = 1

    print("Starting negative sample generation...")
    # Generate negative samples (target = 0)
    negative_samples = []
    all_product_ids = df_combined['product_id'].unique()
    
    # For each user, sample items they did NOT interact with
    user_interacted_items = interactions_df.groupby('user_id')['product_id'].apply(set).to_dict()

    for user_id, interacted_items in user_interacted_items.items():
        non_interacted_items = list(set(all_product_ids) - interacted_items)
        
        # Sample negative items
        if len(non_interacted_items) > 0:
            sampled_negative_items = np.random.choice(non_interacted_items, 
                                                      min(len(non_interacted_items), num_negative_samples * len(interacted_items)), 
                                                      replace=False)
            for item_id in sampled_negative_items:
                # Create a dummy row for negative sample. We'll merge features later.
                negative_samples.append({'user_id': user_id, 'product_id': item_id, 'target': 0})

    negative_samples_df = pd.DataFrame(negative_samples)
    print("Negative sample generation complete.")

    print("Combining positive and negative samples...")
    # Combine positive and negative samples
    full_dataset = pd.concat([positive_samples, negative_samples_df], ignore_index=True)

    # Merge features for negative samples (positive samples already have features)
    # This is a simplified merge. In a real scenario, you might need to re-engineer features
    # for negative samples based on their user_id and product_id.
    # For now, we'll re-combine all features for the full dataset.
    full_dataset = combine_features(full_dataset, all_data)

    # Drop original interaction columns if they are not features for LightGBM
    # Keep only relevant features and target
    columns_to_keep = [col for col in full_dataset.columns if col not in 
                       ['timestamp', 'clicked', 'ordered', 'added_to_cart', 'added_to_fav', 'session_id']]
    full_dataset = full_dataset[columns_to_keep]

    # Handle potential NaN values introduced by merges (e.g., for new negative samples)
    # Fill NaNs with 0 or a suitable placeholder for numerical features
    # For categorical features, you might need a different strategy (e.g., new category 'unknown')
    for col in full_dataset.columns:
        if full_dataset[col].dtype == 'object':
            full_dataset[col] = full_dataset[col].fillna('unknown')
        else:
            full_dataset[col] = full_dataset[col].fillna(0)

    print("Data preparation for LightGBM complete.")
    return full_dataset