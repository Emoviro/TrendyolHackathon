import pandas as pd

def load_interaction_data(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads interaction data from a Parquet file, renames columns, and assigns weights
    to different interaction types (clicked, ordered, added_to_cart, added_to_fav).

    Args:
        file_path (str): The path to the Parquet file (e.g., train_sessions.parquet).
        engine (str): The engine to use for reading the Parquet file.

    Returns:
        pd.DataFrame: The loaded and processed interaction data.
    """
    print(f"Loading interaction data from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    print("Data loaded successfully.")

    # Rename columns to match our project's conventions
    df.rename(columns={
        'user_id_hashed': 'user_id',
        'content_id_hashed': 'product_id',
        'ts_hour': 'timestamp'
    }, inplace=True)
    print("Columns renamed.")

    # Assign weights to different interaction types
    # Ordered items have the highest weight, followed by added_to_cart, added_to_fav, and clicked
    df['interaction_weight'] = 0
    df.loc[df['clicked'] == 1, 'interaction_weight'] = 1
    df.loc[df['added_to_fav'] == 1, 'interaction_weight'] = 2
    df.loc[df['added_to_cart'] == 1, 'interaction_weight'] = 3
    df.loc[df['ordered'] == 1, 'interaction_weight'] = 5 # Highest weight for ordered items

    # Filter out rows with no interaction (if all interaction columns are 0)
    df = df[df['interaction_weight'] > 0].copy()
    print(f"Filtered for interactions. New dataset size: {len(df)}")

    return df

def load_content_metadata(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads content metadata from a Parquet file.
    """
    print(f"Loading content metadata from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'content_id_hashed': 'product_id'}, inplace=True)
    print("Content metadata loaded successfully.")
    return df

def load_user_metadata(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads user metadata from a Parquet file.
    """
    print(f"Loading user metadata from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'user_id_hashed': 'user_id'}, inplace=True)
    print("User metadata loaded successfully.")
    return df

def load_content_price_rate_review_data(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads content price, rate, and review data from a Parquet file.
    """
    print(f"Loading content price, rate, review data from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'content_id_hashed': 'product_id'}, inplace=True)
    print("Content price, rate, review data loaded successfully.")
    return df

def load_content_search_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads content search log data from a Parquet file.
    """
    print(f"Loading content search log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'content_id_hashed': 'product_id'}, inplace=True)
    print("Content search log loaded successfully.")
    return df

def load_content_sitewide_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads content sitewide log data from a Parquet file.
    """
    print(f"Loading content sitewide log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'content_id_hashed': 'product_id'}, inplace=True)
    print("Content sitewide log loaded successfully.")
    return df

def load_content_top_terms_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads content top terms log data from a Parquet file.
    """
    print(f"Loading content top terms log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'content_id_hashed': 'product_id'}, inplace=True)
    print("Content top terms log loaded successfully.")
    return df

def load_term_search_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads term search log data from a Parquet file.
    """
    print(f"Loading term search log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    print("Term search log loaded successfully.")
    return df

def load_user_fashion_search_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads user fashion search log data from a Parquet file.
    """
    print(f"Loading user fashion search log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'user_id_hashed': 'user_id', 'content_id_hashed': 'product_id'}, inplace=True)
    print("User fashion search log loaded successfully.")
    return df

def load_user_fashion_sitewide_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads user fashion sitewide log data from a Parquet file.
    """
    print(f"Loading user fashion sitewide log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'user_id_hashed': 'user_id', 'content_id_hashed': 'product_id'}, inplace=True)
    print("User fashion sitewide log loaded successfully.")
    return df

def load_user_search_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads user search log data from a Parquet file.
    """
    print(f"Loading user search log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'user_id_hashed': 'user_id'}, inplace=True)
    print("User search log loaded successfully.")
    return df

def load_user_sitewide_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads user sitewide log data from a Parquet file.
    """
    print(f"Loading user sitewide log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'user_id_hashed': 'user_id'}, inplace=True)
    print("User sitewide log loaded successfully.")
    return df

def load_user_top_terms_log(file_path: str, engine: str = 'fastparquet') -> pd.DataFrame:
    """
    Loads user top terms log data from a Parquet file.
    """
    print(f"Loading user top terms log from {file_path} using {engine} engine...")
    df = pd.read_parquet(file_path, engine=engine)
    df.rename(columns={'user_id_hashed': 'user_id'}, inplace=True)
    print("User top terms log loaded successfully.")
    return df

def load_all_data(data_dir: str = 'data/', engine: str = 'fastparquet') -> dict:
    """
    Loads and merges all relevant data files into a dictionary of DataFrames.
    """
    print("Loading all data files...")
    data = {}
    data['interactions'] = load_interaction_data(f'{data_dir}train_sessions.parquet', engine)
    data['content_metadata'] = load_content_metadata(f'{data_dir}content_metadata.parquet', engine)
    data['user_metadata'] = load_user_metadata(f'{data_dir}user_metadata.parquet', engine)
    data['content_price_rate_review'] = load_content_price_rate_review_data(f'{data_dir}content_price_rate_review_data.parquet', engine)
    data['content_search_log'] = load_content_search_log(f'{data_dir}content_search_log.parquet', engine)
    data['content_sitewide_log'] = load_content_sitewide_log(f'{data_dir}content_sitewide_log.parquet', engine)
    data['content_top_terms_log'] = load_content_top_terms_log(f'{data_dir}content_top_terms_log.parquet', engine)
    data['term_search_log'] = load_term_search_log(f'{data_dir}term_search_log.parquet', engine)
    data['user_fashion_search_log'] = load_user_fashion_search_log(f'{data_dir}user_fashion_search_log.parquet', engine)
    data['user_fashion_sitewide_log'] = load_user_fashion_sitewide_log(f'{data_dir}user_fashion_sitewide_log.parquet', engine)
    data['user_search_log'] = load_user_search_log(f'{data_dir}user_search_log.parquet', engine)
    data['user_sitewide_log'] = load_user_sitewide_log(f'{data_dir}user_sitewide_log.parquet', engine)
    data['user_top_terms_log'] = load_user_top_terms_log(f'{data_dir}user_top_terms_log.parquet', engine)
    print("All data files loaded.")
    return data
