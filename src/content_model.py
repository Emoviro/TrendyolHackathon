import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentModel:
    """
    A content-based recommendation model that finds similar items
    based on their attributes.
    """
    def __init__(self, base_path: str = 'data/trendyol-e-ticaret-hackathonu-2025-kaggle/data/content/'):
        print("Initializing ContentModel...")
        metadata_path = base_path + 'metadata.parquet'
        price_rate_review_path = base_path + 'price_rate_review_data.parquet'

        self.content_df = pd.read_parquet(metadata_path, engine='fastparquet')
        price_rate_review_df = pd.read_parquet(price_rate_review_path, engine='fastparquet')

        # Merge the two dataframes
        self.content_df = pd.merge(self.content_df, price_rate_review_df, on='content_id_hashed', how='left')
        self.content_df.set_index('content_id_hashed', inplace=True)
        self.item_features = self._preprocess_features()
        print("ContentModel initialized.")

    def _preprocess_features(self) -> pd.DataFrame:
        """
        Preprocesses content features for similarity calculation.
        Converts categorical features to one-hot encoding.
        """
        print("Preprocessing content features...")
        features_to_encode = [
            'category_id', 'brand_id', 'color_id', 'size_id',
            'gender_id', 'material_id', 'variant_id'
        ]
        
        # Handle attribute_ids (assuming it's a string of space-separated IDs)
        # Convert to list of strings, handle NaN
        self.content_df['attribute_ids'] = self.content_df['attribute_ids'].apply(
            lambda x: str(x).split() if pd.notna(x) else []
        )
        mlb = MultiLabelBinarizer()
        attribute_features = mlb.fit_transform(self.content_df['attribute_ids'])
        attribute_df = pd.DataFrame(attribute_features, index=self.content_df.index, columns=mlb.classes_)

        # One-hot encode other categorical features
        encoded_features = pd.get_dummies(self.content_df[features_to_encode].astype(str))
        
        # Combine all features
        all_features = pd.concat([encoded_features, attribute_df], axis=1)
        
        print("Content features preprocessed.")
        return all_features

    def get_similar_items(self, item_id: str, top_n: int = 20, exclude_items: list = None) -> list:
        """
        Finds top_n similar items to a given item_id.
        """
        if item_id not in self.item_features.index:
            return []

        item_vector = self.item_features.loc[item_id].values.reshape(1, -1)
        
        # Calculate cosine similarity with all other items
        similarities = cosine_similarity(item_vector, self.item_features).flatten()
        
        # Create a Series for easy sorting and filtering
        similar_items_series = pd.Series(similarities, index=self.item_features.index)
        
        # Exclude the item itself and any other specified items
        if exclude_items is None:
            exclude_items = []
        exclude_items.append(item_id) # Always exclude the query item itself
        similar_items_series = similar_items_series.drop(labels=exclude_items, errors='ignore')
        
        # Sort and get top N
        top_similar_items = similar_items_series.nlargest(top_n).index.tolist()
        
        return top_similar_items
