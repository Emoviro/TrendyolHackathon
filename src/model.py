import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb
import xgboost as xgb
from xgboost.callback import EarlyStopping

class PopularityModel:
    """
    A simple popularity-based recommendation model.
    """
    def __init__(self):
        self.popular_items = []

    def train(self, data: pd.DataFrame):
        """
        Trains the model by identifying the most popular items.
        """
        print("Training popularity model...")
        product_counts = data['product_id'].value_counts()
        self.popular_items = product_counts.index.tolist()
        print("Model training complete.")

    def recommend(self, user_id: str, k: int, **kwargs) -> list:
        """
        Recommends the top K most popular items.
        """
        return self.popular_items[:k]

class ContentBasedModel:
    """
    A content-based recommendation model that uses item features to find similar items.
    """
    def __init__(self):
        self.item_features_df = None
        self.product_ids = []
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None

    def train(self, content_features_df: pd.DataFrame):
        """
        Trains the content-based model by creating a TF-IDF matrix from text features.
        """
        print("Training content-based model...")
        self.item_features_df = content_features_df.set_index('product_id')
        self.product_ids = self.item_features_df.index.tolist()

        text_features = []
        if 'search_term_normalized' in self.item_features_df.columns:
            text_features.append(self.item_features_df['search_term_normalized'].fillna(''))
        if 'cv_tags' in self.item_features_df.columns:
            text_features.append(self.item_features_df['cv_tags'].apply(lambda x: ' '.join(x) if isinstance(x, list) else x).fillna(''))
        
        if text_features:
            combined_text = text_features[0]
            for i in range(1, len(text_features)):
                combined_text += " " + text_features[i]
            
            self.tfidf_vectorizer = TfidfVectorizer(stop_words='english')
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(combined_text)
        else:
            print("No text features found for TF-IDF.")

        print("Content-based model training complete.")

    def get_similar_items(self, product_id: str, top_n: int = 10, exclude_items: list = None) -> list:
        """
        Finds items similar to the given product_id based on content features.
        """
        if product_id not in self.product_ids:
            return []

        idx = self.product_ids.index(product_id)
        
        if self.tfidf_matrix is not None:
            cosine_similarities = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        else:
            return []

        similar_indices = cosine_similarities.argsort()[:-top_n-2:-1]
        similar_items = [self.product_ids[i] for i in similar_indices if self.product_ids[i] != product_id]

        if exclude_items:
            similar_items = [item for item in similar_items if item not in exclude_items]

        return similar_items[:top_n]

class LightGBMModel:
    """
    A LightGBM model for recommendation.
    """
    def __init__(self, params=None):
        self.model = None
        self.feature_columns = None
        self.params = params if params else {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'n_estimators': 100,
            'verbose': -1,
            'n_jobs': -1,
            'seed': 42
        }

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series):
        """
        Trains the LightGBM model.
        """
        print("Training LightGBM model...")
        self.feature_columns = X_train.columns.tolist()
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(X_train, y_train,
                       eval_set=[(X_val, y_val)],
                       eval_metric='auc',
                       callbacks=[lgb.early_stopping(10, verbose=False)])
        print("LightGBM model training complete.")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predicts probabilities for the given feature set.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        
        X = X[self.feature_columns]
        return self.model.predict_proba(X)

class XGBoostModel:
    """
    An XGBoost model for recommendation.
    """
    def __init__(self, params=None):
        self.model = None
        self.feature_columns = None
        self.params = params if params else {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'n_estimators': 100,
            'learning_rate': 0.05,
            'max_depth': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'use_label_encoder': False,
            'seed': 42
        }

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series):
        """
        Trains the XGBoost model.
        """
        print("Training XGBoost model...")
        self.feature_columns = X_train.columns.tolist()
        self.model = xgb.XGBClassifier(**self.params)
        self.model.fit(X_train, y_train,
                       eval_set=[(X_val, y_val)],
                       callbacks=[EarlyStopping(rounds=10, save_best=True)],
                       verbose=False)
        print("XGBoost model training complete.")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predicts probabilities for the given feature set.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        
        X = X[self.feature_columns]
        return self.model.predict_proba(X)