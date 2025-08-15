# Gemini Workspace Analysis

This document provides an overview of the user's development environment and projects.

## Project: Ecommerce Datathon

*   **Location:** `C:\Users\Arsen\Desktop\TeknofestHackathon\ecommerce-datathon`
*   **Description:** This project is an entry for an e-commerce datathon, focusing on machine learning for predicting user behavior, specifically 'clicked', 'ordered', 'added_to_cart', and 'added_to_fav' actions based on session and content data.
*   **Technologies:** Python, leveraging libraries for data manipulation (e.g., Pandas), machine learning (e.g., Scikit-learn, LightGBM), and potentially data serialization (e.g., Pickle).
*   **Key Files and Directories:**
    *   `train.py`: The primary script for training the machine learning model. It likely handles data loading, feature engineering, model training, and saving the trained model.
    *   `predict.py`: The script responsible for generating predictions using the trained model. It loads the pre-trained model and applies it to new, unseen data.
    *   `requirements.txt`: Lists all Python dependencies required to run the project. It's crucial for setting up the development environment.
    *   `config.yaml`: A configuration file that likely stores parameters for data processing, model training (e.g., hyperparameters), and other configurable aspects of the project.
    *   `model.pkl`: The serialized (pickled) machine learning model after it has been trained. This file is loaded by `predict.py` for inference.
    *   `submission.csv`: This file is expected to contain the final predictions in the format required for submission to the datathon.
    *   `price_rate_review_data.parquet`: This file seems to be a duplicate or an older version of `content_price_rate_review_data.parquet` within the `data/` directory. It should be verified if it's still in use.
    *   `README.md`: Provides a brief overview of the project and basic usage instructions.
    *   `data/`: This directory is central to the project, containing all the raw and potentially processed data in Parquet format. The files include:
        *   `content_metadata.parquet`: Contains static metadata about various content items (products, articles, etc.).
            *   **Columns:** `level1_category_name`, `level2_category_name`, `leaf_category_name` (hierarchical categories), `attribute_type_count`, `total_attribute_option_count`, `merchant_count`, `filterable_label_count`, `content_creation_date`, `cv_tags`, `content_id_hashed` (unique content identifier).
        *   `content_price_rate_review_data.parquet`: Dynamic data related to content pricing, ratings, and reviews.
            *   **Columns:** `update_date`, `original_price`, `selling_price`, `discounted_price`, `content_review_count`, `content_review_wth_media_count`, `content_rate_count`, `content_rate_avg`, `content_id_hashed`.
        *   `content_search_log.parquet`: Logs of search impressions and clicks related to specific content.
            *   **Columns:** `date`, `total_search_impression`, `total_search_click`, `content_id_hashed`.
        *   `content_sitewide_log.parquet`: Logs of sitewide interactions (clicks, adds to cart, favorites, orders) with content.
            *   **Columns:** `date`, `total_click`, `total_cart`, `total_fav`, `total_order`, `content_id_hashed`.
        *   `content_top_terms_log.parquet`: Top search terms associated with content.
            *   **Columns:** `date`, `search_term_normalized`, `total_search_impression`, `total_search_click`, `content_id_hashed`.
        *   `term_search_log.parquet`: Logs of general search queries and their impressions/clicks.
            *   **Columns:** `ts_hour`, `search_term_normalized`, `total_search_impression`, `total_search_click`.
        *   `test_sessions.parquet`: Session data for the test set, used for generating predictions.
            *   **Columns:** `ts_hour`, `search_term_normalized`, `user_id_hashed`, `content_id_hashed`, `session_id`.
        *   `train_sessions.parquet`: Session data for the training set, including target variables (`clicked`, `ordered`, `added_to_cart`, `added_to_fav`).
            *   **Columns:** `ts_hour`, `search_term_normalized`, `clicked`, `ordered`, `added_to_cart`, `added_to_fav`, `user_id_hashed`, `content_id_hashed`, `session_id`.
        *   `trendyol_metric_group_auc.py`: Likely a script to calculate a specific evaluation metric (Group AUC) relevant to the datathon, possibly for local validation.
        *   `user_fashion_search_log.parquet`: Logs of fashion-related search queries by users.
            *   **Columns:** `ts_hour`, `total_search_impression`, `total_search_click`, `user_id_hashed`, `content_id_hashed`.
        *   `user_fashion_sitewide_log.parquet`: Logs of fashion-related sitewide interactions by users.
            *   **Columns:** `ts_hour`, `total_click`, `total_cart`, `total_fav`, `total_order`, `user_id_hashed`, `content_id_hashed`.
        *   `user_metadata.parquet`: Contains static metadata about users.
            *   **Columns:** `user_gender`, `user_birth_year`, `user_tenure_in_days`, `user_id_hashed`.
        *   `user_search_log.parquet`: Logs of general search queries by users.
            *   **Columns:** `ts_hour`, `total_search_impression`, `total_search_click`, `user_id_hashed`.
        *   `user_sitewide_log.parquet`: Logs of general sitewide interactions by users.
            *   **Columns:** `ts_hour`, `total_click`, `total_cart`, `total_fav`, `total_order`, `user_id_hashed`.
        *   `user_top_terms_log.parquet`: Top search terms associated with users.
            *   **Columns:** `ts_hour`, `search_term_normalized`, `total_search_impression`, `total_search_click`, `user_id_hashed`.
    *   `src/`: This directory contains the core Python modules that implement the various components of the machine learning pipeline:
        *   `content_model.py`: Likely contains classes or functions related to modeling content features or interactions.
        *   `data_loader.py`: Handles the loading and initial processing of data from the Parquet files.
        *   `evaluate.py`: Contains functions for evaluating the model's performance, possibly including custom metrics for the datathon.
        *   `features.py`: Implements feature engineering logic, transforming raw data into features suitable for the machine learning model.
        *   `model.py`: Defines the machine learning model architecture and training procedures.
        *   `utils.py`: A utility module for common helper functions used across the project.
    *   `notebooks/`: Contains Jupyter notebooks for exploratory data analysis (EDA) and potentially model prototyping.
        *   `eda.ipynb`: An IPython notebook for exploring the datasets, understanding data distributions, and identifying relationships.

*   **Data Schemas (Parquet Files):

    ### Main Data Sets

    #### Session Data

    *   **`train_sessions.parquet`**
        *   **Description:** Eğitim verisi - kullanıcı arama oturumları ve etkileşim bilgileri (Training data - user search sessions and interaction information).
        *   **Columns:**
            *   `ts_hour` (datetime): Oturum zamanı (saat bazında) (Session timestamp (hourly)).
            *   `search_term_normalized` (string): Normalize edilmiş arama terimi (Normalized search term).
            *   `clicked` (int64): Ürüne tıklanma durumu (0: tıklanmadı, 1: tıklandı) (Product click status (0: not clicked, 1: clicked)).
            *   `ordered` (int64): Ürün sipariş durumu (0: sipariş verilmedi, 1: sipariş verildi) (Product order status (0: not ordered, 1: ordered)).
            *   `added_to_cart` (int64): Sepete ekleme durumu (0: eklenmedi, 1: eklendi) (Add to cart status (0: not added, 1: added)).
            *   `added_to_fav` (int64): Favorilere ekleme durumu (0: eklenmedi, 1: eklendi) (Add to favorites status (0: not added, 1: added)).
            *   `user_id_hashed` (string): Hash'lenmiş kullanıcı kimliği (Hashed user ID).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).
            *   `session_id` (string): Oturum kimliği (Session ID).

    *   **`test_sessions.parquet`**
        *   **Description:** Test verisi - tahmin yapılacak oturum verileri (Test data - session data for which predictions will be made).
        *   **Columns:**
            *   `ts_hour` (datetime): Oturum zamanı (saat bazında) (Session timestamp (hourly)).
            *   `search_term_normalized` (string): Normalize edilmiş arama terimi (Normalized search term).
            *   `user_id_hashed` (string): Hash'lenmiş kullanıcı kimliği (Hashed user ID).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).
            *   `session_id` (string): Oturum kimliği (Session ID).

    #### Product Data

    *   **`content_metadata.parquet`**
        *   **Description:** Ürün kategori bilgileri ve özellik sayıları (Product category information and attribute counts).
        *   **Columns:**
            *   `level1_category_name` (string): Birincil kategori adı (örn: Giyim, Ayakkabı) (Primary category name (e.g., Clothing, Footwear)).
            *   `level2_category_name` (string): İkincil kategori adı (örn: Üst Giyim, Spor Ayakkabı) (Secondary category name (e.g., Tops, Sports Shoes)).
            *   `leaf_category_name` (string): Uç kategori adı (en spesifik kategori) (Leaf category name (most specific category)).
            *   `attribute_type_count` (float64): Ürün özellik türü sayısı (Number of product attribute types).
            *   `total_attribute_option_count` (float64): Toplam özellik seçeneği sayısı (Total number of attribute options).
            *   `merchant_count` (float64): Ürünü satan satıcı sayısı (Number of merchants selling the product).
            *   `filterable_label_count` (float64): Filtrelenebilir özellik sayısı (Number of filterable attributes).
            *   `content_creation_date` (datetime[μs, UTC]): Ürün oluşturulma tarihi (Product creation date).
            *   `cv_tags` (string): Ürün görselleri kullanılarak yapay zeka ile üretilmiş ilgili olabilecek terimler (AI-generated relevant terms using product images).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).

    *   **`content_price_rate_review_data.parquet`**
        *   **Description:** Ürün fiyat geçmişi, değerlendirme ve yorum bilgileri (Product price history, rating, and review information).
        *   **Columns:**
            *   `update_date` (datetime): Güncelleme tarihi (Update date).
            *   `original_price` (float64): Orijinal fiyat (Original price).
            *   `selling_price` (float64): Satış fiyatı (Selling price).
            *   `discounted_price` (float64): İndirimli fiyat (Discounted price).
            *   `content_review_count` (float64): Ürün yorum sayısı (Number of product reviews).
            *   `content_review_wth_media_count` (float64): Görsel içeren yorum sayısı (Number of reviews with media).
            *   `content_rate_count` (float64): Ürün değerlendirme sayısı (Number of product ratings).
            *   `content_rate_avg` (float64): Ortalama ürün puanı (Average product rating).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).

    *   **`content_search_log.parquet`**
        *   **Description:** Ürün bazında arama gösterim ve tıklama verileri (Product-based search impression and click data).
        *   **Columns:**
            *   `date` (datetime): Tarih (Date).
            *   `total_search_impression` (float64): Toplam arama gösterimi sayısı ([0,1] aralığında) (Total search impressions (normalized to [0,1])).
            *   `total_search_click` (float64): Toplam arama tıklaması sayısı ([0,1] aralığında) (Total search clicks (normalized to [0,1])).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).

    *   **`content_sitewide_log.parquet`**
        *   **Description:** Ürün bazında site geneli etkileşim verileri (Product-based sitewide interaction data).
        *   **Columns:**
            *   `date` (datetime): Tarih (Date).
            *   `total_click` (float64): Toplam tıklama sayısı ([0,1] aralığında) (Total clicks (normalized to [0,1])).
            *   `total_cart` (float64): Toplam sepete ekleme sayısı ([0,1] aralığında) (Total add to cart actions (normalized to [0,1])).
            *   `total_fav` (float64): Toplam favorilere ekleme sayısı ([0,1] aralığında) (Total add to favorites actions (normalized to [0,1])).
            *   `total_order` (float64): Toplam sipariş sayısı ([0,1] aralığında) (Total orders (normalized to [0,1])).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).

    *   **`content_top_terms_log.parquet`**
        *   **Description:** Ürün bazında en popüler arama terimleri (Most popular search terms for products).
        *   **Columns:**
            *   `date` (datetime): Tarih (Date).
            *   `search_term_normalized` (string): Normalize edilmiş arama terimi (Normalized search term).
            *   `total_search_impression` (float64): Toplam arama gösterimi sayısı ([0,1] aralığında) (Total search impressions (normalized to [0,1])).
            *   `total_search_click` (float64): Toplam arama tıklaması sayısı ([0,1] aralığında) (Total search clicks (normalized to [0,1])).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).

    #### User Data

    *   **`user_metadata.parquet`**
        *   **Description:** Kullanıcı demografik bilgileri (User demographic information).
        *   **Columns:**
            *   `user_gender` (string): Kullanıcı cinsiyeti (User gender).
            *   `user_birth_year` (float64): Kullanıcı doğum yılı (User birth year).
            *   `user_tenure_in_days` (int64): Kullanıcı üyelik süresi (gün cinsinden) (User membership duration (in days)).
            *   `user_id_hashed` (string): Hash'lenmiş kullanıcı kimliği (Hashed user ID).

    *   **`user_search_log.parquet`**
        *   **Description:** Kullanıcı bazında arama davranışları (User-based search behaviors).
        *   **Columns:**
            *   `ts_hour` (datetime): Zaman damgası (saat bazında) (Timestamp (hourly)).
            *   `total_search_impression` (float64): Toplam arama gösterimi sayısı ([0,1] aralığında) (Total search impressions (normalized to [0,1])).
            *   `total_search_click` (float64): Toplam arama tıklaması sayısı ([0,1] aralığında) (Total search clicks (normalized to [0,1])).
            *   `user_id_hashed` (string): Hash'lenmiş kullanıcı kimliği (Hashed user ID).

    *   **`user_sitewide_log.parquet`**
        *   **Description:** Kullanıcı bazında site geneli aktiviteler (User-based sitewide activities).
        *   **Columns:**
            *   `ts_hour` (datetime): Zaman damgası (saat bazında) (Timestamp (hourly)).
            *   `total_click` (float64): Toplam tıklama sayısı ([0,1] aralığında) (Total clicks (normalized to [0,1])).
            *   `total_cart` (float64): Toplam sepete ekleme sayısı ([0,1] aralığında) (Total add to cart actions (normalized to [0,1])).
            *   `total_fav` (float64): Toplam favorilere ekleme sayısı ([0,1] aralığında) (Total add to favorites actions (normalized to [0,1])).
            *   `total_order` (float64): Toplam sipariş sayısı ([0,1] aralığında) (Total orders (normalized to [0,1])).
            *   `user_id_hashed` (string): Hash'lenmiş kullanıcı kimliği (Hashed user ID).

    *   **`user_top_terms_log.parquet`**
        *   **Description:** Kullanıcı bazında moda kategorisiyle ilişkili arama terimlerine ait geçmiş (History of search terms related to the fashion category for users).
        *   **Columns:**
            *   `ts_hour` (datetime): Zaman damgası (saat bazında) (Timestamp (hourly)).
            *   `search_term_normalized` (string): Normalize edilmiş arama terimi (Normalized search term).
            *   `total_search_impression` (float64): Toplam arama gösterimi sayısı ([0,1] aralığında) (Total search impressions (normalized to [0,1])).
            *   `total_search_click` (float64): Toplam arama tıklaması sayısı ([0,1] aralığında) (Total search clicks (normalized to [0,1])).
            *   `user_id_hashed` (string): Hash'lenmiş kullanıcı kimliği (Hashed user ID).

    *   **`user_fashion_search_log.parquet`**
        *   **Description:** Kullanıcı bazında moda kategorisiyle ilişkili arama logları (User-based fashion category search logs).
        *   **Columns:**
            *   `ts_hour` (datetime): Zaman damgası (saat bazında) (Timestamp (hourly)).
            *   `total_search_impression` (float64): Toplam arama gösterimi sayısı ([0,1] aralığında) (Total search impressions (normalized to [0,1])).
            *   `total_search_click` (float64): Toplam arama tıklaması sayısı ([0,1] aralığında) (Total search clicks (normalized to [0,1])).
            *   `user_id_hashed` (string): Hash'lenmiş kullanıcı kimliği (Hashed user ID).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).

    *   **`user_fashion_sitewide_log.parquet`**
        *   **Description:** Kullanıcı bazında moda kategorisiyle ilişkili ürünlere ait site geneli aktiviteler (User-based sitewide activities for products related to the fashion category).
        *   **Columns:**
            *   `ts_hour` (datetime): Zaman damgası (saat bazında) (Timestamp (hourly)).
            *   `total_click` (float64): Toplam tıklama sayısı ([0,1] aralığında) (Total clicks (normalized to [0,1])).
            *   `total_cart` (float64): Toplam sepete ekleme sayısı ([0,1] aralığında) (Total add to cart actions (normalized to [0,1])).
            *   `total_fav` (float64): Toplam favorilere ekleme sayısı ([0,1] aralığında) (Total add to favorites actions (normalized to [0,1])).
            *   `total_order` (float64): Toplam sipariş sayısı ([0,1] aralığında) (Total orders (normalized to [0,1])).
            *   `user_id_hashed` (string): Hash'lenmiş kullanıcı kimliği (Hashed user ID).
            *   `content_id_hashed` (string): Hash'lenmiş ürün kimliği (Hashed product ID).

    #### Search Term Data

    *   **`term_search_log.parquet`**
        *   **Description:** Arama terimi bazında genel aksiyon istatistikleri (General action statistics based on search terms).
        *   **Columns:**
            *   `ts_hour` (datetime): Zaman damgası (saat bazında) (Timestamp (hourly)).
            *   `search_term_normalized` (string): Normalize edilmiş arama terimi (Normalized search term).
            *   `total_search_impression` (float64): Toplam arama gösterimi sayısı ([0,1] aralığında) (Total search impressions (normalized to [0,1])).
            *   `total_search_click` (float64): Toplam arama tıklaması sayısı ([0,1] aralığında) (Total search clicks (normalized to [0,1])).

*   **Model Training and Prediction Workflow:**
    1.  **Install Dependencies:** Ensure all required Python packages are installed by running `pip install -r requirements.txt`.
    2.  **Data Preparation:** The `data_loader.py` and `features.py` modules are used to load the raw Parquet data and transform it into a suitable format for model training.
    3.  **Model Training:** The `train.py` script orchestrates the training process. It uses the `model.py` module to define and train the machine learning model on `train_sessions.parquet` and other relevant data. The trained model is then saved as `model.pkl`.
        *   **Command:** `python train.py --data data/train_sessions.parquet` (Note: The `README.md` specifies `data/train.csv`, but the data files are in Parquet format. It's highly probable that `train.py` expects `data/train_sessions.parquet` or handles the Parquet format internally.)
    4.  **Prediction Generation:** The `predict.py` script loads the `model.pkl` and uses it to make predictions on the `test_sessions.parquet` data. The predictions are then saved to `submission.csv`.
        *   **Command:** `python predict.py --data data/test_sessions.parquet` (Similar to training, `predict.py` likely expects `data/test_sessions.parquet`.)

*   **Development Conventions:**
    *   The project follows a modular structure, separating concerns into distinct Python scripts and modules (e.g., data loading, feature engineering, modeling, evaluation).
    *   Data is consistently stored in the `data/` directory, primarily in Parquet format for efficient storage and retrieval.
    *   Jupyter notebooks in `notebooks/` are used for interactive data exploration and analysis, facilitating rapid prototyping and understanding of the datasets.
    *   Configuration parameters are externalized in `config.yaml`, allowing for easy modification without code changes.

## Problem Description and Evaluation

### Problem Statement

In this competition, participants will work on increasing the click-through and purchase conversion rates of search results by utilizing Trendyol's fashion-related popular search data and user behavior.

**Objective:** For a given user, search term, and date (this triplet combination is considered a session), the goal is to generate rankings that highlight products for which the user will:

*   Click (clicked)
*   Order (ordered)

### Evaluation

The solutions will be evaluated by calculating the AUC metric separately for order and click statuses on the generated rankings. AUC represents the probability that a randomly chosen positive example (clicked/ordered product) will be ranked higher than a randomly chosen negative example (unclicked/unordered product). In this context, AUC values close to 1 indicate that the model is more successful at placing relevant products higher in the list.

Click and order AUC values will be calculated separately only for sessions where the respective actions (click/order) occurred, and the average of these sessions will be taken for each metric. In the final scoring, the accuracy of order predictions has a higher weight than click predictions. The final score will be calculated as the weighted sum of these average AUC values:

Here, S_click represents the set of sessions containing click actions, and S_order represents the set of sessions containing order actions.

### Submission Format

For each session (session_id) in the test set, you need to rank the products (content_id) according to their order and click probabilities. These values should be in a space-separated format. Each row represents a session, and you must use all products in the session for the rankings you generate for each session. The submission file must include column names and be in the following format:

```
session_id,prediction
test_4fd3705b497bbe4f,564e63f4540cd721 d2ce51cef87f18c6 ff2753a5b6fa6ee8...
test_e717abe75e333f76,972474c123473e31 14e6061e74c6ee22 feb28f583317d7db...
```

### Kaggle Score Integration into Hackathon Phase

Teams' private leaderboard scores from the Kaggle phase will be calculated using the formula in the evaluation section. The impact of Kaggle success on the final hackathon scoring will be based on the weighting in the table below:

| SCORING TYPE                     | SCORING PERCENTAGE |
| :------------------------------- | :----------------- |
| Pre-Evaluation Process: Kaggle Score | %40                |
| Hackathon Process: Demo and Presentation Quality | %30                |
| Hackathon Process: Applicability | %20                |
| Hackathon Process: Innovation/Creativity | %10                |

To ensure fairness in the impact of Kaggle success on the overall score, a hybrid normalization will be applied. Teams' private leaderboard scores will be normalized relative to the score of the first-place team and linearly clipped up to 40% based on their inverse ranking up to a certain lower score threshold.

The lower score threshold will be:

*   If there are more than 100 teams in the ranking at the end of the competition: The 20th team.
*   If there are less than 100 teams in the ranking at the end of the competition: The highest-scoring benchmark score with at least 20 teams above it.

Example scenario for the first case:

| Private LB Score | Max Normalization | Ranking Multiplier | Impact on Overall Score (MaxNorm x Ranking Multiplier x 40) |
| :--------------- | :---------------- | :----------------- | :---------------------------------------------------------- |
| 0.99872          | 1.00000           | 1.00000            | 40.00000                                                    |
| 0.99541          | 0.99669           | 0.97778            | 38.98149                                                    |
| 0.99103          | 0.99230           | 0.95556            | 37.92792                                                    |
| 0.98654          | 0.98780           | 0.93333            | 36.87803                                                    |
| 0.97229          | 0.97354           | 0.91111            | 35.47998                                                    |
| 0.96588          | 0.96712           | 0.88889            | 34.38641                                                    |
| 0.95134          | 0.95256           | 0.88889            | 33.86877                                                    |
| 0.94002          | 0.94122           | 0.86667            | 32.62913                                                    |
| 0.92187          | 0.92305           | 0.84444            | 31.17863                                                    |
| 0.90563          | 0.90679           | 0.82222            | 29.82334                                                    |
| 0.88912          | 0.89026           | 0.80000            | 28.48831                                                    |
| 0.86754          | 0.86865           | 0.77778            | 27.02472                                                    |
| 0.81239          | 0.81343           | 0.75556            | 24.58370                                                    |
| 0.79845          | 0.79947           | 0.73333            | 23.45122                                                    |
| 0.75321          | 0.75418           | 0.71111            | 21.45210                                                    |
| 0.74112          | 0.74207           | 0.68889            | 20.44815                                                    |
| 0.72234          | 0.72327           | 0.66667            | 19.28709                                                    |
| 0.65432          | 0.65516           | 0.64444            | 16.88853                                                    |
| 0.64765          | 0.64848           | 0.62222            | 16.13995                                                    |
| 0.62109          | 0.62189           | 0.60000            | 14.92526                                                    |

## Benchmark Models

### Level 1 Benchmark (Score: 0.598)

This benchmark model provides a basic solution for the datathon, achieving a score of 0.598. It uses `polars` for data manipulation and `lightgbm` for model training.

```python
import polars as pl

DATA_PATH = "/kaggle/input/trendyol-e-ticaret-hackathonu-2025-kaggle/data"

train_sessions = pl.read_parquet(f"{DATA_PATH}/train_sessions.parquet")
test_sessions = pl.read_parquet(f"{DATA_PATH}/test_sessions.parquet")

content_metadata = pl.read_parquet(f"{DATA_PATH}/content/metadata.parquet")
content_price_data = pl.read_parquet(f"{DATA_PATH}/content/price_rate_review_data.parquet")

train_sessions = train_sessions.with_columns(train_sessions["ts_hour"].cast(pl.Date).alias("ts_date"))
test_sessions = test_sessions.with_columns(test_sessions["ts_hour"].cast(pl.Date).alias("ts_date"))
content_price_data = content_price_data.with_columns(content_price_data["update_date"].cast(pl.Date).alias("ts_date"))

train_sessions = train_sessions.join(content_metadata, on="content_id_hashed", how="left")
train_sessions = train_sessions.join(content_price_data, on=["content_id_hashed", "ts_date"], how="left")

test_sessions = test_sessions.join(content_metadata, on="content_id_hashed", how="left")
test_sessions = test_sessions.join(content_price_data, on=["content_id_hashed", "ts_date"], how="left")

import lightgbm as lgb

train_data = train_sessions.select([
    "ordered", "content_review_count", "content_review_wth_media_count",
    "content_rate_count", "content_rate_avg", "attribute_type_count",
    "total_attribute_option_count", "merchant_count", "filterable_label_count",
    "original_price", "selling_price", "discounted_price"
    ])

train_X = train_data.drop("ordered").to_pandas()
train_y = train_data["ordered"].to_pandas()

params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'verbose': -1,
}

model = lgb.LGBMClassifier(**params)
model.fit(train_X, train_y)

test_sessions = test_sessions.with_columns(prediction = model.predict_proba(test_sessions.select(train_X.columns).to_pandas())[:, 1])
test_sessions = test_sessions.sort(["session_id", "prediction"], descending=True)

submission_df = test_sessions.group_by("session_id").agg(
    pl.col("content_id_hashed").alias("prediction")
).with_columns(
    pl.col("prediction").list.join(" ")
)

submission_df.write_csv("sample_submission_level1.csv")
```

## Polars ile Büyük Veri İşleme Klavuzu (Guide to Large Data Processing with Polars)

Bu rehber, Polars kütüphanesini kullanarak büyük veri setleriyle verimli çalışmaya dair örnekler içeriyor.

```python
import polars as pl
import time
import psutil
import os

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

DATA_PATH = "/kaggle/input/trendyol-e-ticaret-hackathonu-2025-kaggle/data"

def check_memory():
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"Mevcut bellek kullanımı: {memory_mb:.1f} MB")
    return memory_mb

print("Polars büyük veri klavuzu hazır!")
print(f"Polars versiyonu: {pl.__version__}")
check_memory()
```

### 1. Lazy Evaluation

Lazy evaluation, işlemlerin gerçekten ihtiyaç duyulana kadar ertelenmesini sağlar. Bu, büyük veri setlerinde:

*   Bellek kullanımını azaltır
*   Query optimizasyonu sağlar
*   Sadece gerekli verileri yükler

#### 1.1 Eager vs Lazy Loading Karşılaştırması

```python
print("=== EAGER LOADING===")
start_time = time.time()
start_memory = check_memory()

# Eager loading - tüm veriyi hemen belleğe yükler
eager_df = pl.read_parquet(f"{DATA_PATH}/user/fashion_search_log.parquet")
print(f"Yüklenen satır sayısı: {len(eager_df):,}")
print(f"Yükleme süresi: {time.time() - start_time:.2f} saniye")
eager_memory = check_memory() # Mevcut bellek kullanımı: 7636.9 MB
print(f"Bellek artışı: {eager_memory - start_memory:.1f} MB")

print("\n=== LAZY LOADING===")
start_time = time.time()
start_memory = check_memory()

# Lazy loading - sadece query planı oluşturur
lazy_df = pl.scan_parquet(f"{DATA_PATH}/user/fashion_search_log.parquet")
print(f"Lazy frame oluşturma süresi: {time.time() - start_time:.2f} saniye")
lazy_memory = check_memory() # Mevcut bellek kullanımı: 7638.8 MB
print(f"Bellek artışı: {lazy_memory - start_memory:.1f} MB")

print("\nLazy frame henüz veriyi yüklemedi, sadece plan oluşturdu!")
```

#### 1.2 Lazy Chain Operations (Zincirleme İşlemler)

```python
print("=== LAZY CHAINING ===")

lazy_query = (
    pl.scan_parquet(f"{DATA_PATH}/train_sessions.parquet")
    .filter(pl.col("session_id").is_not_null())
    .group_by("user_id_hashed")
    .agg([
        pl.count().alias("total_sessions"),
        pl.col("session_id").n_unique().alias("unique_sessions")
    ])
    .filter(pl.col("total_sessions") > 1)
    .sort("total_sessions", descending=True)
    .limit(100)
)

print("Query planı oluştu. Henüz hiçbir veri işlenmedi.")
print("\nQuery planı:")
print(lazy_query.explain())
```

#### 1.3 Lazy Query Execution

```python
print("=== LAZY QUERY EXECUTION ===")
start_time = time.time()
start_memory = check_memory()

# Query'i çalıştır - Polars tüm optimizasyonları uygular
result = lazy_query.collect()

end_time = time.time()
end_memory = check_memory()

print(f"Query çalıştırma süresi: {end_time - start_time:.2f} saniye")
print(f"Bellek kullanımı: {end_memory - start_memory:.1f} MB")
print(f"Sonuç satır sayısı: {len(result)}")
print("\nİlk 5 sonuç:")
print(result.head())
```

### 2. Chunking

Büyük dosyaları küçük parçalar halinde işleyerek out-of-memory hatasından kaçınabilirsiniz.

#### 2.1 Row-based Chunking

```python
def process_in_chunks_by_rows(file_path, chunk_size=50000):
    """
    Dosyayı belirtilen satır sayısında parçalar halinde işler
    """
    print(f"=== ROW-BASED CHUNKING (Chunk boyutu: {chunk_size:,} satır) ===")
    
    total_rows = pl.scan_parquet(file_path).select(pl.count()).collect().item()
    print(f"Toplam satır sayısı: {total_rows:,}")
    
    chunk_results = []
    processed_rows = 0
    
    for start_row in range(0, total_rows, chunk_size):
        end_row = min(start_row + chunk_size, total_rows)
        
        print(f"\nChunk işleniyor: {start_row:,} - {end_row:,}")
        start_memory = check_memory()
        
        # Bu chunk'ı yükle ve işle
        chunk = (
            pl.scan_parquet(file_path)
            .slice(start_row, chunk_size)
            .filter(pl.col("user_id_hashed").is_not_null())
            .group_by("user_id_hashed")
            .agg(pl.count().alias("session_count"))
            .collect()
        )
        
        chunk_results.append(chunk)
        processed_rows = end_row
        
        end_memory = check_memory()
        print(f"Chunk bellek kullanımı: {end_memory - start_memory:.1f} MB")
        print(f"Bu chunk'ta {len(chunk)} farklı kullanıcı bulundu")
        
        # İlk 3 chunk'tan sonra dur (demo için)
        if len(chunk_results) >= 3:
            print(f"\nDemo için ilk 3 chunk işlendi ({processed_rows:,} satır)")
            break
    
    return chunk_results

chunk_results = process_in_chunks_by_rows(f"{DATA_PATH}/train_sessions.parquet")
```

#### 2.2 Memory-based Chunking (Bellek Bazlı Parçalama)

```python
def process_with_memory_limit(file_path, max_memory_mb=100):
    """
    Bellek kullanımını sınırlayarak chunk boyutunu dinamik olarak ayarlar
    """
    print(f"=== MEMORY-BASED CHUNKING (Max bellek: {max_memory_mb} MB) ===")
    
    # Küçük bir chunk ile başla ve bellek kullanımını ölç
    test_chunk_size = 10000
    
    start_memory = check_memory()
    test_chunk = pl.scan_parquet(file_path).limit(test_chunk_size).collect()
    memory_per_row = (check_memory() - start_memory) / test_chunk_size
    
    # Optimum chunk boyutunu hesapla
    optimal_chunk_size = int(max_memory_mb / memory_per_row) if memory_per_row > 0 else test_chunk_size
    print(f"Satır başına bellek kullanımı: {memory_per_row:.4f} MB")
    print(f"Optimum chunk boyutu: {optimal_chunk_size:,} satır")
    
    # Bu optimal boyutla işlem yap
    result = (
        pl.scan_parquet(file_path)
        .limit(optimal_chunk_size)
        .filter(pl.col("user_id_hashed").is_not_null())
        .group_by("user_id_hashed")
        .agg(pl.count().alias("session_count"))
        .collect()
    )
    
    final_memory = check_memory()
    print(f"Final bellek kullanımı: {final_memory - start_memory:.1f} MB")
    print(f"İşlenen satır sayısı: {len(result):,}")
    
    return result

memory_result = process_with_memory_limit(f"{DATA_PATH}/train_sessions.parquet")
```

### 3. Filtreleme Teknikleri

#### 3.1 Predicate Pushdown

```python
print("=== PREDICATE PUSHDOWN ===")

print("\n--- Verimsiz Yöntem: Önce Yükle, Sonra Filtrele ---")
start_time = time.time()
start_memory = check_memory()

bad_approach = (
    pl.read_parquet(f"{DATA_PATH}/train_sessions.parquet")
    .filter(pl.col("user_id_hashed").is_not_null())
    .group_by("user_id_hashed")
    .agg(pl.count().alias("session_count"))
)

bad_time = time.time() - start_time
bad_memory = check_memory() - start_memory
print(f"Süre: {bad_time:.2f} saniye")
print(f"Bellek: {bad_memory:.1f} MB")
print(f"Sonuç: {len(bad_approach)} satır")

print("\n--- Optimize Yöntem: Lazy Evaluation ile Predicate Pushdown ---")
start_time = time.time()
start_memory = check_memory()

good_approach = (
    pl.scan_parquet(f"{DATA_PATH}/train_sessions.parquet")
    .filter(pl.col("user_id_hashed").is_not_null())  # Filtre dosya okuma sırasında uygulanır
    .group_by("user_id_hashed")
    .agg(pl.count().alias("session_count"))
    .collect()
)

good_time = time.time() - start_time
good_memory = check_memory() - start_memory
print(f"Süre: {good_time:.2f} saniye")
print(f"Bellek: {good_memory:.1f} MB")
print(f"Sonuç: {len(good_approach)} satır")

if good_time > 0:
    print(f"\n İyileştirme: {bad_time/good_time:.1f}x daha hızlı, {bad_memory/good_memory:.1f}x daha az bellek kullanımı.")
```

#### 3.2 Column Selection (Sütun Seçimi)

```python
print("=== COLUMN SELECTION ===")

print("\n--- Tüm Kolonlar vs Seçili Kolonlar ---")

all_columns = pl.scan_parquet(f"{DATA_PATH}/train_sessions.parquet").collect_schema().names()
print(f"Dosyadaki tüm kolonlar: {all_columns}")

# Tüm kolonları yükle
start_time = time.time()
start_memory = check_memory()

all_cols_df = pl.scan_parquet(f"{DATA_PATH}/train_sessions.parquet").collect()

all_time = time.time() - start_time
all_memory = check_memory() - start_memory
print(f"\nTüm kolonlar - Süre: {all_time:.2f}s, Bellek: {all_memory:.1f} MB")

# Sadece gerekli kolonları yükle
start_time = time.time()
start_memory = check_memory()

selected_cols_df = (
    pl.scan_parquet(f"{DATA_PATH}/train_sessions.parquet")
    .select(["user_id_hashed", "session_id"])  # Sadece ihtiyaç duyulan kolonlar
    .collect()
)

selected_time = time.time() - start_time
selected_memory = check_memory() - start_memory
print(f"Seçili kolonlar - Süre: {selected_time:.2f}s, Bellek: {selected_memory:.1f} MB")

if selected_time > 0:
    print(f"\nİyileştirme: {all_time/selected_time:.1f}x daha hızlı")
if selected_memory > 0:
    print(f"Bellek tasarrufu: {all_memory/selected_memory:.1f}x daha az bellek")

# Mevcut bellek kullanımı: 7636.9 MB

# Tüm kolonlar - Süre: 0.13s, Bellek: 6.3 MB
# Mevcut bellek kullanımı: 7636.9 MB
# Mevcut bellek kullanımı: 7638.8 MB
# Seçili kolonlar - Süre: 0.04s, Bellek: 1.9 MB

# İyileştirme: 3.6x daha hızlı
# Bellek tasarrufu: 3.3x daha az bellek
```

#### 3.3 Complex Filtering

```python
print("=== COMPLEX FILTERING ===")

selected_file = f"{DATA_PATH}/content/search_log.parquet"
print(f"Kullanılan dosya: {selected_file}")

# Dosyanın metadatasını kontrol et
schema = pl.scan_parquet(selected_file).collect_schema()
print(f"Dosya kolonları: {list(schema.names())}")

# Ortak kolonları kullanarak filtreleme yap
complex_filter_query = (
    pl.scan_parquet(selected_file)
    .filter(pl.col("content_id_hashed").is_not_null())
    .group_by("content_id_hashed")
    .agg([
        pl.count().alias("record_count")
    ])
    .filter(pl.col("record_count") >= 2)  # En az 2 kayıt
    .sort("record_count", descending=True)
    .limit(100)
    )

print("\nKarmaşık filtreleme query planı:")
print(complex_filter_query.explain())

print("\nKarmaşık filtreleme çalıştırılıyor...")
start_time = time.time()
complex_result = complex_filter_query.collect()
end_time = time.time()

print(f"Süre: {end_time - start_time:.2f} saniye")
print(f"Sonuç: {len(complex_result)} kayıt bulundu")
print("\n İlk 5 sonuç:")
print(complex_result.head())

# Süre: 2.07 saniye
# Sonuç: 100 kayıt bulundu

# İlk 5 sonuç:
# shape: (5, 2)
# ┌───────────────────┬──────────────┐
# │ content_id_hashed ┆ record_count │
# │ ---               ┆ ---          │
# │ str               ┆ ---          │
# ╞═══════════════════╪══════════════╡
# │ 30aa610809113dc6  ┆ 35           │
# │ 56bebb0006c13233  ┆ 35           │
# │ 3df1b15b925fa10b  ┆ 35           │
# │ 79dd63adcceaadce  ┆ 35           │
# │ 06022f61d53000ea  ┆ 35           │
# └───────────────────┴──────────────┘
```

## Evaluation Metric Details

This section details how the `trendyol_metric_group_auc.py` script is used to evaluate submissions in the datathon.

```python
import pandas as pd

DATA_PATH = "/kaggle/input/trendyol-e-ticaret-hackathonu-2025-kaggle/data/"

import sys
sys.path.append(DATA_PATH)

from trendyol_metric_group_auc import score

solution_df = pd.DataFrame({
    "session_id": ["s1", "s2"],
    "ordered_items": ["c1", "c3"],
    "clicked_items": ["c1 c2", "c3 c4"],
    "all_items": ["c1 c2 c3 c4 c5 c6", "c3 c4 c5 c6 c7 c8"]
})

# Oturum içerisinde click ve order var, tahminler tam doğru sırada

submission_df = pd.DataFrame({
    "session_id": ["s1", "s2"],
    "prediction": ["c1 c2 c5 c3 c4 c6", "c3 c4 c5 c6 c7 c8"]
})

print(score(solution_df, submission_df, "session_id"))

# Oturum içerisinde click ve order var, tahminler tam doğru sırada değil

submission_df = pd.DataFrame({
    "session_id": ["s1", "s2"],
    "prediction": ["c1 c5 c2 c3 c4 c6", "c4 c5 c6 c7 c3 c8"]
})

print(score(solution_df, submission_df, "session_id"))

# Tahminler oturumdaki bütün ürünleri içermiyor

submission_df = pd.DataFrame({
    "session_id": ["s1", "s2"],
    "prediction": ["c1 c5 c2 c3 c4", "c4 c5 c6 c7 c3 c8"]
})

try:
    print(score(solution_df, submission_df, "session_id"))
except Exception as e:
    print(e)

# Tahminlerde oturumdaki ürünlerden farklı ürünler var

submission_df = pd.DataFrame({
    "session_id": ["s1", "s2"],
    "prediction": ["c1 c5 c2 c3 c4 c6 c10", "c4 c5 c6 c7 c3 c8"]
})

try:
    print(score(solution_df, submission_df, "session_id"))
except Exception as e:
    print(e)

# Bazı oturumlarda tıklanan ve satın alınan ürünler yok, bu tip oturumlar ilgili aksiyonların AUC skorlarını etkilemiyor

solution_df = pd.DataFrame({
    "session_id": ["s1", "s2"],
    "ordered_items": ["c1", ""],
    "clicked_items": ["c1 c2", ""],
    "all_items": ["c1 c2 c3 c4 c5 c6", "c3 c4 c5 c6 c7 c8"]
})

submission_df = pd.DataFrame({
    "session_id": ["s1", "s2"],
    "prediction": ["c1 c2 c5 c3 c4 c6", "c4 c5 c6 c7 c3 c8"]
})

print(score(solution_df, submission_df, "session_id"))
```

## Making a Submission

To submit your model predictions and receive a score and leaderboard position in a Kaggle competition, follow these guidelines:

### Submitting Predictions

#### Submitting by Uploading a File

In a Simple Competition format, you upload a "submission file" to Kaggle. Competitions supporting this style will have "Submit Predictions" and "My Submissions" buttons in the Competition homepage header.

To submit a new prediction:
1.  Use the "Submit Prediction" button. This opens a modal for uploading your submission file.
2.  Kaggle will attempt to score this file and add it to "My Submissions" once processed.

**Important Notes:**
*   Your submission must pass processing to be counted. If it fails, it won't be scored or count against your daily submission limit.
*   If you encounter problems, ask for advice on the Competition's discussion forum.

#### Submitting by Uploading from a Notebook

In a Code Competition format, a submission is a Kaggle Notebook. Notebooks are interactive in-browser code editing environments.

To build and submit a model from a Notebook:
1.  Initialize a new Notebook with the Competition Dataset as a data source. Go to the "Notebooks" tab within a competition's page and click "New Notebook." The competition's dataset will be automatically used.
2.  New Notebooks default to private but can be toggled to public or shared with team members.
3.  Build your model and test its performance in the interactive editor.
4.  Once satisfied, use your model to generate a submission file within the Notebook.
5.  **Write that submission file to disk in the default working directory (`/kaggle/working`).**
6.  Click "Save Version" and select "Save & Run All" to build a new Notebook version.
7.  After the Notebook Version finishes running top-to-bottom within Kaggle's constraints, navigate to the Notebook Viewer page.
8.  Find and select your submission file in the "Output" section. You should see a "Submit" button to submit it to the Competition.

### Managing Submissions

*   The "My Submissions" tab lists all your submissions for the competition.
*   You can use this tab to select which submission file(s) will be considered for the final rankings. Your final score and placement will be based on the best-performing selected submission on the private leaderboard.
*   If you don't select submissions before the competition closes, the platform automatically selects those that performed best on the public leaderboard (unless otherwise communicated).
*   Most competitions allow you to select two submissions.
