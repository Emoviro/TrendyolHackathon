# Ecommerce Datathon Project

This project is an entry for an e-commerce datathon, focusing on machine learning for predicting user behavior, specifically 'clicked', 'ordered', 'added_to_cart', and 'added_to_fav' actions based on session and content data. The primary goal is to build a highly accurate model that predicts user clicks and orders within search sessions, optimizing for a weighted AUC metric.

## Features

*   **Efficient Data Loading & Preprocessing:** Utilizes Polars for lazy loading and efficient handling of large Parquet datasets.
*   **Comprehensive Feature Engineering:** Generates a rich set of features from various log files, including time-based, user-level, content-level, and aggregated statistics.
*   **Robust Categorical & Text Feature Handling:** Employs one-hot encoding, target encoding, and TF-IDF for categorical and text features.
*   **LightGBM Model:** Implements a LightGBM-based recommendation model for predicting click and order probabilities.
*   **Session-Based Validation:** Ensures proper model evaluation by splitting data at the session level.
*   **Prediction Generation:** Creates submission files in the required format for the datathon.

## Technologies Used

*   **Python 3.9+**
*   **Data Manipulation:** `pandas`, `polars`
*   **Machine Learning:** `scikit-learn`, `lightgbm`
*   **Serialization:** `joblib`
*   **Configuration:** `PyYAML`
*   **Numerical Operations:** `numpy`

## Project Structure

```
ecommerce-datathon/
├── data/                         # Contains all raw Parquet data files
│   ├── content_metadata.parquet
│   ├── content_price_rate_review_data.parquet
│   ├── ... (other data files)
│   └── trendyol_metric_group_auc.py # Evaluation script
├── src/                          # Source code for data processing, features, and models
│   ├── data_loader.py            # Loads raw data into pandas DataFrames
│   ├── data_processor.py         # Handles Polars-based data loading and feature engineering
│   ├── features.py               # (Older) Feature engineering functions (pandas-based)
│   ├── model.py                  # Defines ML models (LightGBMModel, PopularityModel, ContentBasedModel)
│   ├── evaluate.py               # Evaluation utilities (e.g., Recall@K)
│   └── utils.py                  # General utility functions
├── config.yaml                   # Configuration file for model parameters and paths
├── train.py                      # Script for training the machine learning model
├── predict.py                    # Script for generating predictions using the trained model
├── model.pkl                     # Trained machine learning model (generated after training)
├── submission.csv                # Example submission file (generated after prediction)
├── README.md                     # This file
├── .gitignore                    # Specifies intentionally untracked files to ignore
└── notebooks/                    # Jupyter notebooks for EDA and prototyping
    └── eda.ipynb
```

## Setup Guide

### Prerequisites

*   Python 3.9 or higher
*   `git` installed on your system

### Cloning the Repository

First, clone the repository to your local machine:

```bash
git clone https://github.com/your-username/ecommerce-datathon.git
cd ecommerce-datathon
```
*(Note: Replace `https://github.com/your-username/ecommerce-datathon.git` with the actual repository URL if different.)*

### Setting up the Environment

It's highly recommended to use a virtual environment to manage dependencies.

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install the required Python packages
pip install -r requirements.txt
```

## Data

The project expects all data files (in Parquet format) to be located in the `data/` directory. These files are typically provided by the datathon organizers. Ensure you have downloaded and placed them correctly.

Key data files include:
*   `train_sessions.parquet`: Training session data with target variables.
*   `test_sessions.parquet`: Test session data for prediction.
*   `content_metadata.parquet`: Static metadata about content items.
*   `user_metadata.parquet`: Static metadata about users.
*   Various `*_log.parquet` files: Logs of user and content interactions (search, sitewide, price, etc.).

## Usage

### Configuration (`config.yaml`)

The `config.yaml` file allows you to configure various aspects of the model, such as hyperparameters for LightGBM and paths.

```yaml
k: 20 # Number of top items to consider (though for submission, all items are ranked)

data_path: data/trendyol-e-ticaret-hackathonu-2025-kaggle/data/train_sessions.parquet # Path to training data (used internally by data_processor)

model:
  name: lightgbm
  params:
    objective: binary
    metric: auc
    boosting_type: gbdt
    num_leaves: 20
    learning_rate: 0.02
    feature_fraction: 0.8
    n_estimators: 200
    reg_alpha: 0.1
    reg_lambda: 0.1
    verbose: -1
    n_jobs: -1
    seed: 42
```
You can modify these parameters to experiment with different model configurations.

### Training the Model

To train the machine learning model, run the `train.py` script. This script will:
1.  Load and preprocess the training data using Polars.
2.  Engineer features from various data sources.
3.  Train a LightGBM model on the processed data.
4.  Evaluate the model's performance on a validation set using the weighted AUC metric.
5.  Save the trained model as `model.pkl`.

```bash
python train.py
```

Upon successful completion, you will see output regarding the model's validation score and feature importances. A `model.pkl` file will be created in the project root.

### Generating Predictions

Once the model is trained, you can use the `predict.py` script to generate predictions on the test dataset. This script will:
1.  Load the trained `model.pkl`.
2.  Load and preprocess the test data.
3.  Generate predictions for each session in the test set.
4.  Save the predictions in the required `submission.csv` format.

```bash
python predict.py
```

A `submission.csv` file will be generated in the project root, ready for submission to the datathon.

### Local Evaluation

The `trendyol_metric_group_auc.py` script (located in the `data/` directory) is provided to calculate the weighted AUC score, which is the primary evaluation metric for the datathon. You can use this script to evaluate your `submission.csv` against a ground truth solution (if available for the test set).

Here's an example of how the `score` function from `trendyol_metric_group_auc.py` can be used (assuming you have a `solution_df` for your test set):

```python
import pandas as pd
from trendyol_metric_group_auc import score # Make sure trendyol_metric_group_auc.py is in your Python path or import it correctly

# Example solution_df (replace with your actual test solution)
solution_df = pd.DataFrame({
    "session_id": ["s1", "s2"],
    "ordered_items": ["c1", "c3"],
    "clicked_items": ["c1 c2", "c3 c4"],
    "all_items": ["c1 c2 c3 c4 c5 c6", "c3 c4 c5 c6 c7 c8"]
})

# Load your generated submission file
submission_df = pd.read_csv("submission.csv")

# Calculate the score
final_score = score(solution_df.copy(), submission_df.copy(), "session_id")
print(f"Local Evaluation Score (Weighted AUC): {final_score:.4f}")
```

## Troubleshooting

*   **Missing Dependencies:** If you encounter `ModuleNotFoundError`, ensure you have activated your virtual environment and installed all packages from `requirements.txt`.
*   **File Not Found Errors:** Verify that all data files are correctly placed in the `data/` directory and that `model.pkl` exists after training.
*   **Feature Mismatch Errors:** (e.g., `LightGBMError: The number of features in data ... is not the same...`) - This project has implemented robust feature handling. If this error reappears, it might indicate an unexpected data characteristic or a new feature engineering step that needs careful alignment between training and prediction.
*   **Incomplete Predictions Error:** (e.g., `predicted and ground truth item sets must be exactly the same. Missing from predictions...`) - This indicates that the prediction output for a session does not contain all the items present in that session. Ensure your prediction logic ranks all items within a session.

## Contributing

Feel free to fork this repository, open issues, or submit pull requests.

## License

This project is open-source and available under the [MIT License](LICENSE).