import pandas as pd

def recall_at_k(recommendations: dict, ground_truth: pd.DataFrame, k: int) -> float:
    """
    Calculates the mean Recall@K for a set of recommendations.

    Args:
        recommendations (dict): A dictionary where keys are user_ids and values are lists
                              of recommended product_ids.
        ground_truth (pd.DataFrame): A DataFrame with user_id and product_id columns
                                     representing the actual items users interacted with.
        k (int): The number of recommendations to consider (the 'K' in Recall@K).

    Returns:
        float: The mean Recall@K score across all users.
    """
    total_recall = 0.0
    num_users = 0

    # Group ground truth by user for efficient lookup
    true_items_by_user = ground_truth.groupby('user_id')['product_id'].apply(list)

    for user_id, recommended_items in recommendations.items():
        if user_id in true_items_by_user:
            true_items = set(true_items_by_user[user_id])
            # Consider only the top K recommendations
            top_k_recs = set(recommended_items[:k])

            # Number of relevant items that were recommended
            hits = len(top_k_recs.intersection(true_items))

            if len(true_items) > 0:
                recall = hits / len(true_items)
                total_recall += recall
                num_users += 1

    # Calculate the mean recall
    mean_recall = total_recall / num_users if num_users > 0 else 0.0
    return mean_recall