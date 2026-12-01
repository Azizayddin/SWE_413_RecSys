
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "ml-latest-small"

ratings = pd.read_csv(DATA_DIR / "ratings.csv")

print("\n========== MODEL EVALUATION ==========")

train_data, test_data = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

print("\nTraining ratings:", len(train_data))
print("Testing ratings:", len(test_data))

user_movie_matrix = train_data.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)

user_movie_filled = user_movie_matrix.fillna(0)

user_similarity = cosine_similarity(user_movie_filled)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

global_mean = train_data["rating"].mean()

predictions = []

for _, row in test_data.iterrows():

    user_id = row["userId"]
    movie_id = row["movieId"]

    if movie_id not in user_movie_matrix.columns:
        predictions.append(global_mean)
        continue

    movie_ratings = user_movie_matrix[movie_id].dropna()

    similarities = user_similarity_df.loc[
        user_id, movie_ratings.index
    ]

    similarities = similarities.drop(
        labels=user_id,
        errors="ignore"
    )

    movie_ratings = movie_ratings.drop(
        labels=user_id,
        errors="ignore"
    )

    if len(similarities) == 0 or similarities.abs().sum() == 0:
        predicted_rating = global_mean
    else:
        predicted_rating = (
            (similarities * movie_ratings).sum()
            / similarities.abs().sum()
        )

    predicted_rating = np.clip(predicted_rating, 0.5, 5.0)

    predictions.append(predicted_rating)

rmse = np.sqrt(
    mean_squared_error(
        test_data["rating"],
        predictions
    )
)

print("\nRMSE:", round(rmse, 4))

evaluation_data = test_data.copy()
evaluation_data["predicted_rating"] = predictions

evaluation_data["relevant"] = (
    evaluation_data["rating"] >= 4.0
)

precision_scores = []
recall_scores = []

for user_id, user_data in evaluation_data.groupby("userId"):

    top_10 = user_data.sort_values(
        by="predicted_rating",
        ascending=False
    ).head(10)

    relevant_count = user_data["relevant"].sum()

    precision = top_10["relevant"].sum() / 10

    if relevant_count > 0:
        recall = top_10["relevant"].sum() / relevant_count
        recall_scores.append(recall)

    precision_scores.append(precision)

precision_at_10 = np.mean(precision_scores)
recall_at_10 = np.mean(recall_scores)

print("Precision@10:", round(precision_at_10, 4))
print("Recall@10:", round(recall_at_10, 4))

print("\n========== EVALUATION COMPLETED ==========")
