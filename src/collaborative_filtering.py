
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "ml-latest-small"
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

print("\n========== COLLABORATIVE FILTERING ==========")

user_movie_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)

print("\nUser-movie matrix shape:")
print(user_movie_matrix.shape)

user_movie_matrix_filled = user_movie_matrix.fillna(0)

user_similarity = cosine_similarity(
    user_movie_matrix_filled
)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

print("\nUser similarity matrix shape:")
print(user_similarity_df.shape)

def recommend_movies_for_user(user_id, number_of_recommendations=10):

    if user_id not in user_movie_matrix.index:
        print("User not found:", user_id)
        return

    similar_users = user_similarity_df[user_id].drop(user_id)

    similar_users = similar_users.sort_values(
        ascending=False
    )

    top_users = similar_users.head(5)

    watched_movies = user_movie_matrix.loc[user_id].dropna().index

    recommendations = ratings[
        ratings["userId"].isin(top_users.index)
    ]

    recommendations = recommendations[
        ~recommendations["movieId"].isin(watched_movies)
    ]

    recommendations = recommendations.groupby(
        "movieId"
    )["rating"].mean().sort_values(ascending=False)

    movies = pd.read_csv(DATA_DIR / "movies.csv")

    recommendations = recommendations.head(
        number_of_recommendations
    ).reset_index()

    recommendations = recommendations.merge(
        movies[["movieId", "title"]],
        on="movieId"
    )

    print("\nRecommendations for user:", user_id)
    print("-----------------------------------")

    for _, row in recommendations.iterrows():
        print(
            row["title"],
            "| Predicted rating:",
            round(row["rating"], 2)
        )


if __name__ == "__main__":
    recommend_movies_for_user(1)
