
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

movies = pd.read_csv(DATA_DIR / "movies_processed.csv")
ratings = pd.read_csv(DATA_DIR / "ml-latest-small" / "ratings.csv")

print("\n========== HYBRID RECOMMENDATION ==========")

genre_features = movies.drop(columns=["movieId", "title"])
content_similarity = cosine_similarity(genre_features)

user_movie_matrix = ratings.pivot_table(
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

def recommend_hybrid(user_id, movie_title, number_of_recommendations=10):

    if user_id not in user_movie_matrix.index:
        print("User not found:", user_id)
        return

    movie_indices = movies.index[
        movies["title"] == movie_title
    ].tolist()

    if not movie_indices:
        print("Movie not found:", movie_title)
        return

    movie_index = movie_indices[0]
    movie_id = movies.iloc[movie_index]["movieId"]

    content_scores = content_similarity[movie_index]

    content_scores = pd.Series(
        content_scores,
        index=movies["movieId"]
    )

    similar_users = user_similarity_df[user_id].drop(user_id)
    top_users = similar_users.nlargest(5)

    similar_ratings = ratings[
        ratings["userId"].isin(top_users.index)
    ].copy()

    similar_ratings["weighted_rating"] = (
        similar_ratings["rating"]
        * similar_ratings["userId"].map(top_users)
    )

    collaborative_scores = similar_ratings.groupby(
        "movieId"
    ).agg(
        weighted_sum=("weighted_rating", "sum"),
        similarity_sum=("userId", lambda x: x.map(top_users).sum())
    )

    collaborative_scores["cf_score"] = (
        collaborative_scores["weighted_sum"]
        / collaborative_scores["similarity_sum"]
    )

    collaborative_scores["cf_score"] = (
        collaborative_scores["cf_score"] / 5
    )

    results = pd.DataFrame({
        "movieId": movies["movieId"],
        "content_score": movies["movieId"].map(content_scores)
    })

    results = results.merge(
        collaborative_scores[["cf_score"]],
        left_on="movieId",
        right_index=True,
        how="left"
    )

    watched_movies = user_movie_matrix.loc[user_id].dropna().index

    results = results[
        ~results["movieId"].isin(watched_movies)
    ]

    results = results[
        results["movieId"] != movie_id
    ]

    results["cf_score"] = results["cf_score"].fillna(0)

    results["hybrid_score"] = (
        0.5 * results["content_score"]
        + 0.5 * results["cf_score"]
    )

    results = results.sort_values(
        by="hybrid_score",
        ascending=False
    ).head(number_of_recommendations)

    results = results.merge(
        movies[["movieId", "title"]],
        on="movieId"
    )

    print("\nHybrid recommendations")
    print("User:", user_id)
    print("Selected movie:", movie_title)
    print("-----------------------------------")

    print(
        results[
            ["title", "content_score", "cf_score", "hybrid_score"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    recommend_hybrid(1, "Toy Story (1995)")


print("\n========== HYBRID RECOMMENDATION COMPLETED ==========")
