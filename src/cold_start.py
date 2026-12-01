
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "ml-latest-small"

movies = pd.read_csv(DATA_DIR / "movies.csv")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

print("\n========== COLD START SOLUTION ==========")

new_user_favorite_genres = ["Comedy", "Animation"]

print("\nNew user has no rating history.")
print("Favorite genres:", new_user_favorite_genres)

def recommend_for_new_user(favorite_genres, movies, ratings, top_n=10):

    matching_movies = movies[
        movies["genres"].apply(
            lambda genres: any(
                genre in genres.split("|")
                for genre in favorite_genres
            )
        )
    ].copy()

    movie_statistics = ratings.groupby("movieId").agg(
        average_rating=("rating", "mean"),
        rating_count=("rating", "count")
    ).reset_index()

    recommendations = matching_movies.merge(
        movie_statistics,
        on="movieId",
        how="left"
    )

    recommendations["average_rating"] = (
        recommendations["average_rating"].fillna(0)
    )

    recommendations["rating_count"] = (
        recommendations["rating_count"].fillna(0)
    )

    recommendations = recommendations[
        recommendations["rating_count"] >= 10
    ]

    recommendations = recommendations.sort_values(
        by=["average_rating", "rating_count"],
        ascending=False
    )

    return recommendations[
        ["title", "genres", "average_rating", "rating_count"]
    ].head(top_n)


recommended_movies = recommend_for_new_user(
    new_user_favorite_genres,
    movies,
    ratings
)

print("\nRecommended movies for the new user:\n")
print(recommended_movies.to_string(index=False))

print("\nCold Start solution completed successfully!")
