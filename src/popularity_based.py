
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "ml-latest-small"

movies = pd.read_csv(DATA_DIR / "movies.csv")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

print("\n========== POPULARITY-BASED RECOMMENDATION ==========")

movie_stats = ratings.groupby("movieId").agg(
    average_rating=("rating", "mean"),
    rating_count=("rating", "count")
).reset_index()

minimum_votes = movie_stats["rating_count"].quantile(0.60)


overall_average = ratings["rating"].mean()

movie_stats["weighted_rating"] = (
    (movie_stats["rating_count"] /
     (movie_stats["rating_count"] + minimum_votes))
    * movie_stats["average_rating"]
    +
    (minimum_votes /
     (movie_stats["rating_count"] + minimum_votes))
    * overall_average
)

popular_movies = movie_stats.merge(
    movies[["movieId", "title"]],
    on="movieId"
)

popular_movies = popular_movies.sort_values(
    by="weighted_rating",
    ascending=False
)

print("\nTop 10 popular movies:")
print("-----------------------------------")

print(
    popular_movies[
        ["title", "average_rating", "rating_count", "weighted_rating"]
    ].head(10).to_string(index=False)
)

print("\n========== POPULARITY ANALYSIS COMPLETED ==========")
