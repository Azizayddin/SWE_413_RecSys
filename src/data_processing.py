
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "ml-latest-small"

movies = pd.read_csv(DATA_DIR / "movies.csv")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

print("\n========== MOVIE RECOMMENDATION SYSTEM ==========")

print("\n1. DATASET INFORMATION")
print("Total movies:", len(movies))
print("Total ratings:", len(ratings))
print("Total users:", ratings["userId"].nunique())

print("\n2. FIRST FIVE MOVIES")
print(movies.head())

print("\n3. FIRST FIVE RATINGS")
print(ratings.head())

print("\n4. MISSING VALUES")
print("Movies:")
print(movies.isnull().sum())

print("\nRatings:")
print(ratings.isnull().sum())

print("\n5. MOST RATED MOVIES")

movie_counts = ratings.groupby("movieId").size()

most_rated = movie_counts.sort_values(
    ascending=False
).head(10)

most_rated_movies = movies.merge(
    most_rated.rename("rating_count"),
    on="movieId"
)

print(
    most_rated_movies[
        ["title", "rating_count"]
    ].sort_values(
        by="rating_count",
        ascending=False
    )
)

print("\n========== ANALYSIS COMPLETED ==========")
