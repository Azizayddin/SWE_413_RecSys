
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "ml-latest-small"

movies = pd.read_csv(DATA_DIR / "movies.csv")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

print("\n========== ETHICAL ANALYSIS ==========")

# 1. POPULARITY BIAS

movie_stats = ratings.groupby("movieId").agg(
    rating_count=("rating", "count"),
    average_rating=("rating", "mean")
).reset_index()

movie_stats = movie_stats.merge(
    movies,
    on="movieId",
    how="left"
)

most_popular = movie_stats.sort_values(
    "rating_count",
    ascending=False
).head(10)

print("\n1. TOP 10 MOST POPULAR MOVIES")
print(
    most_popular[
        ["title", "rating_count", "average_rating"]
    ].to_string(index=False)
)

# 2. SIMULATE USER PREFERENCES

favorite_genres = ["Comedy", "Animation"]

print("\n2. FILTER BUBBLE AND DIVERSITY")
print("User preferences:", favorite_genres)

# Movies matching at least one favorite genre
matching_movies = movie_stats[
    movie_stats["genres"].apply(
        lambda genres: any(
            genre in genres.split("|")
            for genre in favorite_genres
        )
    )
].copy()

matching_movies = matching_movies[
    matching_movies["rating_count"] >= 10
]

# Sort by rating and popularity
matching_movies = matching_movies.sort_values(
    ["average_rating", "rating_count"],
    ascending=False
)

# 3. STANDARD TOP 10 RECOMMENDATIONS

standard_top10 = matching_movies.head(10).copy()

def count_genres(movie_list):
    genres = set()

    for movie_genres in movie_list["genres"]:
        for genre in movie_genres.split("|"):
            if genre != "(no genres listed)":
                genres.add(genre)

    return len(genres)

standard_diversity = count_genres(standard_top10)

print("\nStandard recommendations:")
print(
    standard_top10[
        ["title", "genres", "average_rating"]
    ].to_string(index=False)
)

print("\nDifferent genres in standard top 10:",
      standard_diversity)

# 4. DIVERSITY-ORIENTED RECOMMENDATIONS

diverse_recommendations = []
used_genres = set()

for _, movie in matching_movies.iterrows():

    movie_genres = [
        genre for genre in movie["genres"].split("|")
        if genre != "(no genres listed)"
    ]

    new_genres = set(movie_genres) - used_genres

    if new_genres:
        diverse_recommendations.append(movie)
        used_genres.update(movie_genres)

    if len(diverse_recommendations) == 10:
        break

diverse_top10 = pd.DataFrame(diverse_recommendations)

diverse_count = count_genres(diverse_top10)

print("\nDiversity-oriented recommendations:")
print(
    diverse_top10[
        ["title", "genres", "average_rating"]
    ].to_string(index=False)
)

print("\nDifferent genres in diversity-oriented top 10:",
      diverse_count)

# 5. COMPARISON

print("\n3. DIVERSITY COMPARISON")
print("Standard recommendation diversity:", standard_diversity)
print("Diversity-oriented recommendation diversity:", diverse_count)

# 6. POPULARITY VISUALIZATION

chart_data = most_popular.sort_values(
    "rating_count",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    chart_data["title"],
    chart_data["rating_count"]
)

plt.xlabel("Number of Ratings")
plt.ylabel("Movie")
plt.title("Popularity Bias: Top 10 Most Rated Movies")

plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "ethical_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nEthical analysis completed successfully!")
print("Chart saved as ethical_analysis.png")
