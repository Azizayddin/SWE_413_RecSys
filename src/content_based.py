
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
movies = pd.read_csv(DATA_DIR / "movies_processed.csv")

genre_features = movies.drop(columns=["movieId", "title"])

similarity_matrix = cosine_similarity(genre_features)

def recommend_movies(movie_title, number_of_recommendations=10):

    movie_indices = movies.index[
        movies["title"] == movie_title
    ].tolist()

    if not movie_indices:
        print("Movie not found:", movie_title)
        return

    movie_index = movie_indices[0]

    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = [
        item for item in similarity_scores
        if item[0] != movie_index
    ]

    top_movies = similarity_scores[
        :number_of_recommendations
    ]

    print("\nRecommendations for:", movie_title)
    print("-----------------------------------")

    for index, score in top_movies:
        print(
            movies.iloc[index]["title"],
            "| Similarity:",
            round(score, 3)
        )


if __name__ == "__main__":
    recommend_movies("Toy Story (1995)")
