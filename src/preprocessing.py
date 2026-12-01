
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "ml-latest-small"

movies = pd.read_csv(DATA_DIR / "movies.csv")

print("\n========== DATA PREPROCESSING ==========")

movies["genres_list"] = movies["genres"].apply(
    lambda x: x.split("|") if x != "(no genres listed)" else []
)

mlb = MultiLabelBinarizer()

genre_features = mlb.fit_transform(movies["genres_list"])

genre_df = pd.DataFrame(
    genre_features,
    columns=mlb.classes_
)

movies_processed = pd.concat(
    [movies[["movieId", "title"]], genre_df],
    axis=1
)

print("\nTotal movies:", len(movies_processed))
print("Total genre features:", len(mlb.classes_))

print("\nGenre categories:")
print(list(mlb.classes_))

print("\nFirst five processed movies:")
print(movies_processed.head())

OUTPUT_DIR = PROJECT_DIR / "data"
OUTPUT_DIR.mkdir(exist_ok=True)

movies_processed.to_csv(
    OUTPUT_DIR / "movies_processed.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")
print("========== PREPROCESSING COMPLETED ==========")
