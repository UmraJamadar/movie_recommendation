import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import requests
import os
import zipfile
import io


DATA_DIR = "data"
MOVIES_FILE = os.path.join(DATA_DIR, "movies.csv")
RATINGS_FILE = os.path.join(DATA_DIR, "ratings.csv")
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download_data():
    """Download MovieLens dataset if not already present."""
    if os.path.exists(MOVIES_FILE) and os.path.exists(RATINGS_FILE):
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading MovieLens dataset...")

    response = requests.get(MOVIELENS_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        for name in z.namelist():
            if name.endswith("movies.csv"):
                with z.open(name) as f:
                    with open(MOVIES_FILE, "wb") as out:
                        out.write(f.read())
            elif name.endswith("ratings.csv"):
                with z.open(name) as f:
                    with open(RATINGS_FILE, "wb") as out:
                        out.write(f.read())

    print("Dataset downloaded successfully.")


def load_data():
    """Load and return movies and ratings dataframes."""
    download_data()
    movies = pd.read_csv(MOVIES_FILE)
    ratings = pd.read_csv(RATINGS_FILE)
    return movies, ratings


def build_user_movie_matrix(ratings):
    """Build user-movie pivot table."""
    matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating")
    return matrix


def get_movie_similarity_matrix(user_movie_matrix):
    """Compute item-item cosine similarity."""
    # Fill NaN with 0 for similarity computation
    matrix_filled = user_movie_matrix.fillna(0)
    similarity = cosine_similarity(matrix_filled.T)
    sim_df = pd.DataFrame(
        similarity,
        index=user_movie_matrix.columns,
        columns=user_movie_matrix.columns,
    )
    return sim_df


def get_recommendations(movie_title, movies, user_movie_matrix, sim_matrix, top_n=10):
    """
    Given a movie title, return top_n similar movies.
    Returns a DataFrame with Title and Genre columns.
    """
    # Find matching movie (case-insensitive partial match)
    match = movies[movies["title"].str.lower().str.contains(movie_title.lower(), na=False)]

    if match.empty:
        return None, f"No movie found matching '{movie_title}'. Try a different title."

    # Use first match
    movie_id = match.iloc[0]["movieId"]
    movie_name = match.iloc[0]["title"]

    if movie_id not in sim_matrix.columns:
        return None, f"'{movie_name}' doesn't have enough ratings for recommendations."

    # Get similarity scores
    scores = sim_matrix[movie_id].drop(index=movie_id).sort_values(ascending=False)
    top_ids = scores.head(top_n).index.tolist()

    # Get movie details
    recommended = movies[movies["movieId"].isin(top_ids)].copy()
    recommended["similarity_score"] = recommended["movieId"].map(scores)
    recommended = recommended.sort_values("similarity_score", ascending=False)
    recommended = recommended[["title", "genres", "similarity_score"]].rename(
        columns={"title": "Movie Title", "genres": "Genres", "similarity_score": "Match Score"}
    )
    recommended["Match Score"] = recommended["Match Score"].round(3)

    return recommended, movie_name


def search_movies(query, movies):
    """Search movies by partial title match."""
    results = movies[movies["title"].str.lower().str.contains(query.lower(), na=False)]
    return results["title"].tolist()[:10]
