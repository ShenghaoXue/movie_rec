"""Search and recommend movies by title or ID.

    import movie_rec as movies
    movies.search("matrix", k=3)
    movies.similar("The Matrix", k=3)
    movies.recommend({"The Matrix": 5, "Inception": 4.5}, k=3)

Use Session to keep ratings in memory across queries. The first query
prepares MovieLens and caches the model in the same directory as the CLI.
"""

from .api import Session, recommend, search, similar
from .data import Dataset, Movie, download, load_data
from .model import Recommendation, Recommender

__all__ = [
    "Session",
    "recommend",
    "search",
    "similar",
    "Dataset",
    "Movie",
    "Recommendation",
    "Recommender",
    "download",
    "load_data",
]
