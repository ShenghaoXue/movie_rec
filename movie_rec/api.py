"""Title-friendly queries for Python and the command line."""

from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from typing import TypeVar
from zipfile import BadZipFile

from .data import Movie, load_data
from .model import Recommendation, Recommender

MovieRef = str | int | Movie
Ratings = Mapping[MovieRef, float]
_T = TypeVar("_T", Movie, Recommendation)


class _Results(list[_T]):
    """Keep the original objects, but print one movie per line at the prompt."""

    def __repr__(self) -> str:
        lines = []
        for i, item in enumerate(self, 1):
            if isinstance(item, Movie):
                genres = f"  ·  {', '.join(item.genres)}" if item.genres else ""
                lines.append(f"{item.id:6}  {item.title}{genres}")
            else:
                note = f"  ·  because you liked {item.because.title}" if item.because else ""
                lines.append(f"{i:2}. {item.movie.title}  [{item.movie.id}]{note}")
        return "\n".join(lines) or "[]"


def _count(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, Integral):
        raise TypeError("Use a whole number for k, e.g. k=5.")
    return int(k)


class Session:
    """Reuse the cached model and keep a personal set of ratings in memory.

    The first session in a new data directory downloads MovieLens and trains
    the default model. Pass user=1 to start with MovieLens user 1's ratings.
    Use session.model for the underlying ID-based Recommender.
    """

    def __init__(self, data_dir: str | Path = "data", *, user: int | None = None) -> None:
        if user is not None and (isinstance(user, bool) or not isinstance(user, Integral)):
            raise TypeError("Use a MovieLens user ID, e.g. user=1.")
        directory = Path(data_dir)
        path = directory / "model.npz"
        data = None
        if path.exists():
            try:
                self.model = Recommender.load(path)
            except (ValueError, KeyError, BadZipFile, EOFError) as exc:
                raise ValueError(
                    f"Invalid cache {path}. Rebuild with the movie-rec train command."
                ) from exc
        else:
            data = load_data(directory)
            self.model = Recommender.fit(data)
            self.model.save(path)
        self._ratings: dict[int, float] = {}
        if user is not None:
            self._ratings = (data or load_data(directory)).profile(user)

    def __repr__(self) -> str:
        return f"<Session movies={len(self.model.movies):,} ratings={len(self._ratings)}>"

    @property
    def ratings(self) -> dict[int, float]:
        """A copy of the current ratings, keyed by movie ID."""
        return self._ratings.copy()

    def search(self, query: str, *, k: int = 10) -> list[Movie]:
        """Find up to k movies by part of a title, most liked first."""
        if not isinstance(query, str):
            raise TypeError('Search by title, e.g. search("matrix").')
        return _Results(self.model.search(query, _count(k)))

    def resolve(self, movie: MovieRef) -> Movie:
        """Look up a title, ID, or Movie from search in this catalog."""
        if isinstance(movie, Movie):
            movie = movie.id
        if isinstance(movie, Integral) and not isinstance(movie, bool):
            if movie < 0:
                raise ValueError(f"Unknown movie ID {movie}")
            movie = str(movie)
        if not isinstance(movie, str):
            raise TypeError("Use a movie title, integer ID or Movie from search.")
        return self.model.resolve(movie)

    def similar(self, movie: MovieRef, *, k: int = 10) -> list[Recommendation]:
        """Find movies with audiences similar to the given title, ID or Movie."""
        return _Results(self.model.similar(self.resolve(movie).id, _count(k)))

    def recommend(
        self,
        ratings: Ratings | None = None,
        *,
        k: int = 10,
        genre: str | None = None,
        remember: bool = False,
    ) -> list[Recommendation]:
        """Rank unseen movies. Extra ratings apply only to this call by default.

        Use remember=True to keep the new ratings for subsequent queries.
        Re-rating a movie by title or ID replaces its previous rating.
        """
        if genre is not None and not isinstance(genre, str):
            raise TypeError('Use a genre name, e.g. genre="Sci-Fi".')
        profile = self.ratings
        if ratings is not None:
            if not isinstance(ratings, Mapping):
                raise TypeError('Map titles or IDs to stars, e.g. {"The Matrix": 5}.')
            for movie, stars in ratings.items():
                if isinstance(stars, bool) or not isinstance(stars, Real):
                    raise TypeError(f"Use a numeric rating for {movie!r}, e.g. 4.5.")
                profile[self.resolve(movie).id] = stars
        picks = self.model.recommend(profile, _count(k), genre)
        if remember:
            self._ratings = profile
        return _Results(picks)

    def rate(
        self, movie: MovieRef, stars: float, *, k: int = 10, genre: str | None = None
    ) -> list[Recommendation]:
        """Remember a rating (0.5 to 5 in half-star steps) and return updated picks."""
        return self.recommend({movie: stars}, k=k, genre=genre, remember=True)


def search(query: str, *, k: int = 10, data_dir: str | Path = "data") -> list[Movie]:
    """Look up titles, IDs and genres, e.g. search("matrix", k=3)."""
    return Session(data_dir).search(query, k=k)


def similar(
    movie: MovieRef, *, k: int = 10, data_dir: str | Path = "data"
) -> list[Recommendation]:
    """Find movies with similar audiences, e.g. similar("The Matrix", k=3)."""
    return Session(data_dir).similar(movie, k=k)


def recommend(
    ratings: Ratings | None = None,
    *,
    k: int = 10,
    genre: str | None = None,
    user: int | None = None,
    data_dir: str | Path = "data",
) -> list[Recommendation]:
    """Rank unseen movies, e.g. recommend({"The Matrix": 5, 1: 4.5}, k=3).

    Map titles, movie IDs or search results to stars (0.5 to 5 in half-star
    steps). Ratings override the optional MovieLens user's history. Omit
    both for popular movies. Use Session for repeated queries.
    """
    return Session(data_dir, user=user).recommend(ratings, k=k, genre=genre)
