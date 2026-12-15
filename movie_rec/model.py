"""Learn a small movie subspace, then fold new ratings into it."""

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import Dataset, Movie, display_title

DEFAULT_RANK = 48
DEFAULT_RIDGE = 0.2


@dataclass(frozen=True)
class Recommendation:
    movie: Movie
    score: float
    because: Movie | None = None


def _preferences(stars: np.ndarray) -> np.ndarray:
    """Missing entries and 2.5 stars are neutral. Limit the weight of dislikes."""
    x = np.maximum(stars - 2.5, -1.0)
    x[stars == 0] = 0
    return x


def _factors(ratings: np.ndarray, rank: int, ridge: float) -> np.ndarray:
    """Compute the truncated SVD from the smaller user-side Gram matrix."""
    if not 1 <= rank <= min(ratings.shape):
        raise ValueError(f"Rank must be between 1 and {min(ratings.shape)}")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("Ridge must be finite and nonnegative")
    x = _preferences(ratings.astype(np.float32, copy=False))
    # Reduce the influence of prolific reviewers without erasing it.
    x /= np.sqrt(np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True)))
    eigenvalues, u = np.linalg.eigh(x @ x.T)
    # Discard numerical null directions, especially important for ridge=0.
    cutoff = np.finfo(x.dtype).eps * len(x) * eigenvalues[-1]
    keep = np.flatnonzero(eigenvalues > cutoff)[-rank:]
    if not len(keep):
        raise ValueError("No non-neutral ratings to learn from")
    penalty = ridge * eigenvalues[-1]
    # X.T @ U = V @ diag(sigma). Fold the shrinkage into the item factors.
    return (x.T @ u[:, keep]) / np.sqrt(eigenvalues[keep] + penalty)


def _key(title: str) -> str:
    text = unicodedata.normalize("NFKD", title.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", text))


class Recommender:
    """A reusable catalog and movie vectors, with no user histories stored."""

    def __init__(self, movies: tuple[Movie, ...], factors: np.ndarray, likes: np.ndarray):
        self.movies = movies
        self.factors = factors
        self.likes = likes
        self._columns = {movie.id: i for i, movie in enumerate(movies)}
        if len(self._columns) != len(movies) or likes.shape != (len(movies),):
            raise ValueError("Expected one popularity count per unique movie")
        if (
            factors.ndim != 2
            or factors.shape[0] != len(movies)
            or not np.isfinite(factors).all()
        ):
            raise ValueError("Invalid movie factors")
        self._norms = np.linalg.norm(factors, axis=1)

    @classmethod
    def fit(
        cls, data: Dataset, rank: int = DEFAULT_RANK, ridge: float = DEFAULT_RIDGE
    ) -> "Recommender":
        if data.ratings.shape != (len(data.user_ids), len(data.movies)):
            raise ValueError("Ratings must have one row per user and one column per movie")
        factors = _factors(data.ratings, rank, ridge)
        likes = np.count_nonzero(data.ratings >= 4, axis=0)
        return cls(data.movies, factors, likes)

    def save(self, path: Path) -> None:
        """Store numeric arrays and JSON metadata without pickling Python objects."""
        catalog = [(m.id, m.title, m.genres) for m in self.movies]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            tmp = Path(temp) / "model.npz"
            np.savez_compressed(
                tmp, catalog=json.dumps(catalog), factors=self.factors, likes=self.likes
            )
            tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Recommender":
        with np.load(path, allow_pickle=False) as arrays:
            catalog = json.loads(arrays["catalog"].item())
            movies = tuple(Movie(i, title, tuple(genres)) for i, title, genres in catalog)
            return cls(movies, arrays["factors"], arrays["likes"])

    @cached_property
    def _titles(self) -> list[str]:
        return [_key(movie.title) for movie in self.movies]

    def search(self, query: str, k: int = 10) -> list[Movie]:
        """Case- and accent-insensitive title search, ordered by number of likes."""
        key = _key(display_title(query))
        if not key or k < 1:
            raise ValueError("Enter a title and a positive result count")
        hits = [i for i, title in enumerate(self._titles) if key in title]
        hits.sort(key=lambda i: -self.likes[i])
        return [self.movies[i] for i in hits[:k]]

    def _column(self, movie_id: int) -> int:
        if movie_id not in self._columns:
            raise ValueError(f"Unknown movie ID {movie_id}")
        return self._columns[movie_id]

    def resolve(self, query: str) -> Movie:
        """Accept a movie ID, exact title (year optional), or unique partial title."""
        query = query.strip()
        if query.isdecimal():
            return self.movies[self._column(int(query))]
        key = _key(display_title(query))
        exact = [
            self.movies[i]
            for i, title in enumerate(self._titles)
            if key == title or key == re.sub(r" \d{4}$", "", title)
        ]
        hits = exact or self.search(query)
        if not hits:
            raise ValueError(f"No movie found for {query!r}. Try a shorter title.")
        if len(hits) > 1:
            choices = ", ".join(f"{m.id} {m.title}" for m in hits[:4])
            raise ValueError(f"Ambiguous title {query!r}. Use a movie ID, e.g. {choices}")
        return hits[0]

    def _profile(self, ratings: Mapping[int, float]) -> tuple[np.ndarray, np.ndarray]:
        indices = np.array([self._column(i) for i in ratings], dtype=int)
        stars = np.asarray(list(ratings.values()), dtype=float)
        if not np.isin(stars, np.arange(0.5, 5.5, 0.5)).all():
            raise ValueError("Ratings must be between 0.5 and 5 in half-star steps")
        # Normalize each seed so that one blockbuster cannot drown out a niche favorite.
        norms = self._norms[indices]
        weights = np.divide(
            _preferences(stars), norms, out=np.zeros_like(stars), where=norms > 0
        )
        return indices, weights.astype(np.float32)

    def _top(
        self, scores: np.ndarray, seen: np.ndarray, k: int, genre: str | None = None
    ) -> np.ndarray:
        if k < 1:
            raise ValueError("Number of results must be positive")
        eligible = self._norms > 0
        if genre:
            selected = np.array(
                [
                    any(g.casefold() == genre.casefold() for g in movie.genres)
                    for movie in self.movies
                ]
            )
            if not selected.any():
                raise ValueError(f"Unknown genre {genre!r}")
            eligible &= selected
        eligible[seen] = False
        candidates = np.flatnonzero(eligible)
        order = np.argsort(-scores[candidates], kind="stable")
        return candidates[order[:k]]

    def popular(
        self, exclude: Iterable[int] = (), k: int = 10, genre: str | None = None
    ) -> list[Recommendation]:
        """Rank eligible movies by count of four- and five-star ratings."""
        seen = np.array([self._column(i) for i in exclude], dtype=int)
        top = self._top(self.likes, seen, k, genre)
        return [Recommendation(self.movies[i], float(self.likes[i])) for i in top]

    def recommend(
        self, ratings: Mapping[int, float], k: int = 10, genre: str | None = None
    ) -> list[Recommendation]:
        """Project a sparse profile, exclude rated titles, and rank the rest."""
        seen, weights = self._profile(ratings)
        seeds = self.factors[seen]
        profile = weights @ seeds
        if not (weights > 0).any() or not profile.any():
            return self.popular(ratings, k, genre)

        scores = self.factors @ profile
        top = self._top(scores, seen, k, genre)
        results = []
        for i in top:
            # Each term is that seed's additive contribution to this movie's score.
            terms = (seeds @ self.factors[i]) * weights
            terms[weights <= 0] = 0
            best = terms.argmax()
            reason = self.movies[seen[best]] if terms[best] > 0 else None
            results.append(Recommendation(self.movies[i], float(scores[i]), reason))
        return results

    def similar(self, movie_id: int, k: int = 10) -> list[Recommendation]:
        """Rank by cosine similarity, discounting candidates with few positive ratings."""
        i = self._column(movie_id)
        if not self._norms[i]:
            raise ValueError(f"No rating signal for {self.movies[i].title}")
        dots = self.factors @ self.factors[i]
        scores = np.divide(
            dots, self._norms * self._norms[i], out=np.zeros_like(dots), where=self._norms > 0
        )
        scores *= self.likes / (self.likes + 5)
        top = self._top(scores, np.array([i]), k)
        return [Recommendation(self.movies[j], float(scores[j])) for j in top]
