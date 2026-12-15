"""Compare full-catalog rankings for users withheld from training."""

from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .model import DEFAULT_RANK, DEFAULT_RIDGE, Recommendation, Recommender


@dataclass(frozen=True)
class Metrics:
    precision: float
    recall: float
    ndcg: float
    hit_rate: float


@dataclass(frozen=True)
class Evaluation:
    train_users: int
    held_out: int
    evaluated: int
    popularity: Metrics
    projection: Metrics


def _split(rows: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    shuffled = np.random.default_rng(seed).permutation(rows)
    size = int(np.ceil(len(rows) * 0.2))
    return shuffled[size:], shuffled[:size]


def _metrics(picks: list[Recommendation], truth: set[int], k: int) -> np.ndarray:
    hits = np.array([pick.movie.id in truth for pick in picks[:k]])
    discount = 1 / np.log2(np.arange(k) + 2)
    ideal = discount[: min(k, len(truth))].sum()
    dcg = hits @ discount[: len(hits)]
    return np.array([hits.sum() / k, hits.sum() / len(truth), dcg / ideal, hits.any()])


def evaluate(
    data: Dataset,
    *,
    rank: int = DEFAULT_RANK,
    ridge: float = DEFAULT_RIDGE,
    k: int = 10,
    known: int = 5,
    seed: int = 42,
    validation: bool = False,
) -> Evaluation:
    """Reveal a random profile per new user. Score against all remaining likes."""
    if k < 1 or known < 1:
        raise ValueError("Both k and the number of known ratings must be positive")
    train, held = _split(np.arange(len(data.user_ids)), seed)
    if validation:
        # Keep the original test users completely out of hyperparameter selection.
        train, held = _split(train, seed + 1)
    model = Recommender.fit(
        Dataset(data.movies, data.user_ids[train], data.ratings[train]), rank, ridge
    )
    rng = np.random.default_rng(seed)
    popularity, projection = [], []
    for row in data.ratings[held]:
        rated = np.flatnonzero(row)
        if len(rated) <= known:
            continue
        sample = rng.choice(rated, size=known, replace=False)
        profile = {data.movies[i].id: float(row[i]) for i in sample}
        truth = {data.movies[i].id for i in np.flatnonzero(row >= 4)} - profile.keys()
        if not truth:
            continue
        popularity.append(_metrics(model.popular(profile, k), truth, k))
        projection.append(_metrics(model.recommend(profile, k), truth, k))

    if not projection:
        raise ValueError("No users with held-out likes. Try a smaller --known value.")
    return Evaluation(
        len(train),
        len(held),
        len(projection),
        Metrics(*np.mean(popularity, axis=0).tolist()),
        Metrics(*np.mean(projection, axis=0).tolist()),
    )
