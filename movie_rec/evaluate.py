"""Compare full-catalog rankings for users withheld from training."""

from dataclasses import make_dataclass
from functools import partial

import numpy as np

from .data import Dataset
from .model import Recommender

_row = partial(make_dataclass, frozen=True, namespace={"__module__": __name__})
Metrics = _row("Metrics", [(key, float) for key in ("precision", "recall", "ndcg", "hit_rate")])
_counts = [(name, int) for name in ("train_users", "held_out", "evaluated")]
Evaluation = _row("Evaluation", [*_counts, ("popularity", Metrics), ("projection", Metrics)])


def _split(rows: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    shuffled = np.random.default_rng(seed).permutation(rows)
    size = int(np.ceil(len(rows) * 0.2))
    return shuffled[size:], shuffled[:size]


def _metrics(picks, truth, k):
    hits = np.array([pick.movie.id in truth for pick in picks[:k]])
    discount = 1 / np.log2(np.arange(min(k, max(len(hits), len(truth)))) + 2)
    ndcg = hits @ discount[: len(hits)] / discount[: len(truth)].sum()
    count = hits.sum()
    return np.array([count / k, count / len(truth), ndcg, count > 0])


def evaluate(data: Dataset, *, k=10, known=5, seed=42, validation=False, **fit) -> Evaluation:
    """Pass rank and ridge to Recommender.fit, then score new users' hidden likes."""
    if k < 1 or known < 1:
        raise ValueError("Both k and the number of known ratings must be positive")
    train, held = _split(np.arange(len(data.user_ids)), seed)
    if validation:  # Split only the development users, leaving the test set untouched.
        train, held = _split(train, seed + 1)
    training = Dataset(data.movies, data.user_ids[train], data.ratings[train])
    model = Recommender.fit(training, **fit)
    methods = model.popular, model.recommend
    rng = np.random.default_rng(seed)
    scores = []
    for row in (data.ratings[i] for i in held):
        rated = np.flatnonzero(row)
        if len(rated) <= known:
            continue
        sample = rng.choice(rated, size=known, replace=False)
        profile = {data.movies[i].id: float(row[i]) for i in sample}
        truth = {data.movies[i].id for i in np.flatnonzero(row >= 4)} - profile.keys()
        if truth:
            scores.append([_metrics(rank_fn(profile, k), truth, k) for rank_fn in methods])
    if not scores:
        raise ValueError("No users with held-out likes. Try a smaller --known value.")
    means = [Metrics(*row) for row in np.mean(scores, axis=0).tolist()]
    return Evaluation(len(train), len(held), len(scores), *means)
