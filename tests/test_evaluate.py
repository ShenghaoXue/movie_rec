import unittest

import numpy as np

from movie_rec import Dataset, Movie, Recommendation
from movie_rec.evaluate import _metrics, _split, evaluate


class EvaluationTests(unittest.TestCase):
    def test_disjoint_user_splits(self):
        rows = np.arange(610)
        development, test = _split(rows, seed=42)
        train, validation = _split(development, seed=43)
        self.assertEqual((len(train), len(validation), len(test)), (390, 98, 122))
        combined = np.concatenate([train, validation, test])
        np.testing.assert_array_equal(np.sort(combined), rows)

    def test_binary_relevance_and_rank_discount(self):
        picks = [Recommendation(Movie(i, str(i), ()), 0) for i in [18, 7, 5]]
        actual = _metrics(picks, {18, 5, 80, 66}, 3)
        expected_ndcg = (1 + 0.5) / (1 + 1 / np.log2(3) + 0.5)
        np.testing.assert_allclose(actual, [2 / 3, 0.5, expected_ndcg, 1.0])

    def test_training_only_and_revealed_movies_are_excluded(self):
        users = np.arange(10)
        movies = tuple(Movie(i, str(i), ()) for i in [7, 20, 91])
        ratings = np.tile([5.0, 4.0, 0.0], (10, 1))
        # These two users alone know the third film. It must stay unlearned.
        _, held = _split(users, seed=42)
        ratings[held] = [5.0, 4.0, 5.0]
        data = Dataset(movies, users, ratings)
        result = evaluate(data, rank=1, k=2, known=1, seed=42)
        self.assertEqual(result.train_users, 8)
        self.assertEqual(result.evaluated, 2)
        self.assertEqual(result.projection, result.popularity)
        self.assertLess(result.projection.recall, 1)
        self.assertEqual(result.projection.hit_rate, 1)
        self.assertEqual(evaluate(data, rank=1, k=2, known=1, seed=42), result)
        with self.assertRaisesRegex(ValueError, "No users"):
            evaluate(data, rank=1, known=3)
