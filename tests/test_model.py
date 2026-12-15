import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from movie_rec import Dataset, Movie, Recommender


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.stars = np.array(
            [
                [5, 4, 0, 1, 0, 3],
                [4, 0, 2, 0, 2.5, 4],
                [0, 1, 5, 4, 3.5, 0],
                [1, 0, 3, 4, 5, 0],
            ]
        )
        movies = tuple(Movie(i, str(i), ()) for i in range(6))
        self.data = Dataset(movies, np.arange(4), self.stars)

    def test_projection_matches_direct_svd(self):
        x = np.where(self.stars != 0, np.maximum(self.stars - 2.5, -1), 0)
        x /= np.sqrt(np.linalg.norm(x, axis=1, keepdims=True))
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        for ridge in (0, 0.2):
            with self.subTest(ridge=ridge):
                model = Recommender.fit(self.data, rank=2, ridge=ridge)
                b = model.factors
                self.assertEqual(b.shape, (6, 2))
                weights = s[:2] ** 2 / (s[:2] ** 2 + ridge * s[0] ** 2)
                expected = vt[:2].T @ np.diag(weights) @ vt[:2]
                np.testing.assert_allclose(b @ b.T, expected, atol=1e-6)
                if ridge == 0:
                    p = b @ b.T
                    np.testing.assert_allclose(p @ p, p, atol=1e-6)

    def test_rank_deficient_matrix_and_missing_movies(self):
        self.stars[:] = [5, 4, 0, 1, 0, 3]
        model = Recommender.fit(self.data, rank=4, ridge=0)
        self.assertEqual(model.factors.shape[1], 1)
        self.assertEqual({r.movie.id for r in model.recommend({0: 5})}, {1, 3, 5})
        with self.assertRaisesRegex(ValueError, "No rating signal"):
            model.similar(2)

    def test_reject_invalid_training_parameters(self):
        for rank, ridge in [(0, 0), (5, 0), (2, -1), (2, float("nan"))]:
            with self.subTest(rank=rank, ridge=ridge), self.assertRaises(ValueError):
                Recommender.fit(self.data, rank, ridge)
        self.stars[:] = 0
        with self.assertRaisesRegex(ValueError, "No non-neutral"):
            Recommender.fit(self.data, rank=2)

    def test_round_trip_without_pickle(self):
        model = Recommender.fit(self.data, rank=2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cache" / "model.npz"
            model.save(path)
            loaded = Recommender.load(path)
            with np.load(path, allow_pickle=False) as arrays:
                self.assertEqual(set(arrays), {"catalog", "factors", "likes"})
        self.assertEqual(loaded.movies, model.movies)
        np.testing.assert_array_equal(loaded.factors, model.factors)
        self.assertEqual(model.recommend({0: 5, 4: 1}), loaded.recommend({0: 5, 4: 1}))


class RankingTests(unittest.TestCase):
    def setUp(self):
        movies = (
            Movie(101, "The Matrix (1999)", ("Sci-Fi",)),
            Movie(8, "Dune (1984)", ("Sci-Fi",)),
            Movie(32, "Dune (2021)", ("Sci-Fi", "Adventure")),
            Movie(500, "Amélie (2001)", ("Romance",)),
            Movie(14, "Before Sunrise (1995)", ("Romance",)),
        )
        factors = np.array([[1, 0], [0.8, 0.5], [0.7, 0], [0, 1], [0, 0.7]])
        self.model = Recommender(movies, factors, np.array([12, 10, 5, 20, 18]))

    def test_dislikes_change_ranking_and_seen_items_are_excluded(self):
        self.assertEqual(self.model.recommend({101: 5})[0].movie.id, 8)
        picks = self.model.recommend({101: 5, 500: 1})
        self.assertEqual([p.movie.id for p in picks], [32, 8, 14])
        self.assertEqual(picks[0].because.id, 101)
        self.assertIsNone(picks[-1].because)
        self.assertAlmostEqual(picks[1].score, 2.5 * 0.8 - 0.5)

    def test_new_profile_and_neutral_ratings(self):
        self.assertEqual(self.model.recommend({}), self.model.popular())
        self.assertEqual(self.model.recommend({500: 1, 14: 2.5})[0].movie.id, 101)
        self.assertEqual(self.model.recommend({101: 5, 8: 2.5})[0].movie.id, 32)
        self.assertEqual(self.model.recommend({m.id: 5 for m in self.model.movies}), [])

    def test_filter_and_similarity(self):
        picks = self.model.recommend({101: 5}, k=20, genre="sci-fi")
        self.assertEqual([p.movie.id for p in picks], [8, 32])
        self.assertEqual(self.model.similar(500, k=1)[0].movie.id, 14)
        self.assertNotIn(500, [p.movie.id for p in self.model.similar(500)])

    def test_search_and_ambiguity(self):
        self.assertEqual(self.model.resolve("101").id, 101)
        self.assertEqual(self.model.resolve("Matrix, The").id, 101)
        self.assertEqual(self.model.resolve("amelie").id, 500)
        self.assertEqual(self.model.resolve("Dune (2021)").id, 32)
        self.assertEqual([m.id for m in self.model.search("DUNE")], [8, 32])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.model.resolve("Dune")
        with self.assertRaisesRegex(ValueError, "No movie"):
            self.model.resolve("unlisted")

    def test_reject_invalid_queries(self):
        for rating in (0, -1, 1.3, 5.5, float("nan"), float("inf")):
            with self.subTest(rating=rating), self.assertRaises(ValueError):
                self.model.recommend({101: rating})
        with self.assertRaisesRegex(ValueError, "Unknown movie"):
            self.model.recommend({777: 4})
        with self.assertRaisesRegex(ValueError, "Unknown genre"):
            self.model.recommend({}, genre="unlisted")
        with self.assertRaises(ValueError):
            self.model.recommend({}, k=0)
