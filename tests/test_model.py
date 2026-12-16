import hashlib
import io
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from movie_rec import Dataset, Movie, Recommendation, Recommender, download, load_data
from movie_rec.__main__ import main
from movie_rec.evaluate import _metrics, _split, evaluate


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.stars = np.array(
            [[5, 4, 0, 1, 0, 3], [4, 0, 2, 0, 2.5, 4], [0, 1, 5, 4, 3.5, 0], [1, 0, 3, 4, 5, 0]]
        )
        movies = tuple(Movie(i, str(i), ()) for i in range(6))
        self.data = Dataset(movies, np.arange(4), self.stars)

    def test_projection_matches_direct_svd(self):
        x = np.where(self.stars != 0, np.maximum(self.stars - 2.5, -1), 0)
        x /= np.sqrt(np.linalg.norm(x, axis=1, keepdims=True))
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        # Duplicating users changes the smaller Gram matrix but leaves W unchanged.
        tall = Dataset(self.data.movies, np.arange(8), np.tile(self.stars, (2, 1)))
        for data in (self.data, tall):
            for ridge in (0, 0.2):
                b = Recommender.fit(data, rank=2, ridge=ridge).factors
                self.assertEqual(b.shape, (6, 2))
                w = b @ b.T
                weights = s[:2] ** 2 / (s[:2] ** 2 + ridge * s[0] ** 2)
                np.testing.assert_allclose(w, vt[:2].T @ np.diag(weights) @ vt[:2], atol=1e-6)
                self.assertEqual(np.allclose(w @ w, w, atol=1e-6, rtol=1e-7), ridge == 0)
                if ridge == 0:  # Eckart–Young–Mirsky reconstruction error.
                    np.testing.assert_allclose(np.sum((x - x @ w) ** 2), s[2:] @ s[2:])

    def test_rank_deficient_matrix_and_missing_movies(self):
        self.stars[:] = self.stars[0]
        model = Recommender.fit(self.data, rank=4, ridge=0)
        self.assertEqual(model.factors.shape[1], 1)
        self.assertEqual({r.movie.id for r in model.recommend({0: 5})}, {1, 3, 5})
        self.assertEqual([r.movie.id for r in model.popular(k=3)], [0, 1, 3])
        self.assertRaisesRegex(ValueError, "No rating signal", model.similar, 2)

    def test_reject_invalid_training_parameters(self):
        for rank, ridge in [(0, 0), (5, 0), (2, -1), (2, float("nan"))]:
            self.assertRaises(ValueError, Recommender.fit, self.data, rank, ridge)
        self.stars[:] = 0
        self.assertRaisesRegex(ValueError, "No non-neutral", Recommender.fit, self.data, 2)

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


class RankingAndEvaluationTests(unittest.TestCase):
    movies = (
        Movie(101, "The Matrix (1999)", ("Sci-Fi",)),
        Movie(8, "Dune (1984)", ("Sci-Fi",)),
        Movie(32, "Dune (2021)", ("Sci-Fi", "Adventure")),
        Movie(500, "Amélie (2001)", ("Romance",)),
        Movie(14, "Before Sunrise (1995)", ("Romance",)),
    )
    factors = np.array([[1, 0], [0.8, 0.5], [0.7, 0], [0, 1], [0, 0.7]])
    model = Recommender(movies, factors, np.array([12, 10, 5, 20, 18]))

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
        queries = {"101": 101, "Matrix, The": 101, "amelie": 500, "Dune (2021)": 32}
        for query, expected in queries.items():
            self.assertEqual(self.model.resolve(query).id, expected, query)
        self.assertEqual([m.id for m in self.model.search("DUNE")], [8, 32])
        self.assertRaisesRegex(ValueError, "Ambiguous", self.model.resolve, "Dune")
        self.assertRaisesRegex(ValueError, "No movie", self.model.resolve, "unlisted")

    def test_reject_invalid_queries(self):
        for rating in (0, -1, 1.3, 5.5, float("nan"), float("inf")):
            self.assertRaises(ValueError, self.model.recommend, {101: rating})
        self.assertRaisesRegex(ValueError, "Unknown movie", self.model.recommend, {777: 4})
        self.assertRaisesRegex(ValueError, "Unknown genre", self.model.recommend, {}, genre="x")
        self.assertRaises(ValueError, self.model.recommend, {}, k=0)

    def test_disjoint_user_splits(self):
        rows = np.arange(610)
        development, test = _split(rows, seed=42)
        train, validation = _split(development, seed=43)
        self.assertEqual((len(train), len(validation), len(test)), (390, 98, 122))
        np.testing.assert_array_equal(np.sort(np.r_[train, validation, test]), rows)

    def test_binary_relevance_and_rank_discount(self):
        picks = [Recommendation(movie, 0) for movie in self.movies[:3]]
        actual = _metrics(picks, {101, 32, 500, 14}, 3)
        np.testing.assert_allclose(actual, [2 / 3, 0.5, 1.5 / (1.5 + 1 / np.log2(3)), 1.0])

    def test_training_only_and_revealed_movies_are_excluded(self):
        data = Dataset(self.movies[:3], np.arange(10), np.tile([5.0, 4.0, 0.0], (10, 1)))
        _, held = _split(data.user_ids, seed=42)
        data.ratings[held] = [5.0, 4.0, 5.0]  # Only held-out users know the third film.
        result = evaluate(data, rank=1, k=2, known=1, seed=42)
        self.assertEqual((result.train_users, result.evaluated), (8, 2))
        self.assertEqual(result.projection, result.popularity)
        self.assertEqual((result.projection.recall, result.projection.hit_rate), (0.75, 1))
        self.assertEqual(evaluate(data, rank=1, k=2, known=1, seed=42), result)
        self.assertRaisesRegex(ValueError, "No users", evaluate, data, rank=1, known=3)


class DataAndCliTests(unittest.TestCase):
    MOVIES = (
        'movieId,title,genres\n32,"Trip, The (2010)",Comedy|Drama\n'
        "12,Encore (2012),Comedy\n70,Café (2001),Drama\n"
    )
    RATINGS = "userId,movieId,rating,timestamp\n50,32,5,0\n50,12,4.5,0\n10,12,4,0\n10,70,2,0\n"

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.directory = Path(stack.enter_context(TemporaryDirectory()))
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("ml-latest-small/movies.csv", self.MOVIES)
            archive.writestr("ml-latest-small/ratings.csv", self.RATINGS)
        stream.seek(0)
        digest = hashlib.sha256(stream.getvalue()).hexdigest()
        stack.enter_context(patch("movie_rec.data.SHA256", digest))
        self.urlopen = stack.enter_context(patch("movie_rec.data.urlopen", return_value=stream))

    def command(self, *args):
        with redirect_stdout(io.StringIO()) as stdout:
            main(["--data-dir", str(self.directory), *args])
        return stdout.getvalue()

    def command_error(self, *args):
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as error:
            self.command(*args)
        self.assertEqual(error.exception.code, 2)
        self.assertIn("error", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
        return err.getvalue()

    def test_cache_and_csv_alignment(self):
        path = download(self.directory)
        data = load_data(self.directory)
        self.urlopen.assert_called_once()
        self.assertEqual(data.profile(50), {32: 5.0, 12: 4.5})
        self.assertEqual(data.profile(10), {12: 4.0, 70: 2.0})
        self.assertEqual(data.movies[0], Movie(32, "The Trip (2010)", ("Comedy", "Drama")))
        self.assertRaisesRegex(ValueError, "Unknown user", data.profile, 99)
        path.write_bytes(b"corrupt")
        self.assertRaisesRegex(ValueError, "Checksum", download, self.directory)
        self.assertEqual(path.read_bytes(), b"corrupt")

    def test_bad_download_does_not_poison_cache(self):
        self.urlopen.return_value = io.BytesIO(b"invalid")
        self.assertRaisesRegex(ValueError, "verification", download, self.directory)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_train_reload_and_recommend_offline(self):
        self.assertIn("Verified", self.command("download"))
        self.assertIn("Saved", self.command("train", "--rank", "2"))
        self.assertIn("The Trip", self.command("search", "trip"))
        self.assertIn("Café", self.command("recommend", "--user", "50"))
        self.assertIn("Similar to", self.command("similar", "Encore"))
        self.assertIn("Projection", self.command("evaluate", "--rank", "1", "--known", "1"))
        (self.directory / "ml-latest-small.zip").unlink()
        output = self.command("recommend", "--rate", "The Trip=5", "--genre", "Comedy")
        self.assertIn("Encore", output)
        self.assertNotIn("[32]", output)
        self.urlopen.assert_called_once()

    def test_bad_rating_gives_cli_error(self):
        self.command("train", "--rank", "2")
        for rating in ("12=6", "bad", "999=4", "12=great", "=5"):
            self.command_error("recommend", "--rate", rating)

    @patch("builtins.input", side_effect=["cafe", "32=1", "Trip=5", "70=6", "12=4.5", EOFError])
    def test_interactive_recovery_and_repeated_ratings(self, _input):
        self.command("train", "--rank", "2")
        output = self.command("recommend", "-i")
        self.assertIn("Café (2001)  ·  Drama", output)
        self.assertIn("half-star steps", output)
        self.assertIn("Café (2001)  [70]", output.rstrip().splitlines()[-1])
        self.assertIn("Popular movies", self.command("recommend"))

    def test_corrupted_model_suggests_retraining(self):
        (self.directory / "model.npz").write_bytes(b"broken")
        self.assertIn("train command", self.command_error("recommend"))
