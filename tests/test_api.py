import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import movie_rec as movies
from movie_rec.__main__ import main
from movie_rec.model import DEFAULT_RANK


class QueryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.model = movies.Recommender(
            (
                movies.Movie(101, "The Matrix (1999)", ("Sci-Fi",)),
                movies.Movie(32, "Dune (1984)", ("Sci-Fi",)),
                movies.Movie(8, "Dune (2021)", ("Sci-Fi", "Adventure")),
                movies.Movie(500, "Amélie (2001)", ("Romance",)),
            ),
            np.array([[1.0, 0], [0.8, 0.5], [0.7, 0], [0, 1.0]]),
            np.array([12, 10, 5, 20]),
        )
        self.model.save(self.directory / "model.npz")
        self.session = movies.Session(self.directory)

    @patch("movie_rec.api.load_data", side_effect=AssertionError("expected an offline query"))
    def test_one_shot_queries_use_existing_model_and_return_original_objects(self, _load):
        with redirect_stdout(io.StringIO()) as stdout:
            matches = movies.search("dune", k=2, data_dir=str(self.directory))
            neighbors = movies.similar(matches[0], k=2, data_dir=self.directory)
            picks = movies.recommend(
                {"Matrix, The": 5, 500: 1}, genre="sci-fi", k=2, data_dir=self.directory
            )
            popular = movies.recommend(data_dir=self.directory)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(matches, self.model.search("dune", 2))
        self.assertEqual(neighbors, self.model.similar(32, 2))
        self.assertEqual(picks, self.model.recommend({101: 5, 500: 1}, 2, "sci-fi"))
        self.assertEqual(popular, self.model.popular())
        self.assertIsInstance(matches[0], movies.Movie)
        self.assertIsInstance(picks[0], movies.Recommendation)
        self.assertIn("Dune (2021)  ·  Sci-Fi, Adventure", repr(matches))
        self.assertIn("because you liked The Matrix (1999)", repr(picks))
        self.assertEqual(len(str(picks).splitlines()), 2)
        self.assertEqual(repr(self.session.search("not found")), "[]")

    def test_title_id_and_movie_are_interchangeable(self):
        movie = self.session.search("amelie")[0]
        for ref in ("Amélie", "amelie (2001)", "500", 500, movie):
            with self.subTest(ref=ref):
                self.assertEqual(self.session.resolve(ref), movie)
                self.assertEqual(self.session.similar(ref), self.model.similar(500))
                self.assertEqual(
                    self.session.recommend({ref: 5}), self.model.recommend({500: 5})
                )

    def test_rating_edits_previews_and_session_isolation(self):
        picks = self.session.rate("The Matrix", 5, k=1)
        self.assertEqual(picks, self.model.recommend({101: 5}, 1))
        self.assertEqual(self.session.rate(101, 1), self.model.recommend({101: 1}))
        self.assertEqual(self.session.recommend({"101": 5}), self.model.recommend({101: 5}))
        self.assertEqual(self.session.ratings, {101: 1})
        self.session.recommend({"Dune (1984)": 4.5, "Amelie": 5}, remember=True)
        self.session.ratings.clear()
        self.assertEqual(self.session.ratings, {101: 1, 32: 4.5, 500: 5})
        self.assertEqual(self.session.recommend(), self.model.recommend(self.session.ratings))
        self.assertEqual(movies.Session(self.directory).ratings, {})

    def test_invalid_edits_do_not_change_the_session(self):
        self.session.rate("The Matrix", 5)
        for ratings, options, error in [
            ({"Amelie": 5, "Dune": 2}, {}, "Ambiguous"),
            ({"Amelie": 4.2}, {}, "half-star"),
            ({777: 5}, {}, "Unknown movie"),
            ({"Amelie": 5}, {"genre": "unknown"}, "Unknown genre"),
            ({"Amelie": 5}, {"k": 0}, "positive"),
        ]:
            with self.subTest(ratings=ratings, options=options):
                with self.assertRaisesRegex(ValueError, error):
                    self.session.recommend(ratings, remember=True, **options)
                self.assertEqual(self.session.ratings, {101: 5})

    def test_input_errors_explain_how_to_call_the_api(self):
        self.assertRaisesRegex(TypeError, "titles or IDs", self.session.recommend, "Dune")
        self.assertRaisesRegex(TypeError, "numeric", self.session.rate, "Amelie", "great")
        self.assertRaisesRegex(TypeError, "title", self.session.search, 101)
        self.assertRaisesRegex(TypeError, "integer ID", self.session.similar, None)
        self.assertRaisesRegex(ValueError, "Unknown movie ID", self.session.similar, -1)
        self.assertRaisesRegex(TypeError, "whole number", self.session.recommend, k=1.5)

    def test_cli_matches_python_and_last_rating_wins_across_aliases(self):
        args = [
            "recommend", "--data-dir", str(self.directory), "--rate", "The Matrix=1",
            "--rate", "101=2", "--rate", "The Matrix=5", "--top", "2",
        ]
        with redirect_stdout(io.StringIO()) as stdout:
            main(args)
        self.assertEqual(stdout.getvalue(), f"{self.session.rate(101, 5, k=2)}\n")

    @patch("movie_rec.api.load_data", side_effect=AssertionError("should not prepare data"))
    def test_cli_usage_and_malformed_ratings_need_no_setup(self, _load):
        with redirect_stdout(io.StringIO()) as stdout:
            main([])
        self.assertIn("movie-rec recommend -i", stdout.getvalue())
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            main(["recommend", "--rate", "bad", "--data-dir", str(self.directory / "new")])
        self.assertIn("MOVIE=STARS", stderr.getvalue())


class CacheTests(unittest.TestCase):
    def test_first_session_trains_once_and_combines_user_ratings_with_overrides(self):
        # Enough users and movies to fit the default rank without network access.
        size = DEFAULT_RANK
        data = movies.Dataset(
            tuple(movies.Movie(100 + i, f"Movie {i}", ()) for i in range(size)),
            np.arange(1, size + 1),
            np.eye(size, dtype=np.float32) * 5,
        )
        with TemporaryDirectory() as directory, patch(
            "movie_rec.api.load_data", return_value=data
        ) as load:
            first = movies.Session(directory, user=1)
            self.assertEqual(first.ratings, {100: 5})
            self.assertTrue((Path(directory) / "model.npz").is_file())
            again = movies.Session(directory)
            self.assertEqual(first.recommend(), again.recommend({100: 5}))
            load.assert_called_once_with(Path(directory))
            picks = movies.recommend({"Movie 0": 1, 101: 4}, user=1, data_dir=directory)
            self.assertEqual(picks, first.model.recommend({100: 1, 101: 4}))
            self.assertEqual(first.ratings, {100: 5})


if __name__ == "__main__":
    unittest.main()
