import hashlib
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from movie_rec import download, load_data
from movie_rec.__main__ import main


def fixture() -> bytes:
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr(
            "ml-latest-small/movies.csv",
            'movieId,title,genres\n32,"Trip, The (2010)",Comedy|Drama\n'
            "12,Encore (2012),Comedy\n70,Café (2001),Drama\n",
        )
        archive.writestr(
            "ml-latest-small/ratings.csv",
            "userId,movieId,rating,timestamp\n50,32,5,12\n50,12,4.5,13\n"
            "10,12,4,15\n10,70,2,16\n",
        )
    return stream.getvalue()


class DataAndCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        content = fixture()
        checksum = patch("movie_rec.data.SHA256", hashlib.sha256(content).hexdigest())
        checksum.start()
        self.addCleanup(checksum.stop)
        network = patch("movie_rec.data.urlopen", return_value=io.BytesIO(content))
        self.urlopen = network.start()
        self.addCleanup(network.stop)

    def command(self, *args):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            main(["--data-dir", str(self.directory), *args])
        return stdout.getvalue()

    def test_cache_and_csv_alignment(self):
        path = download(self.directory)
        data = load_data(self.directory)
        self.urlopen.assert_called_once()
        self.assertEqual(data.profile(50), {32: 5.0, 12: 4.5})
        self.assertEqual(data.profile(10), {12: 4.0, 70: 2.0})
        self.assertEqual(data.movies[0].title, "The Trip (2010)")
        self.assertEqual(data.movies[0].genres, ("Comedy", "Drama"))
        with self.assertRaisesRegex(ValueError, "Unknown user"):
            data.profile(99)
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            download(self.directory)
        self.assertEqual(path.read_bytes(), b"corrupt")

    def test_bad_download_does_not_poison_cache(self):
        self.urlopen.return_value = io.BytesIO(b"invalid")
        with self.assertRaisesRegex(ValueError, "verification"):
            download(self.directory)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_train_reload_and_recommend_offline(self):
        self.assertIn("Verified", self.command("download"))
        self.assertIn("Saved", self.command("train", "--rank", "2"))
        self.assertIn("The Trip", self.command("search", "trip"))
        self.assertIn("Café", self.command("recommend", "--user", "50"))
        self.assertIn("Similar to", self.command("similar", "Encore"))
        (self.directory / "ml-latest-small.zip").unlink()
        output = self.command("recommend", "--rate", "The Trip=5", "--genre", "Comedy")
        self.assertIn("Encore", output)
        self.assertNotIn("[32]", output)
        self.urlopen.assert_called_once()

    def test_bad_rating_gives_cli_error(self):
        self.command("train", "--rank", "2")
        for rating in ("12=6", "bad", "999=4", "12=great"):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                self.command("recommend", "--rate", rating)
            self.assertEqual(error.exception.code, 2)
            self.assertIn("error", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())

    def test_interactive_recovery_and_repeated_ratings(self):
        self.command("train", "--rank", "2")
        answers = ["cafe", "The Trip=5", "70=6", "Encore=4.5", ""]
        with patch("builtins.input", side_effect=answers):
            output = self.command("recommend", "-i")
        self.assertIn("Café (2001)  ·  Drama", output)
        self.assertIn("half-star steps", output)
        self.assertIn("Café (2001)  [70]", output.splitlines()[-1])
        self.assertIn("Popular movies", self.command("recommend"))

    def test_corrupted_model_suggests_retraining(self):
        (self.directory / "model.npz").write_bytes(b"broken")
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.command("recommend")
        self.assertIn("train command", stderr.getvalue())
