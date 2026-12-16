"""Download one verified MovieLens snapshot and read the two CSVs in place."""

import csv
import hashlib
import re
import ssl
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import certifi
import numpy as np

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
SHA256 = "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436"


@dataclass(frozen=True)
class Movie:
    id: int
    title: str
    genres: tuple[str, ...]


@dataclass(frozen=True)
class Dataset:
    movies: tuple[Movie, ...]
    user_ids: np.ndarray
    ratings: np.ndarray  # rows follow user_ids, columns follow movies, zero means missing

    def profile(self, user_id: int) -> dict[int, float]:
        matches = np.flatnonzero(self.user_ids == user_id)
        if not matches.size:
            raise ValueError(f"Unknown user ID {user_id}")
        row = self.ratings[matches[0]]
        return {self.movies[i].id: float(row[i]) for i in np.flatnonzero(row)}


def display_title(title: str) -> str:
    """Move trailing English articles to the front, as in The Matrix (1999)."""
    return re.sub(r"(?i)^(.+?), (The|An|A)(?= \(|$)", r"\2 \1", title.strip())


@contextmanager
def cache_path(path: Path):
    """Replace a cache file only after its complete contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / path.name
        yield tmp
        tmp.replace(path)


def download(directory: Path = Path("data")) -> Path:
    """Reuse a verified ZIP, or fetch it over HTTPS and check it before caching."""
    path = Path(directory) / "ml-latest-small.zip"
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Checksum mismatch in {path}. Move it aside and retry.")
        return path

    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    with urlopen(URL, timeout=60, context=context) as response:
        content = response.read(2_000_000)
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("MovieLens download failed verification. Check the upstream snapshot.")
    with cache_path(path) as tmp:
        tmp.write_bytes(content)
    return path


def load_data(directory: Path = Path("data")) -> Dataset:
    """Read movie metadata and expand observed ratings into a small float32 matrix."""
    with ZipFile(download(directory)) as archive:
        rows = csv.reader(archive.read("ml-latest-small/movies.csv").decode().splitlines(True))
        next(rows)  # movieId,title,genres
        movies = tuple(Movie(int(i), display_title(t), tuple(g.split("|"))) for i, t, g in rows)
        with archive.open("ml-latest-small/ratings.csv") as file:
            uid, mid, stars = np.loadtxt(file, delimiter=",", skiprows=1, usecols=range(3)).T

    user_ids, users = np.unique(uid.astype(int), return_inverse=True)
    columns = {movie.id: i for i, movie in enumerate(movies)}
    ratings = np.zeros((len(user_ids), len(movies)), dtype=np.float32)
    ratings[users, np.fromiter((columns[i] for i in mid), int, count=len(mid))] = stars
    return Dataset(movies, user_ids, ratings)
