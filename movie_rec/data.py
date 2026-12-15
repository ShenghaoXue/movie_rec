"""Download one verified MovieLens snapshot and read the two CSVs in place."""

import csv
import hashlib
import io
import re
import ssl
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


def display_title(title: str) -> str:
    """Move trailing English articles to the front, as in The Matrix (1999)."""
    return re.sub(r"^(.+?), (The|An|A)(?= \(|$)", r"\2 \1", title.strip(), flags=re.I)


@dataclass(frozen=True)
class Dataset:
    movies: tuple[Movie, ...]
    user_ids: np.ndarray
    ratings: np.ndarray  # rows follow user_ids, columns follow movies, zero means missing

    def profile(self, user_id: int) -> dict[int, float]:
        rows = np.flatnonzero(self.user_ids == user_id)
        if not len(rows):
            raise ValueError(f"Unknown user ID {user_id}")
        row = self.ratings[rows[0]]
        return {self.movies[i].id: float(row[i]) for i in np.flatnonzero(row)}


def download(directory: Path = Path("data")) -> Path:
    """Reuse a verified ZIP, or fetch it over HTTPS and check it before caching."""
    path = Path(directory) / "ml-latest-small.zip"
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Checksum mismatch in {path}. Move it aside and retry.")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    with urlopen(URL, timeout=60, context=context) as response:
        content = response.read(2_000_000)
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("MovieLens download failed verification. Check the upstream snapshot.")
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / path.name
        tmp.write_bytes(content)
        tmp.replace(path)
    return path


def load_data(directory: Path = Path("data")) -> Dataset:
    """Read movie metadata and expand observed ratings into a small float32 matrix."""
    with ZipFile(download(directory)) as archive:
        with archive.open("ml-latest-small/movies.csv") as file:
            rows = csv.DictReader(io.TextIOWrapper(file, encoding="utf-8"))
            movies = tuple(
                Movie(
                    int(r["movieId"]), display_title(r["title"]), tuple(r["genres"].split("|"))
                )
                for r in rows
            )
        with archive.open("ml-latest-small/ratings.csv") as file:
            uid, mid, stars = np.loadtxt(
                file, delimiter=",", skiprows=1, usecols=(0, 1, 2), unpack=True
            )

    user_ids, users = np.unique(uid.astype(int), return_inverse=True)
    columns = {movie.id: i for i, movie in enumerate(movies)}
    items = np.fromiter((columns[m] for m in mid.astype(int)), dtype=int, count=len(mid))
    ratings = np.zeros((len(user_ids), len(movies)), dtype=np.float32)
    ratings[users, items] = stars
    return Dataset(movies, user_ids, ratings)
