"""Train, query and evaluate a low-rank MovieLens recommender."""

import argparse
import sys
from dataclasses import astuple
from pathlib import Path
from zipfile import BadZipFile

from .data import download, load_data
from .evaluate import evaluate
from .model import DEFAULT_RANK, DEFAULT_RIDGE, Recommender


def _show(picks):
    if not picks:
        print("No eligible movies left for this selection.")
    for i, pick in enumerate(picks, 1):
        note = f"  ·  because you liked {pick.because.title}" if pick.because else ""
        print(f"{i:2}. {pick.movie.title}  [{pick.movie.id}]{note}")


def _search(model, query, k):
    lines = [f"{m.id:6}  {m.title}  ·  {', '.join(m.genres)}" for m in model.search(query, k)]
    print("\n".join(lines) or "No matches. Try a shorter title.")


def _recommend(model, data_dir, user, rate, genre, k, interactive):
    ratings = load_data(data_dir).profile(user) if user is not None else {}

    def update(entries):
        changes = {}
        for entry in entries:
            try:
                title, stars = entry.rsplit("=", 1)
                rating = float(stars)
            except ValueError:
                raise ValueError("Use MOVIE=STARS, for example 'Inception=4.5'") from None
            changes[model.resolve(title).id] = rating
        picks = model.recommend(ratings | changes, k, genre)
        ratings.update(changes)  # Commit only ratings that passed validation.
        if not ratings:
            print("Popular movies · Rate a favorite to personalize this list.")
        _show(picks)

    update(rate)
    if interactive:
        print("\nSearch by title or enter a rating like The Matrix=5 or 2571=4.5.")
        print("Press Enter to finish. Ratings stay in this session.")
        try:
            while entry := input("\nMovie > ").strip():
                try:
                    if "=" in entry:
                        update([entry])
                    else:
                        _search(model, entry, k)
                except ValueError as error:
                    print(error)
        except (EOFError, KeyboardInterrupt):
            print()


def _run(command, data_dir, rank=DEFAULT_RANK, ridge=DEFAULT_RIDGE, **options):
    if command == "download":
        print(f"Verified {download(data_dir)}")
        return
    if command == "evaluate":
        result = evaluate(load_data(data_dir), rank=rank, ridge=ridge, **options)
        split = "validation" if options["validation"] else "test"
        print(
            f"Trained on {result.train_users} users. Evaluated {result.evaluated} of "
            f"{result.held_out} {split} users with {options['known']} ratings each."
        )
        print(f"Top {options['k']:<8} Precision    Recall      NDCG  Hit rate")
        for name, row in [("Popularity", result.popularity), ("Projection", result.projection)]:
            print(f"{name:<12}", *(f"{v:9.4f}" for v in astuple(row)))
        return

    path = data_dir / "model.npz"
    if command != "train" and path.exists():
        try:
            model = Recommender.load(path)
        except (ValueError, KeyError, BadZipFile, EOFError) as exc:
            raise ValueError(f"Invalid cache {path}. Rebuild with the train command.") from exc
    else:
        if command != "train":
            print("Preparing MovieLens and training the default model…", file=sys.stderr)
        model = Recommender.fit(load_data(data_dir), rank, ridge)
        model.save(path)

    if command == "train":
        print(
            f"Saved {len(model.movies):,} movies and {model.factors.shape[1]} factors "
            f"per movie to {path} ({path.stat().st_size / 2**20:.2f} MiB)."
        )
    elif command == "search":
        _search(model, **options)
    elif command == "similar":
        movie = model.resolve(options["movie"])
        print(f"Similar to {movie.title}")
        _show(model.similar(movie.id, options["k"]))
    else:
        _recommend(model, data_dir, **options)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="movie-rec", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="cache folder")
    command = parser.add_subparsers(dest="command", required=True).add_parser
    command("download", help="download and verify MovieLens Latest Small")
    train = command("train", help="fit and cache the model")
    search = command("search", help="find movies and IDs by title")
    search.add_argument("query")
    similar = command("similar", help="find movies with similar audiences")
    similar.add_argument("movie", help="movie ID or title")
    rec = command("recommend", help="rank movies for a new or existing user")
    rec.add_argument("--user", type=int, help="start from a MovieLens user's ratings")
    rec.add_argument("--rate", action="append", default=[], help="MOVIE=STARS (repeatable)")
    rec.add_argument("--genre", help="limit results to a genre, e.g. Sci-Fi")
    rec.add_argument("-i", "--interactive", action="store_true", help="search and rate live")
    test = command("evaluate", help="compare projection and popularity on new users")
    test.add_argument("--known", type=int, default=5, help="ratings revealed per user")
    test.add_argument("--seed", type=int, default=42)
    test.add_argument("--validation", action="store_true", help="keep test users untouched")
    for sub in (search, similar, rec, test):
        sub.add_argument("-k", "--top", dest="k", type=int, default=10, help="result count")
    for sub in (train, test):
        sub.add_argument("--rank", type=int, default=argparse.SUPPRESS, help="max dimensions")
        sub.add_argument("--ridge", type=float, default=argparse.SUPPRESS, help="shrinkage")
    try:
        _run(**vars(parser.parse_args(argv)))
    except (ValueError, OSError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
