"""Command-line entry point for training, querying, and evaluating the recommender."""

import argparse
import sys
from pathlib import Path
from zipfile import BadZipFile

from .data import download, load_data
from .evaluate import evaluate
from .model import DEFAULT_RANK, DEFAULT_RIDGE, Recommendation, Recommender


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="movie-rec", description=__doc__)
    parser.set_defaults(rank=DEFAULT_RANK, ridge=DEFAULT_RIDGE)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="cache folder")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="download and verify MovieLens Latest Small")
    train = commands.add_parser("train", help="fit the model and save it to the cache")
    search = commands.add_parser("search", help="find movies and IDs by title")
    search.add_argument("query")
    similar = commands.add_parser("similar", help="find movies with similar audiences")
    similar.add_argument("movie", help="movie ID or title")
    rec = commands.add_parser("recommend", help="rank movies for a new or existing user")
    rec.add_argument("--user", type=int, help="start from a MovieLens user's ratings")
    rec.add_argument(
        "--rate",
        action="append",
        default=[],
        metavar="MOVIE=STARS",
        help="movie ID or title and a half-star rating, e.g. 'The Matrix=5' (repeatable)",
    )
    rec.add_argument("--genre", help="limit results to a MovieLens genre, e.g. Sci-Fi")
    rec.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="search and update ratings in a session",
    )
    test = commands.add_parser(
        "evaluate", help="compare projection and popularity on new users"
    )
    test.add_argument("--known", type=int, default=5, help="ratings revealed per user")
    test.add_argument("--seed", type=int, default=42)
    test.add_argument("--validation", action="store_true", help="keep the test users untouched")
    for sub in (search, similar, rec, test):
        sub.add_argument("-k", "--top", type=int, default=10, help="number of results")
    for sub in (train, test):
        sub.add_argument(
            "--rank", type=int, default=DEFAULT_RANK, help="maximum latent dimensions"
        )
        sub.add_argument(
            "--ridge", type=float, default=DEFAULT_RIDGE, help="relative shrinkage"
        )
    return parser


def _show(picks: list[Recommendation]) -> None:
    if not picks:
        print("No eligible movies left for this selection.")
    for position, pick in enumerate(picks, start=1):
        note = f"  ·  because you liked {pick.because.title}" if pick.because else ""
        print(f"{position:2}. {pick.movie.title}  [{pick.movie.id}]{note}")


def _search(model: Recommender, query: str, k: int) -> None:
    matches = model.search(query, k)
    if not matches:
        print("No matches. Try a shorter title.")
    for movie in matches:
        print(f"{movie.id:6}  {movie.title}  ·  {', '.join(movie.genres)}")


def _rating(model: Recommender, entry: str) -> tuple[int, float]:
    query, separator, stars = entry.rpartition("=")
    if not separator or not query.strip():
        raise ValueError("Use --rate 'MOVIE=STARS', for example --rate 'Inception=5'")
    try:
        rating = float(stars)
    except ValueError:
        raise ValueError("Use a numeric rating, for example 'Inception=4.5'") from None
    return model.resolve(query).id, rating


def _recommend(model: Recommender, args: argparse.Namespace) -> None:
    ratings = load_data(args.data_dir).profile(args.user) if args.user is not None else {}
    ratings.update(_rating(model, entry) for entry in args.rate)
    picks = model.recommend(ratings, args.top, args.genre)
    if not ratings:
        print("Popular movies · Rate a favorite to personalize this list.")
    _show(picks)
    if not args.interactive:
        return

    print("\nSearch by title or enter a rating like The Matrix=5 or 2571=4.5.")
    print("Press Enter to finish. Ratings stay in this session.")
    while True:
        try:
            entry = input("\nMovie > ").strip()
            if not entry:
                break
            if "=" not in entry:
                _search(model, entry, args.top)
                continue
            movie_id, stars = _rating(model, entry)
            updated = {**ratings, movie_id: stars}
            picks = model.recommend(updated, args.top, args.genre)
            ratings = updated
            _show(picks)
        except ValueError as error:
            print(error)
        except (EOFError, KeyboardInterrupt):
            print()
            break


def _evaluate(args: argparse.Namespace) -> None:
    result = evaluate(
        load_data(args.data_dir),
        rank=args.rank,
        ridge=args.ridge,
        k=args.top,
        known=args.known,
        seed=args.seed,
        validation=args.validation,
    )
    split = "validation" if args.validation else "test"
    print(
        f"Trained on {result.train_users} users. Evaluated {result.evaluated} of "
        f"{result.held_out} {split} users with {args.known} ratings each."
    )
    print(f"Top {args.top:<8} Precision    Recall      NDCG  Hit rate")
    for name, metrics in [("Popularity", result.popularity), ("Projection", result.projection)]:
        print(
            f"{name:<12} {metrics.precision:9.4f} {metrics.recall:9.4f} "
            f"{metrics.ndcg:9.4f} {metrics.hit_rate:9.4f}"
        )


def _run(args: argparse.Namespace) -> None:
    directory = args.data_dir
    path = directory / "model.npz"
    if args.command == "download":
        print(f"Verified {download(directory)}")
        return
    if args.command == "evaluate":
        _evaluate(args)
        return

    if args.command == "train" or not path.exists():
        if args.command != "train":
            print("Preparing MovieLens and training the default model…", file=sys.stderr)
        model = Recommender.fit(load_data(directory), args.rank, args.ridge)
        model.save(path)
        if args.command == "train":
            print(
                f"Saved {len(model.movies):,} movies and {model.factors.shape[1]} factors "
                f"per movie to {path} ({path.stat().st_size / 2**20:.2f} MiB)."
            )
            return
    else:
        try:
            model = Recommender.load(path)
        except (ValueError, KeyError, BadZipFile, EOFError) as error:
            raise ValueError(
                f"Invalid cache {path}. Run the train command to rebuild it."
            ) from error

    if args.command == "search":
        _search(model, args.query, args.top)
    elif args.command == "similar":
        movie = model.resolve(args.movie)
        print(f"Similar to {movie.title}")
        _show(model.similar(movie.id, args.top))
    elif args.command == "recommend":
        _recommend(model, args)


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        _run(args)
    except (ValueError, OSError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
