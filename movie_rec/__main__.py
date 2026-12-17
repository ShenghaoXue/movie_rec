"""Find movies by title or ID and get recommendations from your ratings."""

import argparse
import sys
from dataclasses import astuple
from pathlib import Path
from zipfile import BadZipFile

from .api import Session
from .data import download, load_data
from .evaluate import evaluate
from .model import DEFAULT_RANK, DEFAULT_RIDGE, Recommender


def _show(picks):
    print(picks or "No eligible movies left for this selection.")


def _search(session, query, k):
    print(session.search(query, k=k) or "No matches. Try a shorter title.")


def _rating(entry: str) -> tuple[str, float]:
    title, _, stars = entry.rpartition("=")
    if title.strip():
        try:
            return title, float(stars)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError("Use MOVIE=STARS, e.g. 'Inception=4.5' or '2571=5'.")


def _recommend(session, rate, genre, k, interactive):
    ratings = {session.resolve(movie).id: stars for movie, stars in rate}
    picks = session.recommend(ratings, k=k, genre=genre, remember=True)
    if not session.ratings:
        print("Popular movies · Rate a favorite to personalize this list.")
    _show(picks)
    if interactive:
        print("\nSearch by title or enter a rating like The Matrix=5 or 2571=4.5.")
        print("Use 0.5 to 5 stars in half-star steps. Rate again to change a rating.")
        print("Press Enter to finish. Ratings stay in this session.")
        try:
            while entry := input("\nMovie > ").strip():
                try:
                    if "=" in entry:
                        _show(session.rate(*_rating(entry), k=k, genre=genre))
                    else:
                        _search(session, entry, k)
                except (ValueError, argparse.ArgumentTypeError) as error:
                    print(error)
        except (EOFError, KeyboardInterrupt):
            print()


def _run(command, data_dir=Path("data"), user=None, **options):
    if command == "download":
        print(f"Verified {download(data_dir)}")
        return
    if command == "evaluate":
        result = evaluate(load_data(data_dir), **options)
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
    if command == "train":
        model = Recommender.fit(load_data(data_dir), **options)
        model.save(path)
        print(
            f"Saved {len(model.movies):,} movies and {model.factors.shape[1]} factors "
            f"per movie to {path} ({path.stat().st_size / 2**20:.2f} MiB)."
        )
        return

    if not path.exists():
        print("Preparing MovieLens and training the default model…", file=sys.stderr)
    session = Session(data_dir, user=user)
    if command == "search":
        _search(session, **options)
    elif command == "similar":
        movie = session.resolve(options["movie"])
        print(f"Similar to {movie.title}")
        _show(session.similar(movie, k=options["k"]))
    else:
        _recommend(session, **options)


def main(argv: list[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir",
        type=Path,
        default=argparse.SUPPRESS,
        metavar="PATH",
        help="folder for MovieLens and the model (./data by default)",
    )
    parser = argparse.ArgumentParser(
        prog="movie-rec",
        description=__doc__,
        parents=[common],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Try it
  movie-rec search "matrix"
  movie-rec similar "The Matrix" -k 5
  movie-rec recommend --rate "The Matrix=5" --rate "Inception=4.5"
  movie-rec recommend -i

The first query downloads MovieLens and trains a model. Later queries reuse it.""",
    )
    commands = parser.add_subparsers(dest="command", title="commands")

    def command(name, description):
        return commands.add_parser(
            name, help=description, description=description, parents=[common]
        )

    search = command("search", "find movies, IDs and genres by title")
    search.add_argument("query", help="part of a title, e.g. matrix")
    similar = command("similar", "find movies with similar audiences")
    similar.add_argument("movie", help="movie ID or title, e.g. 2571 or 'The Matrix'")
    rec = command("recommend", "get popular or personalized picks")
    rec.add_argument(
        "--user", type=int, metavar="ID", help="start with a MovieLens user's ratings"
    )
    rec.add_argument(
        "--rate",
        type=_rating,
        action="append",
        default=[],
        metavar="MOVIE=STARS",
        help="rate a title or ID from 0.5 to 5 in half-star steps, "
        "e.g. 'The Matrix=5' or '2571=4.5' (repeatable)",
    )
    rec.add_argument("--genre", help="limit results to a genre, e.g. Sci-Fi")
    rec.add_argument("-i", "--interactive", action="store_true", help="search and rate live")
    command("download", "download and verify MovieLens Latest Small")
    train = command("train", "train a model and replace the cached copy")
    test = command("evaluate", "compare projection and popularity on new users")
    test.add_argument(
        "--known",
        type=int,
        default=5,
        help="ratings revealed per user (%(default)s by default)",
    )
    test.add_argument(
        "--seed", type=int, default=42, help="random seed (%(default)s by default)"
    )
    test.add_argument("--validation", action="store_true", help="keep test users untouched")
    for sub in (search, similar, rec, test):
        sub.add_argument(
            "-k",
            "--top",
            dest="k",
            type=int,
            default=10,
            metavar="N",
            help="number of results (%(default)s by default)",
        )
    for sub in (train, test):
        sub.add_argument(
            "--rank",
            type=int,
            default=DEFAULT_RANK,
            help="maximum factors per movie (%(default)s by default)",
        )
        sub.add_argument(
            "--ridge",
            type=float,
            default=DEFAULT_RIDGE,
            help="shrinkage strength, 0 to disable (%(default)s by default)",
        )
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return
    try:
        _run(**vars(args))
    except (ValueError, OSError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
