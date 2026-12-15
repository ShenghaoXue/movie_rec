# Movie recommendations with low-rank projections

Rate a few movies and get a ranked list of unseen titles. The model learns 48 numbers per movie from [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/). Adding a rating updates your profile immediately. Each personalized pick can show which favorite contributed most to its score.

The default model, popularity counts and title catalog occupy **1.61 MiB** on disk. NumPy handles the linear algebra. The downloader uses certifi for HTTPS certificates. Everything runs locally on a CPU.

## Try it

Use Python 3.10 or newer. On macOS or Linux, clone the project and start an interactive session.

```bash
git clone https://github.com/ShenghaoXue/movie_rec.git
cd movie_rec
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
movie-rec recommend -i -k 5
```

At the prompt, type `matrix` to search, then `The Matrix=5` or `2571=5` to rate it. Try `Inception=4.5` next. The list refreshes after each rating. Entering the same movie again changes its rating. Press Enter on an empty line to finish. Your ratings stay in memory for that session.

The first query downloads a 978 KB ZIP from GroupLens, verifies its SHA-256 checksum, and trains the model. Subsequent queries reuse `data/model.npz`. With the dependencies installed, `python -m movie_rec` also works in place of `movie-rec`.

### One-shot example

```bash
movie-rec recommend --rate "The Matrix=5" --rate "Inception=5" \
  --rate "Aladdin=1" --genre Sci-Fi -k 3
```

```text
 1. Interstellar (2014)  [109487]  ·  because you liked Inception (2010)
 2. WALL·E (2008)  [60069]  ·  because you liked Inception (2010)
 3. Iron Man (2008)  [59315]  ·  because you liked Inception (2010)
```

Ratings range from 0.5 to 5 in half-star steps. Titles can include a year. Use the movie ID for ambiguous names or the full title with year for numeric titles. With no usable positive ratings, the model shows popular movies. It always excludes titles you rated.

| Goal | Command |
| --- | --- |
| Find titles, IDs and genres | `movie-rec search "toy story"` |
| See films with similar audiences | `movie-rec similar "The Godfather" -k 5` |
| Start with a MovieLens user's history | `movie-rec recommend --user 1 --genre Comedy` |
| Verify the dataset only | `movie-rec download` |
| Rebuild the default model | `movie-rec train --rank 48 --ridge 0.2` |
| Try an orthogonal projection in a separate cache | `movie-rec --data-dir data/plain train --rank 32 --ridge 0` |

The cache is relative to the current working directory. Pass `--data-dir PATH` before any command to use a different location. The model file contains movie factors, titles, genres, IDs and like counts. Only training, evaluation and `--user` need the ratings archive.

## Python API

```python
from movie_rec import Recommender, load_data

model = Recommender.fit(load_data(), rank=48, ridge=0.2)
profile = {1: 5.0, 3114: 5.0, 6377: 4.5, 858: 1.0}
for pick in model.recommend(profile, k=3, genre="Animation"):
    print(pick.movie.title, round(pick.score, 3))

# Reuse the fitted model offline.
model.save("data/model.npz")
model = Recommender.load("data/model.npz")
matches = model.search("amelie")
neighbors = model.similar(model.resolve("Inception").id, k=5)
```

With the default snapshot the three animation picks are *Shrek*, *Monsters, Inc.* and *The Incredibles*. Scores measure relative affinity within a query. The popularity fallback uses counts of ratings of at least four stars.

## How the projection works

1. **Encode preferences.** For an observed rating $r$, set $f(r)=\max(r-2.5,-1)$. Missing entries contribute zero. A 2.5-star rating is neutral and still marks a film as seen. Divide each user row $x$ by $\sqrt{\max(1,\lVert x\rVert_2)}$ to temper the influence of prolific reviewers.
2. **Learn the subspace.** Approximate the resulting matrix by $X \approx U_k\Sigma_k V_k^\top$. The implementation diagonalizes $XX^\top$, a 610 × 610 matrix, and retains up to $k$ nonzero directions. For this snapshot the dense float32 ratings matrix takes 22.7 MiB.
3. **Shrink noisy directions.** Set $\lambda = \text{ridge}\cdot \sigma_1^2$ where $\sigma_1$ is the largest singular value. Store only the movie factors

$$
B = X^\top U_k (\Sigma_k^2 + \lambda I)^{-1/2}.
$$

4. **Project a new profile.** For each rated movie $i$ with a nonzero factor row, set $q_i=f(r_i)/\lVert B_i\rVert_2$. This scales each rated movie to unit length before applying its preference weight. Compute the profile $p$ and score vector $s$.

$$
p = B^\top q,\qquad s = Bp.
$$

With `--ridge 0`, $BB^\top = V_k V_k^\top$ is an orthogonal projector. With positive ridge, each retained direction is weighted by $\sigma_j^2/(\sigma_j^2+\lambda)$. Scoring uses only the rated rows to form $p$ and one matrix-vector product to score the catalog. The full movie-by-movie matrix is never built.

5. **Rank unseen films.** Omit rated films and those with no learned signal, apply any genre filter, and keep the highest scores. For a candidate $j$, the explanation identifies the positively rated film $i$ with the largest positive contribution $q_i B_i B_j^\top$. The separate `similar` command uses cosine similarity multiplied by $L/(L+5)$, where $L$ is the candidate's number of likes, to discount weakly supported matches.

The implementation is in [model.py](movie_rec/model.py). The [tests](tests/test_model.py) compare its projection to a direct SVD and check idempotence when ridge is zero.

## Evaluation on new users

```bash
movie-rec evaluate --validation --rank 48 --ridge 0.2
movie-rec evaluate --validation --rank 48 --ridge 0.2 --known 30
movie-rec evaluate --known 5 --seed 42 -k 10
python -m unittest discover -s tests -v
```

The [evaluation](movie_rec/evaluate.py) holds out 20% of users before learning any movie factors or popularity counts. For validation, it sets those test users aside and splits the remaining 488 into 390 training and 98 validation users. The final test trains on all 488 and evaluates 122 previously unseen users.

### Choosing the projection

Rank 32 worked well with short profiles. Rank 48 improved ranking for longer histories while keeping the model under 2 MiB. At rank 48, ridge shrinkage helped in both cases. The columns below show validation NDCG@10, a ranking measure that rewards placing liked films near the top.

| Rank | Ridge | 5 ratings (98 users) | 30 ratings (84 users) |
| ---: | ---: | ---: | ---: |
| 32 | 0.2 | 0.4784 | 0.5028 |
| 48 | 0 | 0.3965 | 0.4104 |
| 48 | 0.2 | 0.4473 | 0.5198 |

### Test results

For each test user, reveal five random ratings and rank the full eligible catalog, excluding those five movies. Every remaining rating of at least four stars counts as relevant. Relevant titles without training signal still count as misses. Users with too few ratings or without any remaining likes are skipped. All 122 test users qualified in this run.

| Method | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 |
| --- | ---: | ---: | ---: | ---: |
| Popularity by number of likes | 0.3205 | 0.0815 | 0.3542 | 0.7951 |
| Rank-48 projection | **0.3811** | **0.1128** | **0.4072** | **0.8525** |

The projection recovered an average of **3.81 known likes in ten picks**, compared with 3.20 for popularity. Recall measures the share of each user's hidden likes recovered. NDCG gives earlier hits more weight. Hit rate measures how often at least one hidden like appeared. Metrics are averaged per user.

These are offline results for one development snapshot and one random split. Unrated titles have unknown relevance and earn no credit. The sample favors familiar movies, ends in 2018 and cannot measure future viewing behavior.

## Dataset and use

[GroupLens](https://grouplens.org/datasets/movielens/latest/) provides 100,836 ratings from 610 users and metadata for 9,742 movies in this snapshot. The downloader reads `ratings.csv` and `movies.csv` directly from the ZIP. The ZIP and trained model stay out of Git. If the upstream snapshot changes, [the downloader](movie_rec/data.py) rejects the new checksum so you can review the change before retraining.

See the [MovieLens usage conditions](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) before reuse. GroupLens requires permission for commercial use and acknowledgment in publications. Redistribution of the data or transformations must retain the dataset conditions.

Dataset citation — F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19.
