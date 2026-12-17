# Movie recommendations with low-rank projections

Rate a few movies and get a ranked list of unseen titles. The model learns 48 numbers per movie from [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/). Adding a rating updates your profile immediately. Each personalized pick can show which favorite contributed most to its score.

The default model, popularity counts and title catalog occupy **1.61 MiB** on disk. NumPy handles the linear algebra. The downloader uses certifi for HTTPS certificates. Everything runs locally on a CPU.

## Try it

Use Python 3.10 or newer. On macOS or Linux, install the package from the project directory.

```bash
git clone https://github.com/ShenghaoXue/movie_rec.git
cd movie_rec
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Start with `movie-rec recommend -i` in your shell or `import movie_rec as movies` in Python. Both interfaces share the same cache. The first query downloads a 978 KB ZIP from GroupLens, verifies its SHA-256 checksum, and trains the model. Subsequent queries reuse `data/model.npz`.

### One-shot example

In Python, pass a dictionary of movie titles or IDs and star ratings.

```python
import movie_rec as movies

ratings = {"The Matrix": 5, "Inception": 5, "Aladdin": 1}
picks = movies.recommend(ratings, genre="Sci-Fi", k=3)
print(picks)
```

The equivalent shell command gives the same three picks.

```bash
movie-rec recommend --rate "The Matrix=5" --rate "Inception=5" \
  --rate "Aladdin=1" --genre Sci-Fi -k 3
```

```text
 1. Interstellar (2014)  [109487]  ·  because you liked Inception (2010)
 2. WALL·E (2008)  [60069]  ·  because you liked Inception (2010)
 3. Iron Man (2008)  [59315]  ·  because you liked Inception (2010)
```

Ratings range from 0.5 to 5 in half-star steps. Use the year or movie ID to distinguish titles with the same name. A number on its own is a movie ID, so include the year for a numeric title like `2012 (2009)`. With no usable positive ratings, the model shows popular movies. It always excludes titles you rated.

## Python API

Use the package functions for independent queries. At the Python prompt, results display one movie per line. In scripts, use `print()` or iterate over the returned list.

```pycon
>>> import movie_rec as movies
>>> matches = movies.search("matrix", k=2)
>>> matches
  2571  The Matrix (1999)  ·  Action, Sci-Fi, Thriller
  6365  The Matrix Reloaded (2003)  ·  Action, Adventure, Sci-Fi, Thriller, IMAX
>>> movies.similar(matches[0], k=2)
 1. Fight Club (1999)  [2959]
 2. Saving Private Ryan (1998)  [2028]
```

`search` returns `Movie` objects with `.title`, `.id` and `.genres`. You can use a search result, its title or its ID in `similar` and `recommend`. Both return `Recommendation` objects with `.movie`, `.score` and an optional `.because` movie. Scores measure relative affinity within a query. The popularity fallback uses counts of ratings of at least four stars.

### Keep a profile in memory

A `Session` loads the model once. Each `rate` call updates your profile and returns new picks. Start with five stars for *Spirited Away* and 4.5 for *Toy Story*.

```pycon
>>> import movie_rec as movies
>>> session = movies.Session()
>>> matches = session.search("Spirited Away")
>>> matches
  5618  Spirited Away (Sen to Chihiro no kamikakushi) (2001)  ·  Adventure, Animation, Fantasy
>>> picks = session.rate(matches[0], 5, genre="Animation", k=3)
>>> picks[0].movie.title, round(picks[0].score, 3)
('WALL·E (2008)', 0.202)
>>> picks = session.rate("Toy Story", 4.5, genre="Animation", k=3)
>>> [p.movie.title for p in picks]
['Finding Nemo (2003)', 'The Incredibles (2004)', 'WALL·E (2008)']
```

Now lower *Toy Story* to one star. The new rating replaces the old one, and *WALL·E* moves from third place to first.

```pycon
>>> picks = session.rate("Toy Story", 1, genre="Animation", k=3)
>>> [p.movie.title for p in picks]
['WALL·E (2008)', 'My Neighbor Totoro (Tonari no Totoro) (1988)', 'Up (2009)']
>>> session.ratings
{5618: 5, 1: 1}
```

You can reproduce the final ranking from the shell.

```bash
python3 -m movie_rec recommend --rate "Spirited Away=5" --rate "Toy Story=1" \
  --genre Animation -k 3
```

To preview a change without saving it, try `session.recommend({"Toy Story": 4.5}, genre="Animation", k=3)`. Pass `remember=True` to keep a batch of changes in the session. If a query fails, the whole profile stays as it was. The `session.ratings` property returns a copy keyed by movie ID.

Start a fresh `movies.Session()` to reset your ratings or `movies.Session(user=1)` to start from a MovieLens user's history. Ratings you supply take precedence over that history.

## Command line

Run `movie-rec` for examples or `movie-rec recommend --help` for options. You can use `python -m movie_rec` in place of `movie-rec`.

```bash
movie-rec recommend -i -k 5
```

At the prompt, type `matrix` to search, then `The Matrix=5` or `2571=5` to rate it. Try `Inception=4.5` next. The list refreshes after each rating. Press Enter on an empty line to finish. Your ratings stay in memory for that session.

| Goal | Shell | Python (`import movie_rec as movies`) |
| --- | --- | --- |
| Find titles, IDs and genres | `movie-rec search "toy story"` | `movies.search("toy story")` |
| See films with similar audiences | `movie-rec similar "The Godfather" -k 5` | `movies.similar("The Godfather", k=5)` |
| Browse popular movies | `movie-rec recommend --genre Comedy` | `movies.recommend(genre="Comedy")` |
| Start with a user's history | `movie-rec recommend --user 1` | `movies.recommend(user=1)` |

## Cache and custom training

The cache is relative to the current working directory. Pass `--data-dir PATH` before or after a command, or use `data_dir="PATH"` in Python. The model file contains movie factors, titles, genres, IDs and like counts. A cached model works offline for searches, similar movies and recommendations from your own ratings. Training, evaluation and MovieLens user histories need the ratings archive.

```bash
movie-rec download
movie-rec train --rank 48 --ridge 0.2
movie-rec --data-dir data/plain train --rank 32 --ridge 0
```

For direct control over training or an existing ID-based workflow, use `Recommender`. You can also access the model already loaded by a session via `session.model`.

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

With the default snapshot the three animation picks are *Shrek*, *Monsters, Inc.* and *The Incredibles*.

## How the projection works

How can rating *The Matrix* give *Inception* a score? **Collaborative filtering** learns patterns from people who rated some of the same movies. Your input is sparse, with only a few nonzero entries. The model uses 48 learned patterns to turn those entries into scores across 9,742 movies.

### From stars to a preference matrix

The MovieLens ratings matrix $R$ has 610 user rows and 9,742 movie columns. Encode each observed rating as $f(r)=\max(r-2.5,-1)$ and fill missing entries with zero. A five-star rating contributes $2.5$. The floor of $-1$ limits the influence of dislikes. A 2.5-star rating contributes zero but still marks the movie as seen.

To reduce the influence of prolific reviewers, divide each encoded user row $a_u$ by the square root of its length when that length exceeds one.

$$
X_{u,:}=\frac{a_u}{\sqrt{\max(1,\lVert a_u\rVert_2)}}.
$$

Since missing entries count as zeros in the training loss, the model learns both which movies people rated and how they rated them.

### Learning a low-dimensional subspace

The thin singular value decomposition (SVD) pairs orthonormal user directions in $U$ with orthonormal movie directions in $V$. The diagonal entries of $\Sigma$ are the singular values, which measure the strength of each shared pattern.

$$
X=U\Sigma V^\top,\qquad \sigma_1\geq\sigma_2\geq\cdots\geq 0.
$$

Keeping the top $k$ directions gives the truncated SVD $X_k=U_k\Sigma_k V_k^\top$. By the **Eckart–Young–Mirsky theorem**, this minimizes the squared Frobenius error $\lVert X-A\rVert_F^2=\sum_{u,i}(X_{ui}-A_{ui})^2$ over all matrices of rank at most $k$. The discarded singular values tell us exactly how much error remains.

$$
\min_{\mathrm{rank}(A)\leq k}\lVert X-A\rVert_F^2
=\lVert X-X_k\rVert_F^2
=\sum_{j>k}\sigma_j^2.
$$

Training diagonalizes the smaller of two Gram matrices. Both have the same nonzero eigenvalues $\sigma_j^2$. On MovieLens the $610\times610$ user matrix $XX^\top=U\Sigma^2U^\top$ is smaller, so the code recovers movie directions via $X^\top U_k=V_k\Sigma_k$. With at least as many users as movies it obtains $V_k$ directly from $X^\top X=V\Sigma^2V^\top$.

The dense `float32` MovieLens ratings matrix takes 22.7 MiB. If the smallest requested eigenvalue is close enough to zero that rounding in the dot products could affect the rank, training recomputes those products in `float64`. Both paths discard numerically zero directions before scaling the factors. This prevents roundoff from turning repeated rating patterns into extra factors.

### What gets projected?

With the default $k=48$, the columns $v_1,\ldots,v_k$ of $V_k$ span a 48-dimensional subspace $\mathcal S\subseteq\mathbb R^{9742}$. These **latent factors** are generally dense. Each describes a pattern across many movies, learned from ratings alone without genre labels.

With `--ridge 0`, the model takes a sparse vector of movie weights $q$ and finds the closest vector in $\mathcal S$. First $V_k^\top q$ gives the coordinates of your profile. Then $V_k$ maps those coordinates back to one score per movie.

$$
P=V_kV_k^\top,\qquad
Pq=\sum_{j=1}^k\langle q,v_j\rangle v_j
=\underset{z\in\mathcal S}{\arg\min}\thinspace\lVert q-z\rVert_2^2.
$$

This **orthogonal projector** has rank $k$, is symmetric ($P^\top=P$) and is idempotent ($P^2=P$). Applying it again leaves the scores unchanged. It also links training to scoring through $XP=X_k$.

**Sparsity** limits the number of nonzero entries. The closest vector satisfying $\lVert z\rVert_0\leq m$ keeps only the $m$ largest entries of $q$ by magnitude, leaving every unrated movie at zero. **Low rank** limits the number of independent patterns. Even one pattern can give nonzero scores to many unrated movies.

### A four-movie example

Take *The Matrix*, *Inception*, *Frozen* and *Aladdin*, in that order. To isolate the projection step, use zero ridge and start directly with illustrative movie weights $q=(2,0,0,0)^\top$. Suppose the model learned two orthonormal patterns, each pairing two films.

$$
v_1=\frac{1}{\sqrt{2}}(1,1,0,0)^\top,\qquad
v_2=\frac{1}{\sqrt{2}}(0,0,1,1)^\top.
$$

The coordinates are $V_2^\top q=(\sqrt{2},0)^\top$. The rank-two projector averages each pair.

```math
P=V_2V_2^\top=\frac{1}{2}
\begin{bmatrix}
1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \\ 0 & 0 & 1 & 1
\end{bmatrix},
\qquad
Pq=\begin{bmatrix}1 \\ 1 \\ 0 \\ 0\end{bmatrix}.
```

| Movie | Input weight | Score |
| --- | ---: | ---: |
| The Matrix | 2 | 1 |
| Inception | 0 | **1** |
| Frozen | 0 | 0 |
| Aladdin | 0 | 0 |

*The Matrix* is already seen, so *Inception* ranks first among the unseen films. Its entire score came from the shared first pattern.

### How ridge changes the projection

An orthogonal projector keeps every retained coordinate at full strength. The default `--ridge 0.2` uses **spectral shrinkage** to give weaker patterns less influence. Set $\lambda=\text{ridge}\cdot\sigma_1^2$ and weight each direction by $w_j$.

$$
w_j=\frac{\sigma_j^2}{\sigma_j^2+\lambda},\qquad
W=V_k\thinspace\mathrm{diag}(w_1,\ldots,w_k)V_k^\top.
$$

At the default setting, the strongest pattern keeps 83.3% of its amplitude. A pattern with one fifth the singular value keeps only 16.7%. This illustrates the **bias–variance tradeoff**. Shrinking the coordinates introduces bias but can reduce sensitivity to noise.

Like $P$, the matrix $W$ is symmetric, positive semidefinite and has range $\mathcal S$. With positive ridge, $0 \lt w_j \lt 1$, so $W^2\ne W$. Each application shrinks the coordinates again. This loss of idempotence is why the default model is no longer an orthogonal projection.

The same $W$ solves a **reduced-rank ridge regression** problem. The model predicts each training row from itself, so it also acts as a regularized linear autoencoder. The first term measures reconstruction error and the second penalizes large weights.

$$
\min_{\mathrm{rank}(M)\leq k}
\left(\lVert X-XM\rVert_F^2+\lambda\lVert M\rVert_F^2\right).
$$

<details>
<summary>Deriving the weights and the choice of directions</summary>

For a single singular direction, the loss is $\ell(w)=\sigma_j^2(1-w)^2+\lambda w^2$. Setting its derivative to zero gives

$\displaystyle -2\sigma_j^2(1-w)+2\lambda w=0 \quad\Longrightarrow\quad w=\frac{\sigma_j^2}{\sigma_j^2+\lambda}.$

Why keep the top $k$ directions? For $\lambda \gt 0$, let $G=X^\top X$ and $H=G+\lambda I$. Completing the square gives the same loss up to an additive constant.

$\displaystyle \left\lVert H^{1/2}M-H^{-1/2}G\right\rVert_F^2.$

Multiplying by $H^{1/2}$ preserves rank. The target $H^{-1/2}G$ has nonzero singular values $\sigma_j^2/\sqrt{\sigma_j^2+\lambda}$, which increase with $\sigma_j$. By Eckart–Young–Mirsky, keeping the first $k$ gives the best approximation. Multiplying back by $H^{-1/2}$ yields $W$. For $\lambda=0$, the result follows directly from $XP=X_k$.

</details>

### Scoring unseen movies

The model stores one $k$-dimensional vector $b_i$ per movie as row $b_i^\top$ of the factor matrix $B$. Splitting each weight across two factors gives

$$
B=X^\top U_k(\Sigma_k^2+\lambda I)^{-1/2}
=V_k\thinspace\mathrm{diag}(\sqrt{w_1},\ldots,\sqrt{w_k}),
\qquad BB^\top=W.
$$

For each rated movie with a nonzero factor vector, set $q_i=f(r_i)/\lVert b_i\rVert_2$. All other entries are zero. This normalizes each rated movie's vector to unit length. Likes pull the profile $p$ toward a movie's direction and dislikes push it away. The model builds $p$ using only the rated rows, then scores the catalog with one matrix-vector product.

$$
p=B^\top q=\sum_{i:\thinspace q_i\ne 0} f(r_i)\frac{b_i}{\lVert b_i\rVert_2},
\qquad
s=Bp=B(B^\top q)=Wq.
$$

The computation goes from 9,742 entries to 48 coordinates and back without building the movie-by-movie matrix. A candidate's score depends on the length of its vector and its angle $\theta$ with the profile. Scores measure relative affinity within a query and have no direct interpretation as star ratings or probabilities.

$$
s_j=b_j^\top p=\lVert b_j\rVert_2\lVert p\rVert_2\cos\theta
=\sum_i q_i\thinspace b_j^\top b_i.
$$

Each term is one rating's contribution. Here are the scores for the [one-shot example](#one-shot-example), rounded to four decimal places.

| Candidate | The Matrix (5 stars) | Inception (5 stars) | Aladdin (1 star) | Score |
| --- | ---: | ---: | ---: | ---: |
| Interstellar | 0.1025 | 0.2188 | 0.0047 | **0.3260** |
| WALL·E | 0.1347 | 0.1897 | −0.0150 | **0.3094** |
| Iron Man | 0.1225 | 0.1532 | −0.0070 | **0.2687** |

The explanation names *Inception* for all three picks because it made the largest positive contribution among the liked films. The low rating for *Aladdin* slightly raises the score for *Interstellar* because both the rating weight and the dot product are negative.

The model excludes rated titles and movies with no learned signal, applies any genre filter and returns the highest scores. With no usable positive rating or a zero profile, it falls back to popularity. The separate `similar` command uses cosine similarity multiplied by $L/(L+5)$, where $L$ is the candidate's number of likes, to discount weakly supported matches.

The [projection tests](tests/test_model.py) compare both paths in [the model](movie_rec/model.py) with a direct SVD. They check the optimal reconstruction error at zero ridge and verify that positive ridge breaks idempotence. The [evaluation on new users](#evaluation-on-new-users) measures ranking quality separately from reconstruction error.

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
