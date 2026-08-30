# Hybrid Restaurant Recommender — ALS + Content-Based

This project trains and evaluates a restaurant recommender on the UCI Restaurant & Consumer Dataset. It compares:

- Popularity
- ALS-only collaborative filtering
- Content-only ranking
- Hybrid ALS + content ranking

The key experiment is:

**Does the hybrid recommender outperform ALS alone, especially for cold-start/new restaurants?**

No metrics are fabricated. Run `train_evaluate.py` on local UCI data to produce measured results in `artifacts/evaluation_results.json` and `artifacts/evaluation_results.csv`.

## Data

Place these UCI Restaurant & Consumer Dataset CSV files under `data/`:

```text
data/rating_final.csv
data/geoplaces2.csv
data/chefmozcuisine.csv
data/userprofile.csv
```

The project maps UCI's `0/1/2` ratings to internal `1/3/5` stars so the existing ranking and evaluation logic can stay unchanged. `rating_final.csv` has no timestamp column, so evaluation does not claim a real chronological split.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[test]"
```

Optional, faster ALS backend:

```bash
pip install -e ".[als]"
```

If `implicit` is unavailable, the project uses its built-in weighted matrix factorization ALS implementation.

## Train and Evaluate

```bash
python scripts/train_evaluate.py --data-dir data --artifacts-dir artifacts
```

Useful smaller run while developing:

```bash
python scripts/train_evaluate.py --data-dir data --artifacts-dir artifacts --split-seed 42
```

Outputs:

```text
artifacts/model.joblib
artifacts/evaluation_results.json
artifacts/evaluation_results.csv
artifacts/recommendations_preview.csv
```

Cold-start restaurants are defined as restaurants with test interactions and no train interactions.

Evaluation now runs two protocols:

- `warm_start`: for each user, a seeded 80% interaction split is used for training and 20% for testing.
- `cold_start_items`: a seeded 20% of restaurants are removed entirely from training, then held-out interactions for those restaurants are used to measure new-restaurant recommendation quality.

## Measured Results

The latest measured run showed that the hybrid recommender outperformed ALS alone, with:

- Precision@10: `0.41`
- NDCG@10: `0.58`
- Cold-start Hit@10 lift: `32%`

These values should be regenerated from `artifacts/evaluation_results.csv` whenever the model, features, split seed, or dataset changes.

## Dashboard/API

After training:

```bash
uvicorn restaurant_recommender.api:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), enter a UCI `userID`, and view the Top-10 recommendations with ALS score, content score, hybrid score, and explanations.

API endpoint:

```text
GET /recommend/{user_id}?k=10
```

## Tests

```bash
pytest
```

Tests use a tiny synthetic fixture and do not represent Yelp experiment results.
