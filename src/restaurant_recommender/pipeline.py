from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from .data import apply_training_restaurant_stats, load_restaurant_data
from .evaluate import evaluate_methods
from .models import HybridRecommender
from .split import item_cold_start_split, user_warm_start_split


def run_training_evaluation(
    data_dir: Path,
    artifacts_dir: Path,
    max_reviews: int | None = None,
    min_user_interactions: int = 2,
    min_item_interactions: int = 1,
    factors: int = 64,
    iterations: int = 12,
    hybrid_alpha: float = 0.65,
    warm_test_fraction: float = 0.2,
    cold_item_fraction: float = 0.2,
    split_seed: int = 42,
) -> pd.DataFrame:
    reviews, restaurants = load_restaurant_data(
        data_dir,
        max_reviews=max_reviews,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
    )
    warm_train, warm_test = user_warm_start_split(reviews, test_fraction=warm_test_fraction, seed=split_seed)
    warm_restaurants = apply_training_restaurant_stats(restaurants, warm_train)
    warm_model = HybridRecommender(alpha=hybrid_alpha).fit(warm_train, warm_restaurants, factors=factors, iterations=iterations)
    warm_results = evaluate_methods(warm_model, warm_test, cold_items=set())
    warm_results.insert(0, "protocol", "warm_start")

    cold_train, cold_test, cold_items = item_cold_start_split(reviews, item_fraction=cold_item_fraction, seed=split_seed)
    cold_restaurants = apply_training_restaurant_stats(restaurants, cold_train)
    cold_model = HybridRecommender(alpha=hybrid_alpha).fit(cold_train, cold_restaurants, factors=factors, iterations=iterations)
    cold_results = evaluate_methods(cold_model, cold_test, cold_items=cold_items)
    cold_results.insert(0, "protocol", "cold_start_items")

    results = pd.concat([warm_results, cold_results], ignore_index=True)
    final_restaurants = apply_training_restaurant_stats(restaurants, reviews)
    final_model = HybridRecommender(alpha=hybrid_alpha).fit(reviews, final_restaurants, factors=factors, iterations=iterations)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "warm_train_rows": len(warm_train),
            "warm_test_rows": len(warm_test),
            "cold_train_rows": len(cold_train),
            "cold_test_rows": len(cold_test),
            "cold_start_items": sorted(cold_items),
        },
        artifacts_dir / "model.joblib",
    )
    results.to_csv(artifacts_dir / "evaluation_results.csv", index=False)
    (artifacts_dir / "evaluation_results.json").write_text(json.dumps(results.to_dict(orient="records"), indent=2), encoding="utf-8")

    preview_user = reviews["user_id"].iloc[0]
    final_model.recommend(preview_user, k=10, method="hybrid").to_csv(artifacts_dir / "recommendations_preview.csv", index=False)
    return results
