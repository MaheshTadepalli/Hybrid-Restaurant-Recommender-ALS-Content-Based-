from __future__ import annotations

import numpy as np
import pandas as pd

from restaurant_recommender.data import apply_training_restaurant_stats, make_sample_data
from restaurant_recommender.evaluate import evaluate_methods
from restaurant_recommender.models import HybridRecommender
from restaurant_recommender.split import cold_start_items, item_cold_start_split, time_based_split, user_warm_start_split


def test_time_split_respects_chronology():
    reviews, _ = make_sample_data()
    train, test = time_based_split(reviews, test_fraction=0.25)
    assert train["date"].max() <= test["date"].min()


def test_user_warm_start_split_keeps_users_in_train_and_test():
    reviews, _ = make_sample_data()
    train, test = user_warm_start_split(reviews, test_fraction=0.25, seed=7)
    assert set(test["user_id"]).issubset(set(train["user_id"]))
    assert len(train) + len(test) == len(reviews)


def test_item_cold_start_split_removes_held_out_restaurants_from_train():
    reviews, _ = make_sample_data()
    train, test, held_out = item_cold_start_split(reviews, item_fraction=0.3, seed=7)
    assert held_out
    assert set(train["business_id"]).isdisjoint(held_out)
    assert set(test["business_id"]).issubset(held_out)


def test_test_interactions_do_not_affect_training_restaurant_features():
    reviews, restaurants = make_sample_data()
    train, test = user_warm_start_split(reviews, test_fraction=0.25, seed=7)
    baseline = apply_training_restaurant_stats(restaurants, train)
    changed_test = test.copy()
    changed_test["stars"] = 1
    training_only = apply_training_restaurant_stats(restaurants, train)
    leaky_full_data = apply_training_restaurant_stats(restaurants, pd.concat([train, changed_test], ignore_index=True))

    assert baseline[["business_id", "stars", "review_count"]].equals(
        training_only[["business_id", "stars", "review_count"]]
    )
    assert not baseline[["business_id", "stars", "review_count"]].equals(
        leaky_full_data[["business_id", "stars", "review_count"]]
    )


def test_hybrid_uses_content_score_for_unseen_items():
    reviews, restaurants = make_sample_data()
    train = reviews[reviews["business_id"] != "r5"].copy()
    model = HybridRecommender(alpha=0.65).fit(train, restaurants, factors=3, iterations=2)
    unseen_idx = model.maps.item_to_idx["r5"]
    assert model.item_train_counts[unseen_idx] == 0
    assert model.score("u3", "hybrid")[unseen_idx] > 0
    assert np.isfinite(model.recommend("u3", k=3, method="hybrid")["score"]).all()


def test_cold_start_item_can_enter_hybrid_candidate_set():
    reviews, restaurants = make_sample_data()
    clone = restaurants[restaurants["business_id"] == "r1"].copy()
    clone.loc[:, "business_id"] = "r8"
    clone.loc[:, "name"] = "Noodle House Annex"
    clone.loc[:, "stars"] = 0.0
    clone.loc[:, "review_count"] = 0
    restaurants = pd.concat([restaurants, clone], ignore_index=True)

    model = HybridRecommender(alpha=0.65).fit(reviews, restaurants, factors=3, iterations=2)
    recs = model.recommend("u1", k=5, method="hybrid")
    assert "r8" in set(recs["business_id"])


def test_warm_start_hybrid_keeps_als_and_content_candidates_available():
    reviews, restaurants = make_sample_data()
    train, _ = user_warm_start_split(reviews, test_fraction=0.25, seed=7)
    model = HybridRecommender(alpha=0.65).fit(train, restaurants, factors=3, iterations=2)
    recs = model.recommend("u1", k=5, method="hybrid")
    als_recs = set(model.recommend("u1", k=5, method="als")["business_id"])
    content_recs = set(model.recommend("u1", k=5, method="content")["business_id"])
    assert np.isfinite(recs["score"]).all()
    assert set(recs["business_id"]) & als_recs
    assert set(recs["business_id"]) & content_recs


def test_hybrid_recommender_returns_top_10_shape():
    reviews, restaurants = make_sample_data()
    train, _ = time_based_split(reviews, test_fraction=0.25)
    model = HybridRecommender(alpha=0.5).fit(train, restaurants, factors=3, iterations=2)
    recs = model.recommend("u1", k=3)
    assert list(recs.columns) == [
        "rank", "business_id", "name", "score", "als_score", "content_score",
        "categories", "price", "city", "state", "explanation",
    ]
    assert len(recs) == 3
    assert np.isfinite(recs["score"]).all()


def test_evaluation_reports_all_methods_and_cold_start_metric():
    reviews, restaurants = make_sample_data()
    train, test = time_based_split(reviews, test_fraction=0.25)
    model = HybridRecommender(alpha=0.5).fit(train, restaurants, factors=3, iterations=2)
    results = evaluate_methods(model, test, cold_start_items(train, test), k=3)
    assert set(results["method"]) == {"popularity", "als", "content", "hybrid"}
    assert "cold_start_hit@10" in results.columns
