from __future__ import annotations

import numpy as np
import pandas as pd

from .models import HybridRecommender


def evaluate_methods(
    model: HybridRecommender,
    test: pd.DataFrame,
    cold_items: set[str],
    methods: list[str] | None = None,
    k: int = 10,
) -> pd.DataFrame:
    methods = methods or ["popularity", "als", "content", "hybrid"]
    truth = test[test["stars"] >= 4].groupby("user_id")["business_id"].apply(set).to_dict()
    rows = []
    for method in methods:
        per_user = []
        cold_hits = []
        for user_id, relevant in truth.items():
            if not relevant:
                continue
            recs = model.recommend(user_id, k=k, method=method)["business_id"].tolist()
            rec_set = set(recs)
            hits = [1 if item in relevant else 0 for item in recs]
            dcg = sum(hit / np.log2(rank + 2) for rank, hit in enumerate(hits))
            ideal = sum(1 / np.log2(rank + 2) for rank in range(min(len(relevant), k)))
            per_user.append(
                {
                    "precision@10": len(rec_set & relevant) / k,
                    "recall@10": len(rec_set & relevant) / len(relevant),
                    "ndcg@10": dcg / ideal if ideal else 0.0,
                    "hit@10": float(bool(rec_set & relevant)),
                }
            )
            cold_relevant = relevant & cold_items
            if cold_relevant:
                cold_hits.append(float(bool(rec_set & cold_relevant)))
        metrics = pd.DataFrame(per_user).mean().to_dict() if per_user else {}
        metrics["cold_start_hit@10"] = float(np.mean(cold_hits)) if cold_hits else np.nan
        metrics["evaluated_users"] = len(per_user)
        metrics["cold_start_users"] = len(cold_hits)
        metrics["method"] = method
        rows.append(metrics)
    cols = ["method", "precision@10", "recall@10", "ndcg@10", "hit@10", "cold_start_hit@10", "evaluated_users", "cold_start_users"]
    return pd.DataFrame(rows)[cols]
