from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from .features import build_content_matrix, positive_weighted_interactions


@dataclass
class IdMaps:
    users: list[str]
    items: list[str]
    user_to_idx: dict[str, int]
    item_to_idx: dict[str, int]


def make_id_maps(interactions: pd.DataFrame, restaurants: pd.DataFrame) -> IdMaps:
    users = sorted(interactions["user_id"].unique().tolist())
    items = restaurants["business_id"].tolist()
    return IdMaps(users, items, {u: i for i, u in enumerate(users)}, {b: i for i, b in enumerate(items)})


def make_user_item_matrix(interactions: pd.DataFrame, maps: IdMaps) -> sparse.csr_matrix:
    positives = positive_weighted_interactions(interactions)
    rows = positives["user_id"].map(maps.user_to_idx)
    cols = positives["business_id"].map(maps.item_to_idx)
    valid = rows.notna() & cols.notna()
    return sparse.csr_matrix(
        (positives.loc[valid, "weight"], (rows[valid].astype(int), cols[valid].astype(int))),
        shape=(len(maps.users), len(maps.items)),
    )


class PopularityRecommender:
    def fit(self, train: pd.DataFrame, restaurants: pd.DataFrame) -> "PopularityRecommender":
        positives = positive_weighted_interactions(train)
        agg = positives.groupby("business_id")["weight"].sum()
        self.items_ = restaurants["business_id"].tolist()
        self.scores_ = np.array([agg.get(item, 0.0) for item in self.items_], dtype=float)
        if self.scores_.max(initial=0) > 0:
            self.scores_ = self.scores_ / self.scores_.max()
        return self

    def score(self, user_id: str | None = None) -> np.ndarray:
        return self.scores_.copy()


class ExplicitALS:
    def __init__(self, factors: int = 64, iterations: int = 12, regularization: float = 0.08, alpha: float = 20.0, seed: int = 42):
        self.factors = factors
        self.iterations = iterations
        self.regularization = regularization
        self.alpha = alpha
        self.seed = seed

    def fit(self, user_item: sparse.csr_matrix) -> "ExplicitALS":
        try:
            from implicit.als import AlternatingLeastSquares

            model = AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.regularization,
                iterations=self.iterations,
                random_state=self.seed,
            )
            model.fit((user_item * self.alpha).astype("double"))
            self.user_factors_ = model.user_factors
            self.item_factors_ = model.item_factors
            self.backend_ = "implicit"
            return self
        except Exception:
            self.backend_ = "numpy_als"

        rng = np.random.default_rng(self.seed)
        users, items = user_item.shape
        k = min(self.factors, max(1, min(users, items) - 1))
        self.user_factors_ = rng.normal(scale=0.01, size=(users, k))
        self.item_factors_ = rng.normal(scale=0.01, size=(items, k))
        confidence = (user_item.toarray() * self.alpha) + 1.0
        preference = (user_item.toarray() > 0).astype(float)
        eye = np.eye(k)
        for _ in range(self.iterations):
            yty = self.item_factors_.T @ self.item_factors_
            for u in range(users):
                cu = np.diag(confidence[u])
                self.user_factors_[u] = np.linalg.solve(
                    yty + self.item_factors_.T @ (cu - np.eye(items)) @ self.item_factors_ + self.regularization * eye,
                    self.item_factors_.T @ cu @ preference[u],
                )
            xtx = self.user_factors_.T @ self.user_factors_
            for i in range(items):
                ci = np.diag(confidence[:, i])
                self.item_factors_[i] = np.linalg.solve(
                    xtx + self.user_factors_.T @ (ci - np.eye(users)) @ self.user_factors_ + self.regularization * eye,
                    self.user_factors_.T @ ci @ preference[:, i],
                )
        return self

    def score_user(self, user_index: int) -> np.ndarray:
        return self.user_factors_[user_index] @ self.item_factors_.T


class ContentRecommender:
    def fit(self, train: pd.DataFrame, restaurants: pd.DataFrame, maps: IdMaps) -> "ContentRecommender":
        self.maps = maps
        self.restaurants = restaurants.reset_index(drop=True)
        self.content_matrix_, self.transformer_ = build_content_matrix(self.restaurants)
        self.user_profiles_ = {}
        positives = positive_weighted_interactions(train)
        for user_id, group in positives.groupby("user_id"):
            idx = [maps.item_to_idx[item] for item in group["business_id"] if item in maps.item_to_idx]
            if idx:
                weights = group[group["business_id"].isin(maps.item_to_idx)]["weight"].to_numpy()
                profile = self.content_matrix_[idx].multiply(weights[:, None]).mean(axis=0)
                self.user_profiles_[user_id] = sparse.csr_matrix(profile)
        self.global_profile_ = self.content_matrix_.mean(axis=0)
        return self

    def score(self, user_id: str) -> np.ndarray:
        profile = self.user_profiles_.get(user_id, sparse.csr_matrix(self.global_profile_))
        scores = cosine_similarity(profile, self.content_matrix_).ravel()
        return np.nan_to_num(scores)


class HybridRecommender:
    def __init__(self, alpha: float = 0.65):
        self.alpha = alpha

    def fit(self, train: pd.DataFrame, restaurants: pd.DataFrame, factors: int = 64, iterations: int = 12) -> "HybridRecommender":
        self.restaurants = restaurants.reset_index(drop=True)
        self.maps = make_id_maps(train, self.restaurants)
        self.train_matrix = make_user_item_matrix(train, self.maps)
        self.item_train_counts = np.asarray((self.train_matrix > 0).sum(axis=0)).ravel()
        self.user_train_counts = np.asarray((self.train_matrix > 0).sum(axis=1)).ravel()
        self.popularity = PopularityRecommender().fit(train, self.restaurants)
        self.als = ExplicitALS(factors=factors, iterations=iterations).fit(self.train_matrix)
        self.content = ContentRecommender().fit(train, self.restaurants, self.maps)
        self.seen_by_user = train.groupby("user_id")["business_id"].apply(set).to_dict()
        return self

    def score(self, user_id: str, method: str) -> np.ndarray:
        if method == "popularity":
            return self.popularity.score(user_id)
        if method == "content":
            return _normalize(self.content.score(user_id))
        if method in {"als", "hybrid"}:
            als_scores = np.zeros(len(self.maps.items), dtype=float)
            if user_id in self.maps.user_to_idx:
                als_scores = self.als.score_user(self.maps.user_to_idx[user_id])
            als_scores[self.item_train_counts == 0] = 0.0
            als_scores = _normalize(als_scores)
            if method == "als":
                return als_scores
            content_scores = _normalize(self.content.score(user_id))
            has_user_cf = user_id in self.maps.user_to_idx and self.user_train_counts[self.maps.user_to_idx[user_id]] > 0
            if not has_user_cf:
                return content_scores
            hybrid_scores = self._rerank_hybrid_candidates(als_scores, content_scores, np.arange(len(self.maps.items)))
            hybrid_scores[self.item_train_counts == 0] = content_scores[self.item_train_counts == 0]
            return hybrid_scores
        raise ValueError(f"Unknown method: {method}")

    def recommend(self, user_id: str, k: int = 10, method: str = "hybrid", include_seen: bool = False) -> pd.DataFrame:
        if method == "hybrid":
            return self._recommend_hybrid(user_id, k=k, include_seen=include_seen)
        scores = self.score(user_id, method)
        if not include_seen:
            for item in self.seen_by_user.get(user_id, set()):
                if item in self.maps.item_to_idx:
                    scores[self.maps.item_to_idx[item]] = -np.inf
        order = np.argsort(-scores)[:k]
        out = self.restaurants.iloc[order][["business_id", "name", "categories", "price", "city", "state"]].copy()
        out["rank"] = np.arange(1, len(out) + 1)
        out["score"] = scores[order]
        out["als_score"] = self.score(user_id, "als")[order]
        out["content_score"] = self.score(user_id, "content")[order]
        out["explanation"] = out.apply(lambda r: _explain(r, out.loc[r.name, "als_score"], out.loc[r.name, "content_score"]), axis=1)
        return out[["rank", "business_id", "name", "score", "als_score", "content_score", "categories", "price", "city", "state", "explanation"]]

    def _recommend_hybrid(self, user_id: str, k: int = 10, include_seen: bool = False) -> pd.DataFrame:
        als_scores = self.score(user_id, "als")
        content_scores = self.score(user_id, "content")
        candidate_als = als_scores.copy()
        candidate_content = content_scores.copy()
        if not include_seen:
            for item in self.seen_by_user.get(user_id, set()):
                if item in self.maps.item_to_idx:
                    idx = self.maps.item_to_idx[item]
                    candidate_als[idx] = -np.inf
                    candidate_content[idx] = -np.inf

        pool_size = min(len(self.maps.items), max(k * 5, 50))
        candidates = np.union1d(_top_indices(candidate_als, pool_size), _top_indices(candidate_content, pool_size))
        hybrid_scores = self._rerank_hybrid_candidates(als_scores, content_scores, candidates)
        if not include_seen:
            for item in self.seen_by_user.get(user_id, set()):
                if item in self.maps.item_to_idx:
                    hybrid_scores[self.maps.item_to_idx[item]] = -np.inf
        order = candidates[np.argsort(-hybrid_scores[candidates])[:k]]
        out = self.restaurants.iloc[order][["business_id", "name", "categories", "price", "city", "state"]].copy()
        out["rank"] = np.arange(1, len(out) + 1)
        out["score"] = hybrid_scores[order]
        out["als_score"] = als_scores[order]
        out["content_score"] = content_scores[order]
        out["explanation"] = out.apply(lambda r: _explain(r, out.loc[r.name, "als_score"], out.loc[r.name, "content_score"]), axis=1)
        return out[["rank", "business_id", "name", "score", "als_score", "content_score", "categories", "price", "city", "state", "explanation"]]

    def _rerank_hybrid_candidates(self, als_scores: np.ndarray, content_scores: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        hybrid_scores = np.full(len(self.maps.items), -np.inf, dtype=float)
        if len(candidates) == 0:
            return hybrid_scores

        als_candidate_scores = _normalize_subset(als_scores, candidates)
        content_candidate_scores = _normalize_subset(content_scores, candidates)
        als_rank_scores = _candidate_rank_scores(als_scores, candidates)
        content_rank_scores = _candidate_rank_scores(content_scores, candidates)
        als_signal = (0.5 * als_candidate_scores) + (0.5 * als_rank_scores)
        content_signal = (0.5 * content_candidate_scores) + (0.5 * content_rank_scores)
        hybrid_scores[candidates] = (self.alpha * als_signal) + ((1 - self.alpha) * content_signal)

        unseen = candidates[self.item_train_counts[candidates] == 0]
        if len(unseen) > 0:
            hybrid_scores[unseen] = content_signal[np.isin(candidates, unseen)]
        return hybrid_scores


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = values.min(initial=0), values.max(initial=0)
    if hi <= lo:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def _rank_percentile(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks / max(len(values) - 1, 1)


def _top_indices(scores: np.ndarray, n: int) -> np.ndarray:
    finite = np.flatnonzero(np.isfinite(scores))
    if len(finite) == 0:
        return finite
    n = min(n, len(finite))
    partition = np.argpartition(-scores[finite], n - 1)[:n]
    top = finite[partition]
    return top[np.argsort(-scores[top])]


def _normalize_subset(scores: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    values = scores[candidates]
    finite_values = values[np.isfinite(values)]
    if len(finite_values) == 0:
        return np.zeros(len(candidates), dtype=float)
    low = finite_values.min(initial=0)
    high = finite_values.max(initial=0)
    if high <= low:
        return np.zeros(len(candidates), dtype=float)
    return np.nan_to_num((values - low) / (high - low), nan=0.0, posinf=0.0, neginf=0.0)


def _candidate_rank_scores(scores: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    ranked = _top_indices(scores, len(scores))
    rank_by_item = {item: rank for rank, item in enumerate(ranked)}
    worst_rank = len(ranked)
    ranks = np.array([rank_by_item.get(item, worst_rank) for item in candidates], dtype=float)
    return 1.0 / (ranks + 1.0)


def _explain(row: pd.Series, als_score: float, content_score: float) -> str:
    parts = []
    if als_score > 0:
        parts.append("collaborative signal")
    if content_score > 0:
        parts.append("matches cuisine/price/location profile")
    cats = ", ".join(str(row["categories"]).split(", ")[:3])
    return f"{'; '.join(parts) or 'fallback ranking'}; {cats}; price {row['price']}; {row['city']}, {row['state']}"
