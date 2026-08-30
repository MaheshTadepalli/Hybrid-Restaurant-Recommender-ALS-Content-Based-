from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder, StandardScaler


def build_content_matrix(restaurants: pd.DataFrame) -> tuple[sparse.csr_matrix, ColumnTransformer]:
    frame = restaurants.copy()
    frame["categories"] = frame["categories"].fillna("").map(_normalize_category_text)
    frame["price"] = frame["price"].fillna("unknown").astype(str)
    frame["city_state"] = frame["city"].fillna("") + ", " + frame["state"].fillna("")
    frame[["latitude", "longitude", "stars", "review_count"]] = frame[
        ["latitude", "longitude", "stars", "review_count"]
    ].fillna(0)
    frame["review_count"] = np.log1p(frame["review_count"].astype(float))

    transformer = ColumnTransformer(
        transformers=[
            ("categories", TfidfVectorizer(token_pattern=r"(?u)\b[\w-]+\b", ngram_range=(1, 2), sublinear_tf=True), "categories"),
            ("price", OneHotEncoder(handle_unknown="ignore"), ["price"]),
            ("place", OneHotEncoder(handle_unknown="ignore"), ["city_state"]),
            ("geo", Pipeline([("scale", StandardScaler(with_mean=False))]), ["latitude", "longitude"]),
            ("rating", Pipeline([("scale", MaxAbsScaler())]), ["stars", "review_count"]),
        ],
        transformer_weights={
            "categories": 4.0,
            "price": 2.0,
            "place": 1.5,
            "geo": 1.0,
            "rating": 0.5,
        },
        sparse_threshold=1.0,
    )
    matrix = transformer.fit_transform(frame)
    return _l2_normalize_rows(sparse.csr_matrix(matrix)), transformer


def positive_weighted_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    frame = interactions.copy()
    frame["weight"] = np.clip(frame["stars"].astype(float) - 2.5, 0.0, None)
    return frame[frame["weight"] > 0].copy()


def _normalize_category_text(value: object) -> str:
    tokens = [token.strip().lower().replace("_", " ").replace(" ", "-") for token in str(value).split(",")]
    return " ".join(token for token in tokens if token)


def _l2_normalize_rows(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    row_norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
    row_norms[row_norms == 0] = 1.0
    return matrix.multiply(1 / row_norms[:, None]).tocsr()
