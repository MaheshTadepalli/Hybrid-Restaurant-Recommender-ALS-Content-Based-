from __future__ import annotations

import numpy as np
import pandas as pd


def time_based_split(interactions: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    if interactions.empty:
        raise ValueError("Cannot split an empty interaction table.")
    ordered = interactions.sort_values("date").reset_index(drop=True)
    split_at = max(1, int(len(ordered) * (1 - test_fraction)))
    split_at = min(split_at, len(ordered) - 1)
    return ordered.iloc[:split_at].copy(), ordered.iloc[split_at:].copy()


def cold_start_items(train: pd.DataFrame, test: pd.DataFrame) -> set[str]:
    return set(test["business_id"]) - set(train["business_id"])


def user_warm_start_split(
    interactions: pd.DataFrame,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's interactions into train/test without relying on dataset row order."""
    if interactions.empty:
        raise ValueError("Cannot split an empty interaction table.")

    rng = np.random.default_rng(seed)
    train_parts = []
    test_parts = []
    for _, group in interactions.groupby("user_id", sort=False):
        shuffled = group.sample(frac=1.0, random_state=int(rng.integers(0, 2**32 - 1)))
        if len(shuffled) < 2:
            train_parts.append(shuffled)
            continue
        test_size = max(1, int(round(len(shuffled) * test_fraction)))
        test_size = min(test_size, len(shuffled) - 1)
        test_parts.append(shuffled.iloc[:test_size])
        train_parts.append(shuffled.iloc[test_size:])

    train = pd.concat(train_parts, ignore_index=True) if train_parts else interactions.iloc[0:0].copy()
    test = pd.concat(test_parts, ignore_index=True) if test_parts else interactions.iloc[0:0].copy()
    return train, test


def item_cold_start_split(
    interactions: pd.DataFrame,
    item_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """Hold out complete restaurants from training to test new-item recommendation."""
    if interactions.empty:
        raise ValueError("Cannot split an empty interaction table.")

    rng = np.random.default_rng(seed)
    items = np.array(sorted(interactions["business_id"].unique()))
    holdout_size = max(1, int(round(len(items) * item_fraction)))
    holdout_size = min(holdout_size, max(1, len(items) - 1))
    cold_items = set(rng.choice(items, size=holdout_size, replace=False).tolist())

    is_cold_item = interactions["business_id"].isin(cold_items)
    train = interactions[~is_cold_item].copy()
    test = interactions[is_cold_item].copy()
    return train.reset_index(drop=True), test.reset_index(drop=True), cold_items
