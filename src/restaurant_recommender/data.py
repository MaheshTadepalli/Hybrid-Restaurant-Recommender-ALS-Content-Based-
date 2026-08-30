from __future__ import annotations

from pathlib import Path

import pandas as pd


RATING_FILE = "rating_final.csv"
PLACES_FILE = "geoplaces2.csv"
CUISINE_FILE = "chefmozcuisine.csv"
USER_PROFILE_FILE = "userprofile.csv"
REQUIRED_UCI_FILES = [RATING_FILE, PLACES_FILE, CUISINE_FILE, USER_PROFILE_FILE]


def validate_uci_files(data_dir: Path) -> None:
    missing = [name for name in REQUIRED_UCI_FILES if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing UCI Restaurant & Consumer Dataset files: "
            + ", ".join(missing)
            + f". Place them under {data_dir.resolve()}."
        )


def load_restaurant_data(
    data_dir: Path,
    max_reviews: int | None = None,
    min_user_interactions: int = 2,
    min_item_interactions: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load UCI Restaurant & Consumer data into the project's shared schema."""
    validate_uci_files(data_dir)

    ratings = _read_csv(data_dir / RATING_FILE)
    places = _read_csv(data_dir / PLACES_FILE)
    cuisines = _read_csv(data_dir / CUISINE_FILE)
    users = _read_csv(data_dir / USER_PROFILE_FILE)

    if max_reviews is not None:
        ratings = ratings.head(max_reviews).copy()

    restaurants = _build_restaurants(places, cuisines)
    reviews = _build_interactions(ratings, users, restaurants)

    reviews = _filter_min_counts(reviews, "user_id", min_user_interactions)
    reviews = _filter_min_counts(reviews, "business_id", min_item_interactions)
    restaurants = restaurants[restaurants["business_id"].isin(reviews["business_id"].unique())].copy()
    return reviews.reset_index(drop=True), restaurants.reset_index(drop=True)


def load_yelp_restaurant_data(
    data_dir: Path,
    max_reviews: int | None = None,
    min_user_interactions: int = 2,
    min_item_interactions: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible entrypoint; now loads the UCI dataset."""
    return load_restaurant_data(data_dir, max_reviews, min_user_interactions, min_item_interactions)


def _read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def apply_training_restaurant_stats(restaurants: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Attach interaction-derived item features using only the provided training rows."""
    enriched = restaurants.copy()
    rating_stats = (
        train.groupby("business_id")
        .agg(stars=("stars", "mean"), review_count=("stars", "size"))
        .reset_index()
    )
    enriched = enriched.drop(columns=["stars", "review_count"], errors="ignore").merge(
        rating_stats,
        on="business_id",
        how="left",
    )
    enriched["stars"] = enriched["stars"].fillna(0.0)
    enriched["review_count"] = enriched["review_count"].fillna(0).astype(int)
    return enriched


def _build_restaurants(places: pd.DataFrame, cuisines: pd.DataFrame) -> pd.DataFrame:
    cuisine_text = (
        cuisines.assign(Rcuisine=cuisines["Rcuisine"].fillna("").astype(str).str.replace("_", " ", regex=False))
        .groupby("placeID")["Rcuisine"]
        .apply(lambda values: ", ".join(sorted(set(v for v in values if v))))
        .rename("cuisine_text")
        .reset_index()
    )

    restaurants = places.merge(cuisine_text, on="placeID", how="left")
    restaurants["business_id"] = restaurants["placeID"].astype(str)
    restaurants["name"] = restaurants["name"].fillna(restaurants["business_id"]).astype(str)
    restaurants["categories"] = "Restaurants"
    has_cuisine = restaurants["cuisine_text"].fillna("").str.len() > 0
    restaurants.loc[has_cuisine, "categories"] = "Restaurants, " + restaurants.loc[has_cuisine, "cuisine_text"]
    restaurants["price"] = restaurants["price"].fillna("unknown").astype(str).str.lower()
    restaurants["city"] = restaurants["city"].replace("?", pd.NA).fillna("unknown").astype(str)
    restaurants["state"] = restaurants["state"].replace("?", pd.NA).fillna(restaurants["country"]).fillna("unknown").astype(str)
    restaurants["latitude"] = pd.to_numeric(restaurants["latitude"], errors="coerce").fillna(0.0)
    restaurants["longitude"] = pd.to_numeric(restaurants["longitude"], errors="coerce").fillna(0.0)
    restaurants["stars"] = 0.0
    restaurants["review_count"] = 0
    return restaurants[
        ["business_id", "name", "categories", "price", "city", "state", "latitude", "longitude", "stars", "review_count"]
    ].drop_duplicates("business_id")


def _build_interactions(ratings: pd.DataFrame, users: pd.DataFrame, restaurants: pd.DataFrame) -> pd.DataFrame:
    known_users = set(users["userID"].astype(str))
    known_places = set(restaurants["business_id"])
    reviews = ratings.copy()
    reviews["user_id"] = reviews["userID"].astype(str)
    reviews["business_id"] = reviews["placeID"].astype(str)
    reviews["stars"] = reviews["rating"].apply(_uci_rating_to_stars)
    reviews = reviews[reviews["user_id"].isin(known_users) & reviews["business_id"].isin(known_places)].copy()
    reviews = reviews.dropna(subset=["user_id", "business_id", "stars"]).reset_index(drop=True)

    # UCI rating_final.csv has no timestamp, so row order is used as a stable temporal proxy.
    reviews["date"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(reviews.index, unit="D")
    return reviews[["user_id", "business_id", "stars", "date"]]


def _uci_rating_to_stars(value: float) -> float:
    rating = pd.to_numeric(value, errors="coerce")
    if pd.isna(rating):
        return 0.0
    return float((rating * 2) + 1)


def _filter_min_counts(frame: pd.DataFrame, column: str, minimum: int) -> pd.DataFrame:
    if minimum <= 1 or frame.empty:
        return frame
    counts = frame[column].value_counts()
    return frame[frame[column].isin(counts[counts >= minimum].index)].copy()


def make_sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    restaurants = pd.DataFrame(
        [
            ("r1", "Noodle House", "Restaurants, Chinese, Noodles", "medium", "Phoenix", "AZ", 33.45, -112.07, 4.0, 100),
            ("r2", "Taco Yard", "Restaurants, Mexican, Tacos", "low", "Phoenix", "AZ", 33.46, -112.08, 4.2, 80),
            ("r3", "Pasta Corner", "Restaurants, Italian, Pasta", "medium", "Scottsdale", "AZ", 33.49, -111.93, 4.1, 60),
            ("r4", "Sushi Dock", "Restaurants, Japanese, Sushi", "high", "Tempe", "AZ", 33.42, -111.94, 4.4, 40),
            ("r5", "Curry Leaf", "Restaurants, Indian, Vegetarian", "medium", "Tempe", "AZ", 33.41, -111.95, 4.3, 30),
            ("r6", "Bagel Bench", "Restaurants, Breakfast, Bagels", "low", "Phoenix", "AZ", 33.47, -112.06, 4.0, 20),
            ("r7", "Pho Studio", "Restaurants, Vietnamese, Soup", "medium", "Mesa", "AZ", 33.42, -111.83, 4.5, 25),
        ],
        columns=["business_id", "name", "categories", "price", "city", "state", "latitude", "longitude", "stars", "review_count"],
    )
    reviews = pd.DataFrame(
        [
            ("u1", "r1", 5, "2022-01-01"), ("u1", "r2", 5, "2022-01-02"), ("u1", "r3", 1, "2022-02-01"),
            ("u2", "r2", 5, "2022-01-03"), ("u2", "r3", 5, "2022-01-04"), ("u2", "r4", 5, "2022-03-01"),
            ("u3", "r1", 5, "2022-01-05"), ("u3", "r3", 5, "2022-01-06"), ("u3", "r5", 5, "2022-03-02"),
            ("u4", "r4", 5, "2022-01-07"), ("u4", "r5", 5, "2022-01-08"), ("u4", "r1", 5, "2022-03-03"),
        ],
        columns=["user_id", "business_id", "stars", "date"],
    )
    reviews["date"] = pd.to_datetime(reviews["date"])
    return reviews, restaurants
