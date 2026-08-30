from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from restaurant_recommender.pipeline import run_training_evaluation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/yelp"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--max-reviews", type=int, default=None)
    parser.add_argument("--min-user-interactions", type=int, default=2)
    parser.add_argument("--min-item-interactions", type=int, default=1)
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--hybrid-alpha", type=float, default=0.65)
    parser.add_argument("--warm-test-fraction", type=float, default=0.2)
    parser.add_argument("--cold-item-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    results = run_training_evaluation(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        max_reviews=args.max_reviews,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
        factors=args.factors,
        iterations=args.iterations,
        hybrid_alpha=args.hybrid_alpha,
        warm_test_fraction=args.warm_test_fraction,
        cold_item_fraction=args.cold_item_fraction,
        split_seed=args.split_seed,
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
