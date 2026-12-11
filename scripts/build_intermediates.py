"""Build the shared intermediate tables from the raw data release.

Steps, in this order (each reads the files of the steps before it):

  token_resolution    which contract of every resolved market paid one dollar
  market_categories   category of every market (tags of the venue, keywords, classifier)
  market_features     end date, volume and resolution state of every market
  trade_features      one row per trade record of a resolved market, with the price of
                      the contract before the trade and 1 minute, 5 minutes, 1 hour and
                      1 day after it. By far the slowest step
  address_impact      per-taker sums for Politics, Sports and Crypto. Used for the groups
                      formed on accuracy over the sample (online appendix)

The trade table is built in 32 passes, one per bucket of contracts, so that a machine
with 16 GB of memory can run it. A pass that has finished is skipped on a later run, so
the build can be interrupted and resumed.

Run from the root of the repository:

    uv run python scripts/build_intermediates.py            # all steps
    uv run python scripts/build_intermediates.py --steps market_features,trade_features
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import duckdb  # noqa: E402

from src.common.paths import DATA_DIR  # noqa: E402
from src.intermediate.polymarket import (  # noqa: E402
    build_address_corrective_impact,
    build_market_categories,
    build_market_features,
    build_token_resolution,
    build_trade_features,
)

INTERMEDIATE = DATA_DIR / "intermediate"
BUCKETS_DIR = INTERMEDIATE / "trade_features_buckets"
TRADE_FEATURES = INTERMEDIATE / "trade_features.parquet"
TEMP_DIR = DATA_DIR / "tmp_duckdb"

NUM_BUCKETS = 32
BUCKET_MEMORY_GB = 9.0  # leaves room on a machine with 16 GB
BUCKET_THREADS = 1
ADDRESS_SETTINGS = {"memory_limit_gb": 8.0, "temp_dir": str(TEMP_DIR), "threads": 6}
CATEGORIES = ["Politics & Elections", "Sports", "Crypto & Web3"]


def trade_features(num_buckets: int = NUM_BUCKETS) -> Path:
    """Build the trade table bucket by bucket, then write the buckets into one file."""
    BUCKETS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    for idx in range(num_buckets):
        shard = BUCKETS_DIR / f"bucket_{idx:02d}_of_{num_buckets:02d}.parquet"
        if shard.exists() and shard.stat().st_size > 1024:
            print(f"  bucket {idx:02d}: present, skipped", flush=True)
            continue
        t0 = time.time()
        build_trade_features.build(
            out_path=shard,
            token_bucket=(idx, num_buckets),
            memory_limit_gb=BUCKET_MEMORY_GB,
            temp_dir=TEMP_DIR,
            threads=BUCKET_THREADS,
        )
        print(f"  bucket {idx:02d}: {(time.time() - t0) / 60:.1f} min", flush=True)
    glob = f"{BUCKETS_DIR}/bucket_*_of_{num_buckets:02d}.parquet"
    duckdb.connect().execute(
        f"COPY (SELECT * FROM read_parquet('{glob}')) TO '{TRADE_FEATURES}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    return TRADE_FEATURES


def address_impact() -> list[Path]:
    return [build_address_corrective_impact.build(restrict_to_category=c, **ADDRESS_SETTINGS) for c in CATEGORIES]


STEPS = {
    "token_resolution": build_token_resolution.build,
    "market_categories": build_market_categories.build,
    "market_features": build_market_features.build,
    "trade_features": trade_features,
    "address_impact": address_impact,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", default=",".join(STEPS), help="comma-separated subset, run in the order given")
    args = parser.parse_args()
    for name in [s.strip() for s in args.steps.split(",")]:
        if name not in STEPS:
            raise SystemExit(f"unknown step {name!r}. Choose from: {', '.join(STEPS)}")
        t0 = time.time()
        print(f"[{name}] started", flush=True)
        out = STEPS[name]()
        print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
