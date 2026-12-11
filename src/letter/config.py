"""Shared settings for the letter (Finance Research Letters version of the paper).

The letter splits the value of a trade at resolution into the part that the
price delivers within a fixed time after the trade (the markout) and the part
that arrives later (the remainder). Everything the letter builds lives under
``DATA_DIR/intermediate/letter`` and ``output/letter``. The shared intermediates
under ``DATA_DIR/intermediate`` are read and never rewritten.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.common.microstructure import POLYMARKET_EXCHANGE_CONTRACTS
from src.common.paths import DATA_DIR

INTERMEDIATE = DATA_DIR / "intermediate"
LETTER_DIR = INTERMEDIATE / "letter"
OUTPUT_DIR = DATA_DIR.parent / "output" / "letter"
PAPER_DIR = DATA_DIR.parent / "research" / "letter"
TMP_DIR = DATA_DIR / "tmp_duckdb" / "letter"

TRADE_FEATURES = INTERMEDIATE / "trade_features.parquet"
MARKET_FEATURES = INTERMEDIATE / "market_features.parquet"
MARKET_CATEGORIES = INTERMEDIATE / "market_categories.parquet"
MARKET_TAGS = INTERMEDIATE / "market_tags.parquet"
MARKETS_GLOB = DATA_DIR / "polymarket" / "markets" / "*.parquet"
BLOCKS_GLOB = DATA_DIR / "polymarket" / "blocks" / "*.parquet"

# Polygon produces a block about every two seconds. Horizons are counted in blocks,
# as in the columns of trade_features.parquet.
ONE_DAY_BLOCKS = 43_200
HORIZON_BLOCKS: dict[str, int] = {
    "1m": 30,
    "5m": 150,
    "1h": 1_800,
    "1d": ONE_DAY_BLOCKS,
    "1w": 7 * ONE_DAY_BLOCKS,
    "1mo": 30 * ONE_DAY_BLOCKS,
}
HORIZON_LABELS: dict[str, str] = {
    "1m": "1 minute",
    "5m": "5 minutes",
    "1h": "1 hour",
    "1d": "1 day",
    "1w": "1 week",
    "1mo": "1 month",
}
# Horizons whose post-trade price already sits in trade_features.parquet.
EXISTING_HORIZONS = ("1m", "5m", "1h", "1d")
NEW_HORIZONS = ("1w", "1mo")

# Last block of the trade data (release of Becker, 25 January 2026).
DATA_END_BLOCK = 82_120_997

MIN_MARKET_VOLUME_USD = 1_000.0

CATEGORIES: dict[str, str] = {
    "politics": "Politics & Elections",
    "sports": "Sports",
    "crypto": "Crypto & Web3",
}

EXCHANGE_CONTRACTS_SQL = ", ".join(f"'{a}'" for a in sorted(POLYMARKET_EXCHANGE_CONTRACTS))


def connect(
    memory_limit_gb: float = 6.0, threads: int = 4, database: Path | str | None = None
) -> duckdb.DuckDBPyConnection:
    """Open DuckDB with a memory cap and a spill directory on disk."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    LETTER_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(database)) if database is not None else duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit_gb}GB'")
    con.execute(f"SET threads = {int(threads)}")
    con.execute(f"SET temp_directory = '{TMP_DIR}'")
    con.execute("SET preserve_insertion_order = false")
    return con
