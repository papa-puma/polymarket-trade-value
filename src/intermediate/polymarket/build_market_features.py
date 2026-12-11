"""Build a consolidated per-market feature table for Polymarket.

Output: ``DATA_DIR/intermediate/market_features.parquet``

Schema:
    market_id              VARCHAR
    condition_id           VARCHAR  (NULL if missing in source)
    end_date               TIMESTAMP (NULL if missing in source)
    created_at             TIMESTAMP (NULL if missing in source)
    volume                 DOUBLE
    liquidity              DOUBLE   (NULL if missing in source)
    closed                 BOOLEAN
    active                 BOOLEAN
    is_resolved            BOOLEAN  derived from outcome_prices
    winning_outcome_index  INTEGER  (NULL if not resolved)
    category               VARCHAR  (joined from market_categories)
    start_block            INTEGER  Polygon block at created_at (NULL if blocks
                                    coverage missing or created_at unavailable)
    end_block              INTEGER  Polygon block at end_date (NULL if blocks
                                    coverage missing or end_date unavailable)

Consumes:
    DATA_DIR/polymarket/markets/*.parquet            raw markets (Gamma API)
    DATA_DIR/intermediate/market_categories.parquet  category lookup (optional)
    DATA_DIR/polymarket/blocks/*.parquet             block -> timestamp lookup
                                                     (optional; required for
                                                     start_block / end_block)

Run after ``build_market_categories``.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from src.common.microstructure import parse_resolved_outcome
from src.common.paths import DATA_DIR


def build(
    markets_dir: Path | str | None = None,
    categories_path: Path | str | None = None,
    blocks_dir: Path | str | None = None,
    out_path: Path | str | None = None,
) -> Path:
    """Read markets parquet + categories + blocks, write the feature table.

    ``start_block`` and ``end_block`` are computed via an ASOF LEFT JOIN
    of ``markets`` to ``blocks`` on ``b.timestamp <= m.{created_at,
    end_date}``: DuckDB returns the row of ``blocks`` with the maximum
    timestamp not exceeding the market's wall-clock anchor, i.e. the
    most recent block as of that anchor. Markets whose anchors fall
    outside the blocks coverage end up NULL (LEFT JOIN behaviour).

    Args:
        markets_dir: Directory containing ``markets_*.parquet``.
        categories_path: Path to ``market_categories.parquet``. If absent, the
            ``category`` column will be filled with ``"Other"``.
        blocks_dir: Directory containing ``blocks_*.parquet``. If absent or
            empty, ``start_block`` / ``end_block`` are written as NULL and
            downstream pathology filters that rely on them are no-ops.
        out_path: Destination parquet path.

    Returns:
        Path to the written parquet file.
    """
    markets_dir = Path(markets_dir or DATA_DIR / "polymarket" / "markets")
    categories_path = Path(categories_path or DATA_DIR / "intermediate" / "market_categories.parquet")
    blocks_dir = Path(blocks_dir or DATA_DIR / "polymarket" / "blocks")
    out_path = Path(out_path or DATA_DIR / "intermediate" / "market_features.parquet")

    con = duckdb.connect()

    # Tolerate fixtures missing optional schema fields.
    available = con.execute(f"SELECT * FROM '{markets_dir}/*.parquet' LIMIT 0").df().columns.tolist()

    def col_or_null(name: str, sql_type: str) -> str:
        return name if name in available else f"CAST(NULL AS {sql_type})"

    select_sql = f"""
        SELECT
            id                                                       AS market_id,
            {col_or_null("condition_id", "VARCHAR")}                 AS condition_id,
            TRY_CAST({col_or_null("end_date", "VARCHAR")} AS TIMESTAMP)   AS end_date,
            TRY_CAST({col_or_null("created_at", "VARCHAR")} AS TIMESTAMP) AS created_at,
            CAST({col_or_null("volume", "DOUBLE")} AS DOUBLE)        AS volume,
            CAST({col_or_null("liquidity", "DOUBLE")} AS DOUBLE)     AS liquidity,
            CAST(closed AS BOOLEAN)                                  AS closed,
            CAST(active AS BOOLEAN)                                  AS active,
            outcome_prices                                           AS outcome_prices_raw
        FROM '{markets_dir}/*.parquet'
    """

    df = con.execute(select_sql).df()

    # Resolution flags via the shared Python helper (avoids fragile JSON-in-SQL).
    resolved_idx = df["outcome_prices_raw"].apply(parse_resolved_outcome)
    df["is_resolved"] = resolved_idx.notna()
    df["winning_outcome_index"] = resolved_idx.astype("Int64")
    df = df.drop(columns=["outcome_prices_raw"])

    # Join the category lookup if present; otherwise default to "Other".
    if categories_path.exists():
        cats = pd.read_parquet(categories_path)[["market_id", "category"]]
        df = df.merge(cats, on="market_id", how="left")
        df["category"] = df["category"].fillna("Other")
    else:
        df["category"] = "Other"

    # ASOF JOIN markets -> blocks to populate start_block / end_block.
    df["start_block"] = pd.NA
    df["end_block"] = pd.NA
    blocks_glob = f"{blocks_dir}/*.parquet"
    blocks_count = 0
    if blocks_dir.exists():
        try:
            blocks_count = con.execute(f"SELECT COUNT(*) FROM '{blocks_glob}'").fetchone()[0]
        except duckdb.IOException:
            blocks_count = 0
    if blocks_count > 0:
        # Register the marketsdf so DuckDB can ASOF-join it to the blocks
        # parquet. ASOF returns the row of `b` with the maximum
        # `b.timestamp` that is <= the market's anchor.
        con.register("markets_df", df[["market_id", "created_at", "end_date"]])
        joined = con.execute(
            f"""
            WITH blocks AS (
                SELECT
                    block_number,
                    TRY_CAST(timestamp AS TIMESTAMP) AS ts
                FROM '{blocks_glob}'
                WHERE timestamp IS NOT NULL
            ),
            start_blocks AS (
                SELECT m.market_id, b.block_number AS start_block
                FROM markets_df m
                ASOF LEFT JOIN blocks b
                  ON b.ts <= m.created_at
            ),
            end_blocks AS (
                SELECT m.market_id, b.block_number AS end_block
                FROM markets_df m
                ASOF LEFT JOIN blocks b
                  ON b.ts <= m.end_date
            )
            SELECT
                s.market_id,
                s.start_block,
                e.end_block
            FROM start_blocks s
            INNER JOIN end_blocks e USING (market_id)
            """
        ).df()
        con.unregister("markets_df")
        df = df.drop(columns=["start_block", "end_block"]).merge(joined, on="market_id", how="left")

    # Promote nullable integer dtype so start_block / end_block survive the
    # parquet round-trip without coercing NULLs to NaN-floats.
    df["start_block"] = df["start_block"].astype("Int64")
    df["end_block"] = df["end_block"].astype("Int64")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path}")
