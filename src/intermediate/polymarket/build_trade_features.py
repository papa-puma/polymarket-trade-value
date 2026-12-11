"""Build the per-trade feature table for resolved Polymarket markets.

Output: ``DATA_DIR/intermediate/trade_features.parquet``

Each row is one CTF Exchange trade in a resolved market, enriched with
the pre-trade price, post-trade prices at four horizons, the realised
outcome, and the corrective-impact statistic at each horizon. The
trade-level impact regressions and the address-level aggregations both
consume this parquet.

Schema:
    transaction_hash, log_index, block_number  -- primary key
    token_id, maker, taker
    signed_size      -- taker-side signed token size (positive = buy)
    price            -- outcome-token price at trade in [0, 1]
    p_pre            -- previous trade's price for this token; NULL when
                       no prior trade exists, so ci_h on each token's
                       earliest trade is NULL and excluded from means.
    p_post_1m, p_post_5m, p_post_1h, p_post_1d
                     -- last-trade price within N blocks after this trade,
                       NULL if no trade in window
    outcome          -- realised binary resolution (0 or 1)
    condition_id, market_id
    ci_1m, ci_5m, ci_1h, ci_1d
                     -- s * |p_post - p_pre| * sgn(outcome - p_pre)
    ci_eom           -- s * (outcome - p_pre); equivalent to the long-run
                       limit of CI

Block-based horizons (Polygon ~2 sec/block):
    1m  ->     30 blocks
    5m  ->    150 blocks
    1h  ->  1,800 blocks
    1d  -> 43,200 blocks

Block-based horizons keep the build deterministic without a per-block
timestamp join; analyses that need wall-clock TTR can attach end_date from
``market_features.parquet`` and convert downstream.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.common.microstructure import (
    signed_taker_size_sql,
    traded_token_id_sql,
    yes_token_price_cents_sql,
)
from src.common.paths import DATA_DIR

HORIZON_BLOCKS: dict[str, int] = {
    "1m": 30,
    "5m": 150,
    "1h": 1_800,
    "1d": 43_200,
}


def build(
    trades_dir: Path | str | None = None,
    token_resolution_path: Path | str | None = None,
    out_path: Path | str | None = None,
    market_ids: list[str] | None = None,
    token_bucket: tuple[int, int] | None = None,
    memory_limit_gb: float | None = None,
    temp_dir: Path | str | None = None,
    threads: int | None = None,
    enable_progress_bar: bool = False,
) -> Path:
    """Compute per-trade features and write the parquet.

    Args:
        trades_dir: Directory containing CTF Exchange ``trades_*.parquet``.
        token_resolution_path: Path to ``token_resolution.parquet`` produced
            by ``build_token_resolution``.
        out_path: Destination parquet path.
        market_ids: Optional list of market ids to subset. When provided,
            only trades matching these markets are processed -- useful for
            iterative development on a small sample of the 1.22 B-row dump.
        token_bucket: Optional ``(bucket_idx, num_buckets)`` filter on
            ``hash(token_id) % num_buckets``. When provided, only trades
            for tokens in that bucket are processed. Lets memory-bound
            machines split the build into N passes (one per bucket) over
            the same trade dump; the union of all buckets covers every
            resolved token exactly once. Mutually compatible with
            ``market_ids``. The hash partitioning is deterministic, so
            re-running a given bucket produces a byte-equivalent result
            (modulo row order).
        memory_limit_gb: Optional cap on DuckDB's resident-memory budget;
            DuckDB spills window-function intermediates to disk past this
            point rather than OOMing. On constrained machines (12-16 GB
            RAM) set ~60% of physical RAM, e.g. ``memory_limit_gb=8``.
        temp_dir: Optional directory for DuckDB spill files. Defaults to
            the OS temp dir; point at an SSD path with several tens of GB
            of free space when ``memory_limit_gb`` forces spilling.
        threads: Optional cap on DuckDB's parallelism. Window functions
            run one partition per thread; on memory-constrained machines
            set ``threads=1`` so only one large token's window is in
            memory at a time.

    Returns:
        Path to the written parquet file.
    """
    trades_dir = Path(trades_dir or DATA_DIR / "polymarket" / "trades")
    token_resolution_path = Path(token_resolution_path or DATA_DIR / "intermediate" / "token_resolution.parquet")
    out_path = Path(out_path or DATA_DIR / "intermediate" / "trade_features.parquet")

    if not token_resolution_path.exists():
        raise FileNotFoundError(
            f"token_resolution.parquet not found at {token_resolution_path}. Run build_token_resolution first."
        )

    con = duckdb.connect()
    if memory_limit_gb is not None:
        con.execute(f"SET memory_limit = '{memory_limit_gb}GB'")
    if temp_dir is not None:
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{temp_dir}'")
    if threads is not None:
        con.execute(f"SET threads = {int(threads)}")
    if enable_progress_bar:
        con.execute("PRAGMA enable_progress_bar")
        con.execute("PRAGMA progress_bar_time = 5000")  # update every 5s

    # Optional market subset: register a single-column filter table so the
    # resolution INNER JOIN narrows the trade set before any window work.
    market_filter_join = ""
    if market_ids is not None:
        con.execute("CREATE TEMP TABLE market_filter (market_id VARCHAR)")
        con.executemany("INSERT INTO market_filter VALUES (?)", [(m,) for m in market_ids])
        market_filter_join = "INNER JOIN market_filter mf ON tr.market_id = mf.market_id"

    # Optional token-hash bucket filter: lets memory-bound machines split a
    # full-dataset run into N passes, each window-functioning only 1/N of
    # the resolved tokens. DuckDB's hash() on VARCHAR returns UBIGINT, so
    # the modulo is always non-negative.
    token_bucket_filter = ""
    if token_bucket is not None:
        bucket_idx, num_buckets = token_bucket
        if not isinstance(bucket_idx, int) or not isinstance(num_buckets, int):
            raise TypeError(
                f"token_bucket must be (int, int), got ({type(bucket_idx).__name__}, {type(num_buckets).__name__})"
            )
        if num_buckets < 1:
            raise ValueError(f"num_buckets must be >= 1, got {num_buckets}")
        if not (0 <= bucket_idx < num_buckets):
            raise ValueError(f"bucket_idx must be in [0, {num_buckets}), got {bucket_idx}")
        token_bucket_filter = f"AND hash(tt.token_id) % {num_buckets} = {bucket_idx}"

    # Build the four post-horizon columns. RANGE BETWEEN N FOLLOWING returns
    # the last trade for the same token whose block_number falls within the
    # window; NULL if no trade lies in the window.
    post_select_clauses = ",\n            ".join(
        f"""LAST_VALUE(price) OVER (
                PARTITION BY token_id ORDER BY block_number
                RANGE BETWEEN 1 FOLLOWING AND {n} FOLLOWING
            ) AS p_post_{label}"""
        for label, n in HORIZON_BLOCKS.items()
    )

    # Corrective impact at each non-EOM horizon. NULL p_post propagates to
    # NULL CI -- consumers can drop or impute as needed.
    direction_sql = (
        "CASE WHEN CAST(outcome AS DOUBLE) > p_pre THEN 1.0 WHEN CAST(outcome AS DOUBLE) < p_pre THEN -1.0 ELSE 0.0 END"
    )
    ci_clauses = ",\n            ".join(
        f"signed_size * abs(p_post_{label} - p_pre) * {direction_sql} AS ci_{label}" for label in HORIZON_BLOCKS
    )

    sql = f"""
        WITH trades_typed AS (
            SELECT
                t.transaction_hash,
                t.log_index,
                t.block_number,
                {traded_token_id_sql("t.")} AS token_id,
                {signed_taker_size_sql("t.")} AS signed_size,
                {yes_token_price_cents_sql("t.")} / 100.0 AS price,
                t.maker,
                t.taker
            FROM '{trades_dir}/*.parquet' t
            WHERE t.taker_amount > 0 AND t.maker_amount > 0
        ),
        trades_resolved AS (
            SELECT
                tt.transaction_hash,
                tt.log_index,
                tt.block_number,
                tt.token_id,
                tt.maker,
                tt.taker,
                tt.signed_size,
                tt.price,
                CAST(tr.won AS INTEGER) AS outcome,
                tr.condition_id,
                tr.market_id
            FROM trades_typed tt
            INNER JOIN read_parquet('{token_resolution_path}') tr
                ON tt.token_id = tr.token_id
                {token_bucket_filter}
            {market_filter_join}
        ),
        with_horizons AS (
            SELECT
                *,
                LAG(price) OVER (
                    PARTITION BY token_id
                    ORDER BY block_number, log_index
                ) AS p_pre,
                {post_select_clauses}
            FROM trades_resolved
        )
        SELECT
            transaction_hash, log_index, block_number,
            token_id, maker, taker,
            signed_size, price,
            p_pre,
            p_post_1m, p_post_5m, p_post_1h, p_post_1d,
            outcome, condition_id, market_id,
            {ci_clauses},
            -- EOM CI: signed_size * (outcome - p_pre). Since outcome is in
            -- {{0, 1}} and p_pre in (0, 1), this equals
            -- signed_size * |outcome - p_pre| * sgn(outcome - p_pre).
            signed_size * (CAST(outcome AS DOUBLE) - p_pre) AS ci_eom
        FROM with_horizons
    """

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Stream the result straight to parquet via DuckDB's COPY -- avoids
    # materialising the full DataFrame in Python memory, which on large
    # batches will OOM long before the SQL itself does.
    con.execute(
        f"""
        COPY (
            {sql}
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    return out_path


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path}")
