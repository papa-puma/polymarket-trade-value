"""Build the trade panel of the letter for one category.

Stages (each writes a parquet under ``DATA_DIR/intermediate/letter``):

``extract``  raw_<key>.parquet
    Every row of trade_features.parquet that belongs to a resolved market of the
    category, with the columns the letter needs. One pass over the large file.

``sample``   sample_<key>.parquet
    The sample (fills between two different wallets, no exchange
    contract on either side, at least one day before the end of the market, market
    volume of at least 1,000 dollars, a previous print exists), with
    - the last print within one week and within one month after the fill, computed
      on all prints of the token, as trade_features.parquet does for the four
      shorter horizons,
    - the block of the next fill that the same wallet takes in the same market in a
      later block. Fills of one order share a block and are not follow-ups of each
      other.
    Also writes sample_counts_<key>.json: fills, dollars and markets before and after
    the cut of one day before the end.

``panel``    panel_<key>.parquet
    The sample with the record of the taker at the time of the fill (profit, volume
    and number of markets whose outcome was public at least one day before the fill)
    and the price at each horizon under the rule of the letter:

        p(h) = outcome            if the window reaches beyond the block at which the
                                  outcome surely is public (the later of the scheduled
                                  end and the last print of the market)
             = last print within  h of the fill, if there is one
             = fill price         otherwise (the last price stands)

    From these follow, per fill, the value at resolution ``s (y - p)``, the markout
    ``s (p(h) - p)`` and the remainder ``s (y - p(h))``.
"""

from __future__ import annotations

import json
import sys

from src.letter.config import (
    CATEGORIES,
    EXCHANGE_CONTRACTS_SQL,
    EXISTING_HORIZONS,
    HORIZON_BLOCKS,
    LETTER_DIR,
    MIN_MARKET_VOLUME_USD,
    NEW_HORIZONS,
    ONE_DAY_BLOCKS,
    TRADE_FEATURES,
    connect,
)

N_BUCKETS = 12
# Crypto holds many short-lived markets with dense trading, so its buckets must be smaller.
SAMPLE_BUCKETS = {"crypto": 48}


def extract(key: str) -> str:
    category = CATEGORIES[key]
    con = connect(memory_limit_gb=5.0, threads=4)
    me = LETTER_DIR / "market_ends.parquet"
    out = LETTER_DIR / f"raw_{key}.parquet"
    con.execute(
        f"""
        COPY (
            SELECT tf.block_number, tf.log_index, tf.token_id, tf.market_id, tf.maker, tf.taker,
                   tf.signed_size, tf.price, tf.p_pre,
                   tf.p_post_1m, tf.p_post_5m, tf.p_post_1h, tf.p_post_1d,
                   tf.outcome
            FROM read_parquet('{TRADE_FEATURES}') tf
            JOIN read_parquet('{me}') m ON tf.market_id = m.market_id AND m.category = '{category}'
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)
        """
    )
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out}')").fetchone()[0]
    print(f"{key}: {n:,} rows extracted", flush=True)
    return str(out)


def sample(key: str, n_buckets: int | None = None) -> str:
    n_buckets = n_buckets or SAMPLE_BUCKETS.get(key, N_BUCKETS)
    db = LETTER_DIR / f"_sample_{key}.duckdb"
    db.unlink(missing_ok=True)
    con = connect(memory_limit_gb=6.0, threads=3, database=db)
    me = LETTER_DIR / "market_ends.parquet"
    raw = LETTER_DIR / f"raw_{key}.parquet"
    out = LETTER_DIR / f"sample_{key}.parquet"
    # The window runs on one row per token and block (the last print of the block by log
    # index), so the last print of a window is unique. This also keeps the window small.
    new_cols = ",\n".join(
        f"""LAST_VALUE(last_price) OVER (
                PARTITION BY token_id ORDER BY block_number
                RANGE BETWEEN 1 FOLLOWING AND {HORIZON_BLOCKS[h]} FOLLOWING
            ) AS p_post_{h}"""
        for h in NEW_HORIZONS
    )
    new_names = ", ".join(f"w.p_post_{h}" for h in NEW_HORIZONS)
    is_fill = f"""(maker != taker
                   AND lower(taker) NOT IN ({EXCHANGE_CONTRACTS_SQL})
                   AND lower(maker) NOT IN ({EXCHANGE_CONTRACTS_SQL}))"""
    created = False
    for k in range(n_buckets):
        select = f"""
            WITH eligible AS (
                -- Markets that can hold a fill of the sample: enough volume and a first print
                -- at least one day before the end. Prints of other markets are never needed.
                SELECT market_id FROM read_parquet('{me}')
                WHERE (volume IS NULL OR volume >= {MIN_MARKET_VOLUME_USD})
                  AND first_block <= t_end - {ONE_DAY_BLOCKS}
            ),
            pr AS (
                SELECT *
                FROM read_parquet('{raw}')
                WHERE hash(market_id) % {n_buckets} = {k}
                  AND market_id IN (SELECT market_id FROM eligible)
            ),
            blk AS (
                SELECT token_id, block_number, arg_max(price, log_index) AS last_price
                FROM pr GROUP BY token_id, block_number
            ),
            blkw AS (
                SELECT token_id, block_number, {new_cols}
                FROM blk
            ),
            prints AS (
                SELECT pr.*, {new_names}
                FROM pr JOIN blkw w ON pr.token_id = w.token_id AND pr.block_number = w.block_number
            ),
            fills AS (
                SELECT *,
                       MIN(block_number) OVER (
                           PARTITION BY taker, market_id ORDER BY block_number
                           RANGE BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
                       ) AS next_own_block
                FROM prints
                WHERE {is_fill}
            )
            SELECT f.block_number, f.log_index, f.token_id, f.market_id, f.maker, f.taker,
                   f.signed_size, f.price, f.p_pre,
                   f.p_post_1m, f.p_post_5m, f.p_post_1h, f.p_post_1d, f.p_post_1w, f.p_post_1mo,
                   f.outcome, f.next_own_block
            FROM fills f JOIN read_parquet('{me}') m USING (market_id)
            WHERE f.p_pre IS NOT NULL
              AND f.block_number <= m.t_end - {ONE_DAY_BLOCKS}
              AND (m.volume IS NULL OR m.volume >= {MIN_MARKET_VOLUME_USD})
        """
        if not created:
            con.execute(f"CREATE TABLE s AS {select}")
            created = True
        else:
            con.execute(f"INSERT INTO s {select}")
        print(f"{key}: bucket {k + 1}/{n_buckets} done", flush=True)
    con.execute(f"COPY s TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)")
    n = con.execute("SELECT COUNT(*), COUNT(DISTINCT market_id), COUNT(DISTINCT taker) FROM s").fetchone()
    print(f"{key}: sample of {n[0]:,} fills in {n[1]:,} markets by {n[2]:,} takers", flush=True)
    con.close()
    db.unlink(missing_ok=True)
    sample_counts(key)
    return str(out)


def sample_counts(key: str) -> dict:
    """Fills and dollars before and after the cut of one day before the end of a market.

    "Before" counts every fill between two different wallets with a previous print, in the
    resolved markets of the category with enough volume, whenever it occurs.
    """
    con = connect(memory_limit_gb=4.0, threads=3)
    me = LETTER_DIR / "market_ends.parquet"
    raw = LETTER_DIR / f"raw_{key}.parquet"
    out = LETTER_DIR / f"sample_{key}.parquet"
    before = con.execute(
        f"""
        SELECT COUNT(*), SUM(abs(r.signed_size) * r.price), COUNT(DISTINCT r.market_id)
        FROM read_parquet('{raw}') r JOIN read_parquet('{me}') m USING (market_id)
        WHERE r.maker != r.taker
          AND lower(r.taker) NOT IN ({EXCHANGE_CONTRACTS_SQL})
          AND lower(r.maker) NOT IN ({EXCHANGE_CONTRACTS_SQL})
          AND r.p_pre IS NOT NULL
          AND (m.volume IS NULL OR m.volume >= {MIN_MARKET_VOLUME_USD})
        """
    ).fetchone()
    after = con.execute(
        f"SELECT COUNT(*), SUM(abs(signed_size) * price), COUNT(DISTINCT market_id) FROM read_parquet('{out}')"
    ).fetchone()
    counts = {
        "fills_before_end_cut": int(before[0]),
        "usd_before_end_cut": float(before[1]),
        "markets_before_end_cut": int(before[2]),
        "fills": int(after[0]),
        "usd": float(after[1]),
        "markets": int(after[2]),
    }
    (LETTER_DIR / f"sample_counts_{key}.json").write_text(json.dumps(counts, indent=1))
    con.close()
    return counts


def panel(key: str, n_buckets: int = 24) -> str:
    db = LETTER_DIR / f"_panel_{key}.duckdb"
    db.unlink(missing_ok=True)
    con = connect(memory_limit_gb=6.0, threads=3, database=db)
    me = LETTER_DIR / "market_ends.parquet"
    smp = LETTER_DIR / f"sample_{key}.parquet"
    rec = LETTER_DIR / "wallet_record.parquet"
    out = LETTER_DIR / f"panel_{key}.parquet"

    def p_h(h: str) -> str:
        n = HORIZON_BLOCKS[h]
        return f"""CASE WHEN s.block_number + {n} > m.t_public THEN CAST(s.outcome AS DOUBLE)
                        ELSE COALESCE(s.p_post_{h}, s.price) END AS p_{h}"""

    horizons = (*EXISTING_HORIZONS, *NEW_HORIZONS)
    p_cols = ",\n".join(p_h(h) for h in horizons)
    seen_cols = ",\n".join(
        f"(s.p_post_{h} IS NOT NULL OR s.block_number + {HORIZON_BLOCKS[h]} > m.t_public) AS seen_{h}" for h in horizons
    )
    created = False
    for k in range(n_buckets):
        select = f"""
            SELECT s.market_id, m.event_id, s.token_id, s.taker, s.maker, s.block_number, s.log_index,
                   s.signed_size AS s, s.price AS p, s.p_pre, CAST(s.outcome AS DOUBLE) AS y,
                   {p_cols},
                   {seen_cols},
                   s.next_own_block - s.block_number AS own_gap,
                   m.t_end, m.last_block, m.t_public, m.end_source,
                   COALESCE(r.cum_pnl, 0.0) AS rec_pnl,
                   COALESCE(r.cum_pnl_taker, 0.0) AS rec_pnl_taker,
                   COALESCE(r.cum_vol, 0.0) AS rec_vol,
                   COALESCE(r.cum_markets, 0) AS rec_markets
            FROM (SELECT * FROM read_parquet('{smp}') WHERE hash(taker) % {n_buckets} = {k}) s
            JOIN read_parquet('{me}') m USING (market_id)
            ASOF LEFT JOIN (SELECT * FROM read_parquet('{rec}') WHERE hash(wallet) % {n_buckets} = {k}) r
              ON s.taker = r.wallet AND s.block_number > r.t_known
        """
        if not created:
            con.execute(f"CREATE TABLE p AS {select}")
            created = True
        else:
            con.execute(f"INSERT INTO p {select}")
        print(f"{key}: record bucket {k + 1}/{n_buckets} done", flush=True)
    con.execute(f"COPY p TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)")
    n = con.execute("SELECT COUNT(*) FROM p").fetchone()[0]
    print(f"{key}: panel of {n:,} fills written", flush=True)
    con.close()
    db.unlink(missing_ok=True)
    return str(out)


if __name__ == "__main__":
    stage, keys = sys.argv[1], sys.argv[2:]
    for key_ in keys or list(CATEGORIES):
        if stage in ("extract", "all"):
            extract(key_)
        if stage in ("sample", "all"):
            sample(key_)
        if stage in ("panel", "all"):
            panel(key_)
