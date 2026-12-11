"""Build the record of every wallet: realized profit by market, both sides of the book.

Outputs (``DATA_DIR/intermediate/letter``):
    wallet_market_pnl.parquet   one row per (wallet, market)
        pnl_taker, pnl_maker    profit at resolution on fills the wallet took / supplied
        vol_taker, vol_maker    dollars traded on each side
        n_taker, n_maker        number of fills on each side
    wallet_record.parquet       one row per (wallet, t_known): running totals over all
        markets whose outcome was public at or before that block
        cum_pnl, cum_vol, cum_markets

Profit of a fill for the taker is ``signed_size * (outcome - price)``. The maker holds the
opposite position at the same price. Rows in which an exchange contract appears are
duplicates of the fills they summarize and are left out, as are fills of a wallet with
itself. All categories enter, because the record of a wallet is what anyone can compute
from the public ledger at the time of a trade.
"""

from __future__ import annotations

import sys

from src.letter.config import EXCHANGE_CONTRACTS_SQL, LETTER_DIR, TRADE_FEATURES, connect

N_PARTITIONS = 8


def build_pnl() -> str:
    con = connect(memory_limit_gb=6.0, threads=4, database=LETTER_DIR / "_wallet_pnl.duckdb")
    me = LETTER_DIR / "market_ends.parquet"
    con.execute("DROP TABLE IF EXISTS pnl")
    con.execute(
        """
        CREATE TABLE pnl (
            wallet VARCHAR, market_id VARCHAR,
            pnl_taker DOUBLE, pnl_maker DOUBLE, vol_taker DOUBLE, vol_maker DOUBLE,
            n_taker BIGINT, n_maker BIGINT
        )
        """
    )
    base_where = f"""
        tf.maker != tf.taker
        AND lower(tf.taker) NOT IN ({EXCHANGE_CONTRACTS_SQL})
        AND lower(tf.maker) NOT IN ({EXCHANGE_CONTRACTS_SQL})
        AND tf.price > 0 AND tf.price < 1
    """
    for k in range(N_PARTITIONS):
        con.execute(
            f"""
            INSERT INTO pnl
            SELECT wallet, market_id,
                   SUM(pnl) FILTER (WHERE is_taker)  AS pnl_taker,
                   SUM(pnl) FILTER (WHERE NOT is_taker) AS pnl_maker,
                   SUM(vol) FILTER (WHERE is_taker)  AS vol_taker,
                   SUM(vol) FILTER (WHERE NOT is_taker) AS vol_maker,
                   COUNT(*) FILTER (WHERE is_taker)  AS n_taker,
                   COUNT(*) FILTER (WHERE NOT is_taker) AS n_maker
            FROM (
                SELECT tf.taker AS wallet, tf.market_id,
                       tf.signed_size * (tf.outcome - tf.price) AS pnl,
                       abs(tf.signed_size) * tf.price AS vol, TRUE AS is_taker
                FROM read_parquet('{TRADE_FEATURES}') tf
                WHERE {base_where} AND hash(tf.taker) % {N_PARTITIONS} = {k}
                UNION ALL
                SELECT tf.maker AS wallet, tf.market_id,
                       -tf.signed_size * (tf.outcome - tf.price) AS pnl,
                       abs(tf.signed_size) * tf.price AS vol, FALSE AS is_taker
                FROM read_parquet('{TRADE_FEATURES}') tf
                WHERE {base_where} AND hash(tf.maker) % {N_PARTITIONS} = {k}
            )
            GROUP BY wallet, market_id
            """
        )
        print(f"partition {k + 1}/{N_PARTITIONS} done", flush=True)
    out = LETTER_DIR / "wallet_market_pnl.parquet"
    con.execute(
        f"""
        COPY (
            SELECT p.wallet, p.market_id,
                   COALESCE(p.pnl_taker, 0) AS pnl_taker, COALESCE(p.pnl_maker, 0) AS pnl_maker,
                   COALESCE(p.vol_taker, 0) AS vol_taker, COALESCE(p.vol_maker, 0) AS vol_maker,
                   p.n_taker, p.n_maker
            FROM pnl p JOIN read_parquet('{me}') m USING (market_id)
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.close()
    (LETTER_DIR / "_wallet_pnl.duckdb").unlink(missing_ok=True)
    return str(out)


def build_record(n_partitions: int = 16) -> str:
    db = LETTER_DIR / "_wallet_record.duckdb"
    db.unlink(missing_ok=True)
    con = connect(memory_limit_gb=6.0, threads=3, database=db)
    me = LETTER_DIR / "market_ends.parquet"
    pnl = LETTER_DIR / "wallet_market_pnl.parquet"
    out = LETTER_DIR / "wallet_record.parquet"
    created = False
    for k in range(n_partitions):
        select = f"""
            WITH per AS (
                SELECT p.wallet, m.t_known,
                       SUM(p.pnl_taker + p.pnl_maker) AS pnl,
                       SUM(p.pnl_taker) AS pnl_taker,
                       SUM(p.vol_taker + p.vol_maker) AS vol,
                       COUNT(*) AS n_markets
                FROM read_parquet('{pnl}') p JOIN read_parquet('{me}') m USING (market_id)
                WHERE hash(p.wallet) % {n_partitions} = {k}
                GROUP BY p.wallet, m.t_known
            )
            SELECT wallet, t_known,
                   SUM(pnl) OVER w AS cum_pnl,
                   SUM(pnl_taker) OVER w AS cum_pnl_taker,
                   SUM(vol) OVER w AS cum_vol,
                   SUM(n_markets) OVER w AS cum_markets
            FROM per
            WINDOW w AS (PARTITION BY wallet ORDER BY t_known ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        """
        if not created:
            con.execute(f"CREATE TABLE rec AS {select}")
            created = True
        else:
            con.execute(f"INSERT INTO rec {select}")
        print(f"record partition {k + 1}/{n_partitions} done", flush=True)
    con.execute(f"COPY rec TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.close()
    db.unlink(missing_ok=True)
    return str(out)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("pnl", "all"):
        print(f"Wrote {build_pnl()}", flush=True)
    if step in ("record", "all"):
        print(f"Wrote {build_record()}", flush=True)
