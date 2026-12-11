"""Build the end of every resolved market for the letter.

Output: ``DATA_DIR/intermediate/letter/market_ends.parquet``

Columns:
    market_id, category, event_id, volume
    end_block_thesis   end block of market_features (the doctoral thesis behind the paper uses it)
    end_block_utc      block at the scheduled end date read as UTC
    last_block         block of the last print of the market in the trade data
    t_end              the end the letter uses for the sample cut (see below)
    end_source         'scheduled' or 'last_print'
    t_public           block at which the outcome surely is public: the later of the
                       scheduled end and the last print. From here on the price is the
                       outcome
    t_known            t_public plus one day. A market enters the record of a wallet
                       only from this block on

The sample cut ``t_end`` and the block ``t_public`` treat a scheduled end that lies after
the end of the trade data differently. For the cut, the last print in the data stands in,
because the sample must end inside the data. For ``t_public`` the scheduled end is kept:
such a market may still be open when the data end, so its outcome must not replace the
price of a window that ends before the scheduled end. Some of these markets stopped
trading long before the data end and were most likely decided early. The rule treats them
like markets with a scheduled end inside the data: the outcome counts as public from the
scheduled end.

The block of a scheduled end beyond the block table is the last block of that table
(82,468,430, on 2 February 2026). This is a bound that the data justify: the market file
that marks these markets as resolved was collected one day later, so their outcomes were
public by then, whatever the scheduled end says.

Two rules differ from ``market_features.end_block``, which is kept as ``end_block_thesis``
for comparison:

1. The scheduled end date is read as UTC. ``market_features`` reads it in the local time
   zone of the machine that builds it, so its end blocks can sit one or two hours late.
2. Markets without a usable end date (none recorded, or one that lies after the end of
   the trade data although the market is resolved) have no end block in
   ``market_features``. Here the block of the market's last print stands in as the end.
"""

from __future__ import annotations

from src.letter.config import (
    BLOCKS_GLOB,
    DATA_END_BLOCK,
    LETTER_DIR,
    MARKET_CATEGORIES,
    MARKET_FEATURES,
    MARKET_TAGS,
    MARKETS_GLOB,
    ONE_DAY_BLOCKS,
    TRADE_FEATURES,
    connect,
)


def build() -> str:
    con = connect()
    out = LETTER_DIR / "market_ends.parquet"
    con.execute("SET TimeZone = 'UTC'")
    con.execute(
        f"""
        CREATE TEMP TABLE ends AS
        WITH m AS (
            SELECT id AS market_id, CAST(end_date AS TIMESTAMP) AS end_ts
            FROM '{MARKETS_GLOB}'
            WHERE end_date IS NOT NULL
        ),
        blocks AS (
            SELECT block_number, TRY_CAST(timestamp AS TIMESTAMP) AS ts
            FROM '{BLOCKS_GLOB}'
            WHERE timestamp IS NOT NULL
        )
        SELECT m.market_id, b.block_number AS end_block_utc
        FROM m ASOF LEFT JOIN blocks b ON b.ts <= m.end_ts
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE last_print AS
        SELECT market_id, MAX(block_number) AS last_block, MIN(block_number) AS first_block
        FROM read_parquet('{TRADE_FEATURES}')
        GROUP BY market_id
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE events AS
        SELECT market_id, MIN(event_id) AS event_id, COUNT(DISTINCT event_id) AS n_events
        FROM read_parquet('{MARKET_TAGS}')
        WHERE event_id IS NOT NULL
        GROUP BY market_id
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                mf.market_id,
                mc.category,
                COALESCE(ev.event_id, 'm' || mf.market_id) AS event_id,
                mf.volume,
                mf.end_block AS end_block_thesis,
                e.end_block_utc,
                lp.first_block,
                lp.last_block,
                CASE
                    WHEN e.end_block_utc IS NOT NULL AND e.end_block_utc <= {DATA_END_BLOCK} THEN e.end_block_utc
                    ELSE lp.last_block
                END AS t_end,
                CASE
                    WHEN e.end_block_utc IS NOT NULL AND e.end_block_utc <= {DATA_END_BLOCK} THEN 'scheduled'
                    ELSE 'last_print'
                END AS end_source,
                GREATEST(COALESCE(e.end_block_utc, lp.last_block), lp.last_block) AS t_public,
                GREATEST(COALESCE(e.end_block_utc, lp.last_block), lp.last_block) + {ONE_DAY_BLOCKS} AS t_known
            FROM read_parquet('{MARKET_FEATURES}') mf
            JOIN read_parquet('{MARKET_CATEGORIES}') mc USING (market_id)
            JOIN last_print lp USING (market_id)
            LEFT JOIN ends e USING (market_id)
            LEFT JOIN events ev USING (market_id)
            WHERE mf.is_resolved
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    return str(out)


if __name__ == "__main__":
    print(f"Wrote {build()}")
