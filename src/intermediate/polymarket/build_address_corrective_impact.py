"""Aggregate per-trade corrective impact to per-address statistics.

Output: ``DATA_DIR/intermediate/address_corrective_impact.parquet``

Per Polymarket address (taker side), this builder sums the trade-level
corrective impact statistics across every trade that survives the main
sample filters: short-TTR markets out, post-resolution trades out,
sub-$1k-volume markets out, self-trades out. The output is the basis of
the address-level statistics.

Output schema:
    taker                VARCHAR  Polymarket address (lowercase hex)
    n_trades             INTEGER  trades this address took
    total_volume_usd     DOUBLE   sum of |signed_size| * price across trades
    sum_ci_1m, ..., sum_ci_eom    sum of corrective impact at each horizon
    n_ci_1m, ..., n_ci_eom        non-NULL trade count at each horizon
    sum_abs_ci_eom       DOUBLE   sum of |ci_eom| (concentration denominator)
    n_correct            INTEGER  trades with ci_eom > 0 (price moved toward outcome)
    n_incorrect          INTEGER  trades with ci_eom < 0
    sum_rci_1m, ..., sum_rci_1d   realized corrective impact
                                  (markout s*(p_post(h)-p_pre), price-stands
                                  convention); the convergence residual is
                                  derivable as sum_ci_eom - sum_rci_h
    sum_abs_rci_1m, ..., sum_abs_rci_1d  sum of |rci_h|

Default filtering policy
(``exclude_short_ttr_below_blocks=43_200``, ``exclude_post_resolution=True``,
``min_market_volume_usd=1_000.0``, ``exclude_self_trades=True``,
``exclude_airdrop=False``). Each is a kwarg so the same builder can
produce robustness variants.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.common.microstructure import (
    exchange_contract_exclusion_sql,
    realized_corrective_impact_sql,
)
from src.common.paths import DATA_DIR

_ONE_DAY_BLOCKS = 43_200
_RCI_HORIZONS = ("1m", "5m", "1h", "1d")


def build(
    trade_features_path: Path | str | None = None,
    market_features_path: Path | str | None = None,
    market_categories_path: Path | str | None = None,
    out_path: Path | str | None = None,
    exclude_short_ttr_below_blocks: int | None = _ONE_DAY_BLOCKS,
    exclude_post_resolution: bool = True,
    min_market_volume_usd: float | None = 1_000.0,
    exclude_self_trades: bool = True,
    exclude_exchange_contracts: bool = True,
    restrict_to_category: str | None = None,
    min_end_block: int | None = None,
    max_end_block: int | None = None,
    memory_limit_gb: float | None = None,
    temp_dir: Path | str | None = None,
    threads: int | None = None,
) -> Path:
    """Aggregate per-trade ``ci_*`` to per-taker totals; write parquet.

    Args:
        trade_features_path: ``trade_features.parquet`` location.
            Defaults to ``DATA_DIR/intermediate/trade_features.parquet``.
        market_features_path: ``market_features.parquet`` location;
            needed for the TTR / post-resolution / min-volume filters.
        out_path: Destination parquet.
        exclude_short_ttr_below_blocks: drop trades from markets whose
            time-to-resolution at trade time is below this many blocks.
            ``None`` disables the filter.
        exclude_post_resolution: drop trades whose forward window would
            overlap the post-resolution pinned-price regime.
        min_market_volume_usd: drop trades from markets below this
            cumulative volume floor. ``None`` disables.
        exclude_self_trades: drop trades where ``maker == taker``.
        memory_limit_gb / temp_dir / threads: optional DuckDB tuning.

    Returns:
        Path to the written parquet file.
    """
    trade_features_path = Path(trade_features_path or DATA_DIR / "intermediate" / "trade_features.parquet")
    market_features_path = Path(market_features_path or DATA_DIR / "intermediate" / "market_features.parquet")
    market_categories_path = Path(market_categories_path or DATA_DIR / "intermediate" / "market_categories.parquet")
    if out_path is None:
        if restrict_to_category is not None:
            slug = restrict_to_category.lower().replace(" & ", "_").replace(" ", "_").replace("&", "_")
            out_path = DATA_DIR / "intermediate" / f"address_corrective_impact_{slug}.parquet"
        else:
            out_path = DATA_DIR / "intermediate" / "address_corrective_impact.parquet"
    out_path = Path(out_path)

    if not trade_features_path.exists():
        raise FileNotFoundError(
            f"trade_features.parquet not found at {trade_features_path}. "
            "Run `python -m src.intermediate.polymarket.build_trade_features` first."
        )

    con = duckdb.connect()
    if memory_limit_gb is not None:
        con.execute(f"SET memory_limit = '{memory_limit_gb}GB'")
    if temp_dir is not None:
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{temp_dir}'")
    if threads is not None:
        con.execute(f"SET threads = {int(threads)}")

    # Detect market_features schema so we degrade gracefully when the
    # parquet was built before start_block / end_block / volume landed.
    mf_columns: set[str] = set()
    if market_features_path.exists():
        mf_columns = set(con.execute(f"SELECT * FROM read_parquet('{market_features_path}') LIMIT 0").df().columns)
    has_end_block = "end_block" in mf_columns
    has_volume = "volume" in mf_columns
    wants_features_join = (
        (exclude_short_ttr_below_blocks is not None and has_end_block)
        or (exclude_post_resolution and has_end_block)
        or (min_market_volume_usd is not None and has_volume)
        or ((min_end_block is not None or max_end_block is not None) and has_end_block)
    )
    if (min_end_block is not None or max_end_block is not None) and not has_end_block:
        raise RuntimeError(
            f"market_features.parquet at {market_features_path} lacks end_block; "
            "required when a resolution window is set."
        )
    if wants_features_join:
        mf_join = f"LEFT JOIN read_parquet('{market_features_path}') mf ON tf.market_id = mf.market_id"
    else:
        mf_join = ""

    where: list[str] = []
    if exclude_self_trades:
        where.append("tf.maker != tf.taker")
    if exclude_exchange_contracts:
        where.append(exchange_contract_exclusion_sql("tf.taker"))
        where.append(exchange_contract_exclusion_sql("tf.maker"))
    if wants_features_join:
        if exclude_post_resolution and has_end_block:
            where.append(f"(mf.end_block IS NULL OR tf.block_number <= mf.end_block - {_ONE_DAY_BLOCKS})")
        if exclude_short_ttr_below_blocks is not None and has_end_block:
            where.append(
                f"(mf.end_block IS NULL OR (mf.end_block - tf.block_number) >= {int(exclude_short_ttr_below_blocks)})"
            )
        if min_market_volume_usd is not None and has_volume:
            where.append(f"(mf.volume IS NULL OR mf.volume >= {float(min_market_volume_usd)})")
    # Optional market-resolution window (split-sample panels).
    # Splitting on end_block keeps each market's outcome in exactly one
    # window, so window-2 evaluation is outcome-disjoint from window-1
    # classification.
    if min_end_block is not None:
        where.append(f"mf.end_block >= {int(min_end_block)}")
    if max_end_block is not None:
        where.append(f"mf.end_block <= {int(max_end_block)}")
    # ci_eom is NULL on each token's first trade (canonical p_pre); drop
    # those rows so they don't inflate n_trades without contributing
    # corrective impact.
    where.append("tf.ci_eom IS NOT NULL")
    where_sql = " AND ".join(where)

    mc_join = ""
    if restrict_to_category is not None:
        if not market_categories_path.exists():
            raise FileNotFoundError(
                f"market_categories.parquet not found at {market_categories_path}; "
                "required when restrict_to_category is set."
            )
        mc_join = f"INNER JOIN read_parquet('{market_categories_path}') mc ON tf.market_id = mc.market_id"
        where.append(f"mc.category = '{restrict_to_category}'")
        where_sql = " AND ".join(where)

    rci_select = ",\n                ".join(
        f"{realized_corrective_impact_sql('tf.', h)} AS rci_{h}" for h in _RCI_HORIZONS
    )
    rci_agg = ",\n            ".join(
        f"SUM(rci_{h}) AS sum_rci_{h},\n            SUM(ABS(rci_{h})) AS sum_abs_rci_{h}" for h in _RCI_HORIZONS
    )
    sql = f"""
        WITH filtered AS (
            SELECT
                tf.taker,
                tf.signed_size,
                tf.price,
                tf.ci_1m, tf.ci_5m, tf.ci_1h, tf.ci_1d, tf.ci_eom,
                {rci_select}
            FROM read_parquet('{trade_features_path}') tf
            {mf_join}
            {mc_join}
            WHERE {where_sql}
        )
        SELECT
            taker,
            COUNT(*)                                          AS n_trades,
            SUM(ABS(signed_size) * price)                     AS total_volume_usd,
            SUM(ci_1m)  FILTER (WHERE ci_1m  IS NOT NULL)     AS sum_ci_1m,
            SUM(ci_5m)  FILTER (WHERE ci_5m  IS NOT NULL)     AS sum_ci_5m,
            SUM(ci_1h)  FILTER (WHERE ci_1h  IS NOT NULL)     AS sum_ci_1h,
            SUM(ci_1d)  FILTER (WHERE ci_1d  IS NOT NULL)     AS sum_ci_1d,
            SUM(ci_eom)                                       AS sum_ci_eom,
            COUNT(ci_1m)                                      AS n_ci_1m,
            COUNT(ci_5m)                                      AS n_ci_5m,
            COUNT(ci_1h)                                      AS n_ci_1h,
            COUNT(ci_1d)                                      AS n_ci_1d,
            COUNT(ci_eom)                                     AS n_ci_eom,
            SUM(ABS(ci_eom))                                  AS sum_abs_ci_eom,
            COUNT(*) FILTER (WHERE ci_eom > 0)                AS n_correct,
            COUNT(*) FILTER (WHERE ci_eom < 0)                AS n_incorrect,
            {rci_agg}
        FROM filtered
        GROUP BY taker
    """

    out_path.parent.mkdir(parents=True, exist_ok=True)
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
