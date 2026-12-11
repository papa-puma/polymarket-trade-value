"""Build the token_id -> won lookup for resolved Polymarket markets.

Output: ``DATA_DIR/intermediate/token_resolution.parquet``

Schema:
    token_id        VARCHAR  CTF outcome token id (one row per side)
    condition_id    VARCHAR  parent market condition id (NULL if missing)
    market_id       VARCHAR  Polymarket market id
    outcome_index   INTEGER  0 or 1
    won             BOOLEAN  True if this token's outcome was the realised one

Downstream builders reuse this lookup, so the markets parquet is scanned for
resolutions only once.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from src.common.microstructure import parse_resolved_outcome
from src.common.paths import DATA_DIR


def build(
    markets_dir: Path | str | None = None,
    out_path: Path | str | None = None,
) -> Path:
    """Read markets parquet, derive token-level resolution, write parquet.

    Args:
        markets_dir: Directory containing ``markets_*.parquet``. Defaults to
            ``DATA_DIR/polymarket/markets``.
        out_path: Destination parquet path. Defaults to
            ``DATA_DIR/intermediate/token_resolution.parquet``.

    Returns:
        Path to the written parquet file.
    """
    markets_dir = Path(markets_dir or DATA_DIR / "polymarket" / "markets")
    out_path = Path(out_path or DATA_DIR / "intermediate" / "token_resolution.parquet")

    con = duckdb.connect()

    # Pull only the columns we need; tolerate the absence of `condition_id`
    # (older fixtures may omit it).
    available_cols = con.execute(f"SELECT * FROM '{markets_dir}/*.parquet' LIMIT 0").df().columns.tolist()
    has_condition_id = "condition_id" in available_cols
    select_cols = "id, clob_token_ids, outcome_prices"
    if has_condition_id:
        select_cols = "id, condition_id, clob_token_ids, outcome_prices"

    markets_df = con.execute(
        f"""
        SELECT {select_cols}
        FROM '{markets_dir}/*.parquet'
        WHERE closed = TRUE
        """
    ).df()

    rows: list[dict] = []
    for _, row in markets_df.iterrows():
        winning_outcome = parse_resolved_outcome(row.get("outcome_prices"))
        if winning_outcome is None:
            continue
        try:
            token_ids = json.loads(row["clob_token_ids"]) if row["clob_token_ids"] else None
        except (json.JSONDecodeError, TypeError):
            continue
        if not token_ids or len(token_ids) != 2:
            continue
        condition_id = row["condition_id"] if has_condition_id else None
        for idx, tid in enumerate(token_ids):
            rows.append(
                {
                    "token_id": str(tid),
                    "condition_id": condition_id,
                    "market_id": row["id"],
                    "outcome_index": idx,
                    "won": idx == winning_outcome,
                }
            )

    df = pd.DataFrame(
        rows,
        columns=["token_id", "condition_id", "market_id", "outcome_index", "won"],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path}")
