"""Check that the raw data under DATA_DIR are the release that the paper uses.

The paper uses the release of Becker (2026) as it was served on 5 February 2026: trade
records of the two exchange contracts up to block 82,120,997 (25 January 2026). If the
download holds a later release, the counts below differ and the results of the paper
cannot be reproduced exactly.

    uv run python scripts/check_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import duckdb  # noqa: E402

from src.common.paths import DATA_DIR  # noqa: E402

# folder: (files, rows, first block, last block). None where the table has no block column.
EXPECTED = {
    "trades": (40_454, 404_540_000, 40_000_176, 82_120_997),
    "legacy_trades": (221, 2_207_336, 4_028_711, 81_951_845),
    "blocks": (785, 78_468_431, 4_000_000, 82_468_430),
    "markets": (41, 408_863, None, None),
}


def main() -> None:
    con = duckdb.connect()
    ok = True
    for name, (files, rows, first, last) in EXPECTED.items():
        folder = DATA_DIR / "polymarket" / name
        glob = f"{folder}/*.parquet"
        if not folder.is_dir():
            print(f"MISSING  {folder}")
            ok = False
            continue
        n_files = con.execute(f"SELECT COUNT(*) FROM glob('{glob}')").fetchone()[0]
        blocks = ", MIN(block_number), MAX(block_number)" if first is not None else ""
        found = con.execute(f"SELECT COUNT(*){blocks} FROM read_parquet('{glob}', union_by_name=true)").fetchone()
        got = (n_files, *found) + ((None, None) if first is None else ())
        same = got == (files, rows, first, last)
        ok &= same
        print(f"{'OK      ' if same else 'DIFFERS '}{name}: files {got[0]:,}, rows {got[1]:,}", end="")
        print(f", blocks {got[2]:,} to {got[3]:,}" if first is not None else "", end="")
        print(
            ""
            if same
            else f"   expected: files {files:,}, rows {rows:,}" + (f", blocks {first:,} to {last:,}" if first else "")
        )
    tags = DATA_DIR / "intermediate" / "market_tags.parquet"
    print(f"{'OK      ' if tags.exists() else 'MISSING '}{tags}")
    ok &= tags.exists()
    print(
        "The data match the release that the paper uses."
        if ok
        else "The data do not match the release that the paper uses."
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
