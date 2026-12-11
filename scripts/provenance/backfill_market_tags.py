"""Backfill (market_id, tag_id, tag_label, tag_slug) from Polymarket's Gamma API.

Polymarket categorises markets at the *event* level via a tag system. The
existing markets parquet does not carry these tags (only the bare market
metadata). This script paginates ``/events?include_tags=true`` in
month-windows over the platform's full history (~2020 to today),
extracts each event's tags + member market ids, and writes a normalised
parquet to ``data/intermediate/market_tags.parquet`` with one row per
(market_id, tag_id) pair.

Output schema:
    market_id    VARCHAR  Polymarket market id
    event_id     VARCHAR  parent event id (one event aggregates >=1 markets)
    tag_id       VARCHAR  tag id from /tags
    tag_label    VARCHAR  e.g. 'Politics', 'Sports', 'Crypto'
    tag_slug     VARCHAR  e.g. 'politics', 'sports', 'crypto'

Run from the repo root:

    uv run python scripts/provenance/backfill_market_tags.py

Resumable: writes per-month shards under
``data/intermediate/market_tags_shards/`` and skips existing ones. On
final pass it unions the shards into the single parquet.

Why this design:
    The Gamma API caps offset pagination at ~10k results. Date-windowed
    queries stay safely under that cap and let us cover every event on
    the platform.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.common.paths import DATA_DIR  # noqa: E402

GAMMA_API = "https://gamma-api.polymarket.com"
SHARDS_DIR = DATA_DIR / "intermediate" / "market_tags_shards"
OUT_PATH = DATA_DIR / "intermediate" / "market_tags.parquet"

# Polymarket's earliest CTF Exchange markets are mid-2020. Walk forward
# in month windows so each window stays under the offset cap.
WINDOW_START = datetime(2020, 1, 1)
WINDOW_END = datetime.utcnow() + timedelta(days=31)
WINDOW_MONTHS = 1

PAGE_LIMIT = 100  # API silently caps at 100 even when asked for more
MAX_OFFSET_PER_WINDOW = 20_000  # safety stop


def _month_iter(start: datetime, end: datetime, step_months: int = 1):
    cursor = start.replace(day=1)
    while cursor < end:
        # naive month-add by stepping days; good enough for tagging
        nxt = cursor.replace(day=28) + timedelta(days=4)
        nxt = nxt.replace(day=1)
        yield cursor, nxt
        cursor = nxt


def _fetch_events_window(client: httpx.Client, start: datetime, end: datetime) -> list[dict]:
    """Page through all events whose start_date falls in [start, end).

    Falls back to recursive halving when the API's offset cap is hit;
    busy months in late 2025 have >10k events and need finer windows.
    """
    out: list[dict] = []
    offset = 0
    while offset < MAX_OFFSET_PER_WINDOW:
        r = client.get(
            f"{GAMMA_API}/events",
            params={
                "limit": PAGE_LIMIT,
                "offset": offset,
                "include_tags": "true",
                "start_date_min": start.strftime("%Y-%m-%d"),
                "start_date_max": end.strftime("%Y-%m-%d"),
            },
        )
        if r.status_code == 422 or (offset >= 10_000 and r.status_code != 200):
            span = end - start
            if span <= timedelta(days=1):
                # Can't split further; surrender the rest of this day.
                print(
                    f"    ! offset cap reached at day-level for {start.date()}; dropping the tail.",
                    flush=True,
                )
                break
            mid = start + span / 2
            out.extend(_fetch_events_window(client, start, mid))
            out.extend(_fetch_events_window(client, mid, end))
            return out
        r.raise_for_status()
        data = r.json()
        if not data:
            break
        out.extend(data)
        offset += len(data)
        if len(data) < PAGE_LIMIT:
            break
    return out


def _shard_path(start: datetime) -> Path:
    return SHARDS_DIR / f"market_tags_{start.strftime('%Y_%m')}.parquet"


def _process_window(client: httpx.Client, start: datetime, end: datetime) -> int:
    shard = _shard_path(start)
    if shard.exists() and shard.stat().st_size > 0:
        return 0  # already done
    events = _fetch_events_window(client, start, end)
    rows: list[dict] = []
    for ev in events:
        event_id = str(ev.get("id", ""))
        tags = ev.get("tags") or []
        markets = ev.get("markets") or []
        for m in markets:
            mid = str(m.get("id", ""))
            if not mid:
                continue
            for t in tags:
                tid = str(t.get("id", ""))
                if not tid:
                    continue
                rows.append(
                    {
                        "market_id": mid,
                        "event_id": event_id,
                        "tag_id": tid,
                        "tag_label": t.get("label"),
                        "tag_slug": t.get("slug"),
                    }
                )
    if rows:
        shard.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(shard, index=False)
    return len(rows)


def main() -> None:
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(timeout=30.0)

    print(f"Fetching events from {WINDOW_START.date()} to {WINDOW_END.date()}")
    print(f"Shards directory: {SHARDS_DIR}")
    wall_t0 = time.time()
    total_rows = 0
    for start, end in _month_iter(WINDOW_START, WINDOW_END, WINDOW_MONTHS):
        t0 = time.time()
        n = _process_window(client, start, end)
        elapsed = time.time() - t0
        if n > 0:
            print(f"  {start.strftime('%Y-%m')}: {n:>6} rows  ({elapsed:.1f}s)", flush=True)
        else:
            print(f"  {start.strftime('%Y-%m')}: skip / empty", flush=True)
        total_rows += n
    print(f"All windows done in {(time.time() - wall_t0) / 60:.1f} min, {total_rows} rows total.")

    print(f"Concatenating shards into {OUT_PATH}...")
    shards = sorted(SHARDS_DIR.glob("market_tags_*.parquet"))
    frames = [pd.read_parquet(p) for p in shards]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    combined.drop_duplicates(inplace=True)
    combined.to_parquet(OUT_PATH, index=False)
    print(
        f"market_tags.parquet: {len(combined):,} rows, "
        f"{combined['market_id'].nunique():,} distinct markets, "
        f"{combined['tag_id'].nunique():,} distinct tags."
    )
    client.close()


if __name__ == "__main__":
    main()
