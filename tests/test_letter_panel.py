"""The letter's panel: the identity holds per fill and the horizon rule behaves as stated."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from src.letter import build_panel, tables
from src.letter.config import HORIZON_BLOCKS

DAY = HORIZON_BLOCKS["1d"]


@pytest.fixture()
def letter_dir(tmp_path, monkeypatch):
    """A market with four fills, one wallet with a record, written as the builders expect."""
    d = tmp_path / "letter"
    d.mkdir()
    for mod in (build_panel, tables):
        monkeypatch.setattr(mod, "LETTER_DIR", d)
    monkeypatch.setattr(tables, "OUTPUT_DIR", tmp_path / "out")

    last_block = 3_000_000
    market_ends = pd.DataFrame(
        {
            "market_id": ["m1"],
            "category": ["Politics & Elections"],
            "event_id": ["e1"],
            "volume": [50_000.0],
            "t_end": [last_block],
            "last_block": [last_block],
            "end_source": ["scheduled"],
            "t_public": [last_block],
            "t_known": [last_block],
        }
    )
    market_ends.to_parquet(d / "market_ends.parquet")

    # Fill A: a later print exists within every horizon up to one day, none of the windows reaches the end.
    # Fill B: no later print within one hour, so the fill price stands for the short horizons.
    # Fill C: two days before the last print, so the one-week window reaches beyond the end.
    sample = pd.DataFrame(
        {
            "block_number": [100_000, 200_000, last_block - 2 * DAY],
            "log_index": [1, 1, 1],
            "token_id": ["t1", "t1", "t1"],
            "market_id": ["m1"] * 3,
            "maker": ["mk"] * 3,
            "taker": ["w1", "w2", "w1"],
            "signed_size": [100.0, -50.0, 10.0],
            "price": [0.40, 0.60, 0.80],
            "p_pre": [0.39, 0.61, 0.79],
            "p_post_1m": [0.41, None, 0.80],
            "p_post_5m": [0.42, None, 0.80],
            "p_post_1h": [0.45, None, 0.81],
            "p_post_1d": [0.50, 0.55, 0.85],
            "p_post_1w": [0.55, 0.50, 0.99],
            "p_post_1mo": [0.60, 0.45, 0.99],
            "outcome": [1, 1, 1],
            "next_own_block": [last_block - 2 * DAY, None, None],
        }
    )
    sample.to_parquet(d / "sample_politics.parquet")

    record = pd.DataFrame(
        {
            "wallet": ["w1", "w1"],
            "t_known": [50_000, 150_000],
            "cum_pnl": [2_000.0, 200_000.0],
            "cum_pnl_taker": [1_000.0, 100_000.0],
            "cum_vol": [10_000.0, 900_000.0],
            "cum_markets": [3, 9],
        }
    )
    record.to_parquet(d / "wallet_record.parquet")
    return d


def test_identity_and_horizon_rule(letter_dir):
    build_panel.panel("politics", n_buckets=2)
    p = duckdb.sql(f"SELECT * FROM read_parquet('{letter_dir / 'panel_politics.parquet'}') ORDER BY block_number").df()
    assert len(p) == 3

    # The value at resolution equals markout plus remainder at every horizon, for every fill.
    for h in HORIZON_BLOCKS:
        value = p["s"] * (p["y"] - p["p"])
        markout = p["s"] * (p[f"p_{h}"] - p["p"])
        remainder = p["s"] * (p["y"] - p[f"p_{h}"])
        assert (value - markout - remainder).abs().max() < 1e-12

    a, b, c = p.iloc[0], p.iloc[1], p.iloc[2]
    # Fill A uses the later prints.
    assert a["p_1h"] == pytest.approx(0.45)
    assert a["p_1mo"] == pytest.approx(0.60)
    # Fill B: without a later print the fill price stands.
    assert b["p_1m"] == pytest.approx(0.60)
    assert not b["seen_1m"]
    assert b["p_1d"] == pytest.approx(0.55)
    # Fill C: the one-day window ends at the last print, the longer windows reach beyond it.
    assert c["p_1d"] == pytest.approx(0.85)
    assert c["p_1w"] == pytest.approx(1.0)
    assert c["p_1mo"] == pytest.approx(1.0)
    assert c["seen_1w"]


def test_record_is_taken_before_the_fill(letter_dir):
    build_panel.panel("politics", n_buckets=2)
    p = duckdb.sql(f"SELECT * FROM read_parquet('{letter_dir / 'panel_politics.parquet'}') ORDER BY block_number").df()
    a, b, c = p.iloc[0], p.iloc[1], p.iloc[2]
    # At block 100,000 only the first record entry of w1 is public.
    assert a["rec_markets"] == 3
    assert a["rec_pnl"] == pytest.approx(2_000.0)
    # w2 has no record.
    assert b["rec_markets"] == 0
    assert b["rec_pnl"] == 0.0
    # Later, both entries of w1 are public.
    assert c["rec_markets"] == 9
    assert c["rec_pnl"] == pytest.approx(200_000.0)
    # The gap to the next fill of the same wallet in the market.
    assert a["own_gap"] == c["block_number"] - a["block_number"]


def test_cells_add_up(letter_dir):
    build_panel.panel("politics", n_buckets=2)
    cells = tables.build_cells("politics")
    assert cells["n"].sum() == 3
    # Groups: w1 first with three resolved markets (new), w2 without record (new), w1 later with a large gain.
    by = cells.groupby("grp")["n"].sum().to_dict()
    assert by == {"new": 2, "gain_big": 1}
    total_value = cells["v"].sum()
    assert total_value == pytest.approx(100 * 0.60 - 50 * 0.40 + 10 * 0.20)
    for h in HORIZON_BLOCKS:
        t = tables.all_fills_table(cells)
        assert t[f"markout_{h}"].iloc[0] + t[f"remainder_{h}"].iloc[0] == pytest.approx(t["value"].iloc[0])

    # Shares of gross value after one day. Gross value: 60 + 20 + 2. Fill B's price moves away
    # from the outcome (0.60 to 0.55 with outcome one), so its markout counts negatively.
    t = tables.all_fills_table(cells).iloc[0]
    assert t["delivered_share_1d"] == pytest.approx((10 - 2.5 + 0.5) / 82)
    assert t["gross_share_1d"] == pytest.approx((10 + 2.5 + 0.5) / 82)

    # No market has ended within one day. Within one week only the market of fill C has (its
    # window reaches beyond the end), so its gross value of 2 counts as delivered in full.
    assert t["ended_share_1d"] == 0.0
    assert t["ended_share_1w"] == pytest.approx(2 / 82)
    assert t["ended_share_1mo"] == pytest.approx(2 / 82)

    # The gap between the top group (fill C) and the newcomers (fills A and B), and the change of
    # the markout between one day and one week, which is the test on prices alone.
    gap = tables.spread_test(cells, "grp", "gain_big", "new")
    top_1d, new_1d = 100 * 0.5 / 10, 100 * (10 + 2.5) / 150
    assert gap["markout_1d"]["diff"] == pytest.approx(top_1d - new_1d)
    top_1w, new_1w = 100 * 2.0 / 10, 100 * (15 + 5) / 150
    assert gap["drift_1d_1w"]["diff"] == pytest.approx((top_1w - top_1d) - (new_1w - new_1d))

    # No fill of the sample is made within one day before the last fill of its market.
    comp = tables.composition(cells)
    assert comp["last_day"]["share_fills"] == 0.0
    assert comp["election"]["share_gross_value"] == 0.0

    # Prices one day after the fill against outcomes: fills A and B (prices 0.50 and 0.55) share a band.
    pattern = tables.price_pattern("politics")
    pattern = pattern[pattern["sample"] == "all"].set_index("band")
    assert pattern.loc["50 to 75 cents", "contracts"] == pytest.approx(150)
    assert pattern.loc["50 to 75 cents", "price"] == pytest.approx(100 * (100 * 0.50 + 50 * 0.55) / 150)
    assert pattern.loc["50 to 75 cents", "outcome"] == pytest.approx(100)
    assert pattern.loc["75 to 95 cents", "diff"] == pytest.approx(15)


def test_delivered_share_does_not_depend_on_the_direction_of_the_fills(letter_dir):
    """Turning every buy into a sell leaves the share of gross value delivered unchanged."""
    build_panel.panel("politics", n_buckets=2)
    before = tables.all_fills_table(tables.build_cells("politics")).iloc[0]
    sample = pd.read_parquet(letter_dir / "sample_politics.parquet")
    sample["signed_size"] = -sample["signed_size"]
    sample.to_parquet(letter_dir / "sample_politics.parquet")
    build_panel.panel("politics", n_buckets=2)
    after = tables.all_fills_table(tables.build_cells("politics")).iloc[0]
    for h in HORIZON_BLOCKS:
        assert after[f"delivered_share_{h}"] == pytest.approx(before[f"delivered_share_{h}"])
        assert after[f"markout_{h}"] == pytest.approx(-before[f"markout_{h}"])


def test_gap_on_fills_without_a_follow_up_within_the_horizon(letter_dir):
    """Fill A is followed up by its taker 2,813,600 blocks later, so it drops out at no horizon of the letter."""
    build_panel.panel("politics", n_buckets=2)
    res = tables.own_free_gap("politics")
    assert res["markout_1d"]["kept_top"] == 1.0 and res["markout_1d"]["kept_new"] == 1.0
    assert res["markout_1d"]["diff"] == pytest.approx(100 * 0.5 / 10 - 100 * (10 + 2.5) / 150)
    # With a follow-up inside the horizon, fill A leaves the newcomers at that horizon only.
    sample = pd.read_parquet(letter_dir / "sample_politics.parquet")
    sample.loc[sample["block_number"] == 100_000, "next_own_block"] = 100_000 + HORIZON_BLOCKS["1h"]
    sample.to_parquet(letter_dir / "sample_politics.parquet")
    build_panel.panel("politics", n_buckets=2)
    res = tables.own_free_gap("politics")
    assert res["markout_5m"]["kept_new"] == 1.0  # the follow-up comes after five minutes
    assert res["markout_1h"]["kept_new"] == 0.5  # and within one hour
    assert res["markout_1d"]["new"] == pytest.approx(100 * 2.5 / 50)  # only fill B is left


def test_sample_stage_follow_up_and_last_print(tmp_path, monkeypatch):
    """Legs of one order are not follow-ups of each other, and the last print of a window is the last by log index."""
    import json

    d = tmp_path / "letter"
    d.mkdir()
    monkeypatch.setattr(build_panel, "LETTER_DIR", d)
    t_end = 2_000_000
    pd.DataFrame(
        {
            "market_id": ["m1"],
            "category": ["Politics & Elections"],
            "event_id": ["e1"],
            "volume": [50_000.0],
            "first_block": [100],
            "t_end": [t_end],
            "last_block": [t_end],
            "t_public": [t_end],
            "end_source": ["scheduled"],
            "t_known": [t_end + DAY],
        }
    ).to_parquet(d / "market_ends.parquet")
    exchange = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E"
    rows = [
        # block, log_index, maker, taker, size, price, p_pre
        (100, 1, "mk", "w1", 10.0, 0.40, 0.39),  # first leg of an order of w1
        (100, 2, "mk2", "w1", 5.0, 0.41, 0.40),  # second leg, same block
        (200, 1, "mk", "w1", 5.0, 0.45, 0.41),  # a later order of w1
        (300_000, 5, "mk", "w2", 1.0, 0.50, 0.45),
        (300_000, 7, "mk", "w3", 1.0, 0.55, 0.50),  # last print of that block
        (300_000, 6, "w9", exchange, 2.0, 0.52, 0.50),  # record of the exchange: a print, not a fill
        (t_end - 100, 1, "mk", "w2", 1.0, 0.90, 0.55),  # inside the last day: out of the sample
    ]
    raw = pd.DataFrame(rows, columns=["block_number", "log_index", "maker", "taker", "signed_size", "price", "p_pre"])
    raw["token_id"] = "t1"
    raw["market_id"] = "m1"
    for h in ("1m", "5m", "1h", "1d"):
        raw[f"p_post_{h}"] = None
        raw[f"p_post_{h}"] = raw[f"p_post_{h}"].astype("float64")
    raw["outcome"] = 1
    raw.to_parquet(d / "raw_politics.parquet")

    build_panel.sample("politics", n_buckets=2)
    s = duckdb.sql(
        f"SELECT * FROM read_parquet('{d / 'sample_politics.parquet'}') ORDER BY block_number, log_index"
    ).df()

    # Five fills survive: the exchange record and the fill inside the last day are out.
    assert len(s) == 5
    first, second, third = s.iloc[0], s.iloc[1], s.iloc[2]
    assert first["next_own_block"] == 200 and second["next_own_block"] == 200
    assert pd.isna(third["next_own_block"])
    # One week after block 100 the last print is the one with the highest log index in block 300,000.
    assert first["p_post_1w"] == pytest.approx(0.55)
    counts = json.loads((d / "sample_counts_politics.json").read_text())
    assert counts["fills_before_end_cut"] == 6
    assert counts["fills"] == 5
    assert counts["markets_before_end_cut"] == 1


def test_outcome_replaces_the_price_only_after_the_scheduled_end(tmp_path, monkeypatch):
    """A market whose scheduled end lies after the end of the data is still open when the data end.

    Its outcome must not stand in for the price of a window that ends before the scheduled end,
    and it must not enter a record inside the data. Markets that end inside the data, markets
    that stop trading before their scheduled end and markets without an end date keep the rule
    "the later of the scheduled end and the last print".
    """
    from datetime import datetime, timedelta

    from src.letter import build_market_ends

    d = tmp_path / "letter"
    d.mkdir()
    src = tmp_path / "src"
    src.mkdir()
    data_end = 3_000_000
    base = datetime(2025, 1, 1)

    def ts(block: int) -> datetime:
        return base + timedelta(seconds=2 * block)

    blocks = pd.DataFrame({"block_number": range(0, 5_000_001, 1_000)})
    blocks["timestamp"] = [ts(b).strftime("%Y-%m-%d %H:%M:%S") for b in blocks["block_number"]]
    blocks.to_parquet(src / "blocks.parquet")
    pd.DataFrame(
        {
            "id": ["m_in", "m_after", "m_none", "m_early"],
            "end_date": [ts(2_000_000), ts(3_500_000), None, ts(2_900_000)],
        }
    ).to_parquet(src / "markets.parquet")
    prints = [("m_in", 100), ("m_in", 1_900_000), ("m_after", 100), ("m_after", 2_999_000),
              ("m_none", 100), ("m_none", 1_500_000), ("m_early", 100), ("m_early", 1_000_000)]  # fmt: skip
    pd.DataFrame(prints, columns=["market_id", "block_number"]).to_parquet(src / "trade_features.parquet")
    ids = ["m_in", "m_after", "m_none", "m_early"]
    pd.DataFrame({"market_id": ids, "volume": 50_000.0, "end_block": 0, "is_resolved": True}).to_parquet(
        src / "market_features.parquet"
    )
    pd.DataFrame({"market_id": ids, "category": "Politics & Elections"}).to_parquet(src / "market_categories.parquet")
    pd.DataFrame({"market_id": ids, "event_id": ["e1", "e2", "e3", "e4"]}).to_parquet(src / "market_tags.parquet")

    for name, file in (
        ("MARKETS_GLOB", "markets.parquet"),
        ("BLOCKS_GLOB", "blocks.parquet"),
        ("TRADE_FEATURES", "trade_features.parquet"),
        ("MARKET_FEATURES", "market_features.parquet"),
        ("MARKET_CATEGORIES", "market_categories.parquet"),
        ("MARKET_TAGS", "market_tags.parquet"),
    ):
        monkeypatch.setattr(build_market_ends, name, src / file)
    monkeypatch.setattr(build_market_ends, "LETTER_DIR", d)
    monkeypatch.setattr(build_market_ends, "DATA_END_BLOCK", data_end)
    monkeypatch.setattr(build_market_ends, "connect", lambda: duckdb.connect())
    monkeypatch.setattr(build_panel, "LETTER_DIR", d)

    build_market_ends.build()
    me = duckdb.sql(f"SELECT * FROM read_parquet('{d / 'market_ends.parquet'}')").df().set_index("market_id")

    # The sample cut: the scheduled end if it lies inside the data, else the last print in the data.
    assert me.loc["m_in", "t_end"] == 2_000_000 and me.loc["m_in", "end_source"] == "scheduled"
    assert me.loc["m_after", "t_end"] == 2_999_000 and me.loc["m_after", "end_source"] == "last_print"
    assert me.loc["m_none", "t_end"] == 1_500_000 and me.loc["m_none", "end_source"] == "last_print"
    assert me.loc["m_early", "t_end"] == 2_900_000
    # The outcome is public from the later of the scheduled end and the last print.
    assert me.loc["m_in", "t_public"] == 2_000_000
    assert me.loc["m_after", "t_public"] == 3_500_000  # the scheduled end, although it lies after the data
    assert me.loc["m_none", "t_public"] == 1_500_000
    assert me.loc["m_early", "t_public"] == 2_900_000  # trading stopped early, the scheduled end still counts
    assert (me["t_known"] == me["t_public"] + DAY).all()
    assert me.loc["m_after", "t_known"] > data_end  # never part of a record inside the data

    # A fill in the market that ends after the data: the one-week window ends before the scheduled
    # end and keeps the last print, the one-month window reaches beyond it and takes the outcome.
    block = 2_900_000
    assert block + HORIZON_BLOCKS["1w"] < 3_500_000 < block + HORIZON_BLOCKS["1mo"]
    pd.DataFrame(
        {
            "block_number": [block],
            "log_index": [1],
            "token_id": ["t1"],
            "market_id": ["m_after"],
            "maker": ["mk"],
            "taker": ["w1"],
            "signed_size": [10.0],
            "price": [0.50],
            "p_pre": [0.49],
            "p_post_1m": [None],
            "p_post_5m": [None],
            "p_post_1h": [0.51],
            "p_post_1d": [0.45],
            "p_post_1w": [0.40],
            "p_post_1mo": [0.40],
            "outcome": [1],
            "next_own_block": [None],
        }
    ).astype({"p_post_1m": "float64", "p_post_5m": "float64", "next_own_block": "float64"}).to_parquet(
        d / "sample_politics.parquet"
    )
    pd.DataFrame(
        {
            "wallet": ["zz"],
            "t_known": [1],
            "cum_pnl": [0.0],
            "cum_pnl_taker": [0.0],
            "cum_vol": [0.0],
            "cum_markets": [0],
        }
    ).to_parquet(d / "wallet_record.parquet")
    build_panel.panel("politics", n_buckets=2)
    p = duckdb.sql(f"SELECT * FROM read_parquet('{d / 'panel_politics.parquet'}')").df().iloc[0]
    assert p["p_1d"] == pytest.approx(0.45)
    assert p["p_1w"] == pytest.approx(0.40)
    assert p["p_1mo"] == pytest.approx(1.0)


@pytest.fixture()
def hand_panel(tmp_path, monkeypatch):
    """A panel written by hand, in which the scheduled end, the last print and the public block differ.

    Market m1 stops trading at block 900,000, before its scheduled end at block 1,000,000. Market m2
    trades up to its end at block 2,000,000. Takers A and C have a record of large gains, taker B has
    no record.
    """
    d = tmp_path / "letter"
    d.mkdir()
    monkeypatch.setattr(tables, "LETTER_DIR", d)
    monkeypatch.setattr(tables, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(tables, "TOP_ACCOUNTS", 1)
    rows = [
        # market, event, taker, block, s, p, y, price up to one day, price after one week, one month
        ("m1", "e1", "A", 100_000, 10.0, 0.50, 1.0, 0.60, 0.70, 1.0, 1_000_000, 900_000, 1_000_000, 200_000.0, 9),
        ("m1", "e1", "B", 100_010, -20.0, 0.50, 1.0, 0.60, 0.70, 1.0, 1_000_000, 900_000, 1_000_000, 0.0, 0),
        ("m1", "e1", "B", 880_000, 5.0, 0.90, 1.0, 0.95, 1.0, 1.0, 1_000_000, 900_000, 1_000_000, 0.0, 0),
        ("m2", "e2", "C", 500_000, 10.0, 0.20, 0.0, 0.10, 0.10, 0.10, 2_000_000, 2_000_000, 2_000_000, 150_000.0, 9),
    ]
    cols = ["market_id", "event_id", "taker", "block_number", "s", "p", "y", "short", "p_1w", "p_1mo",
            "t_end", "last_block", "t_public", "rec_pnl", "rec_markets"]  # fmt: skip
    df = pd.DataFrame(rows, columns=cols)
    for h in ("1m", "5m", "1h", "1d"):
        df[f"p_{h}"] = df["short"]
    for h in HORIZON_BLOCKS:
        df[f"seen_{h}"] = True
    df["p_pre"] = df["p"]
    df["own_gap"] = None
    df["own_gap"] = df["own_gap"].astype("float64")
    df.drop(columns="short").to_parquet(d / "panel_politics.parquet")
    return d


def test_ended_share_and_last_day_use_the_right_blocks(hand_panel):
    cells = tables.build_cells("politics")
    t = tables.all_fills_table(cells).iloc[0]
    gross = 5 + 10 + 0.5 + 2
    # The price is the outcome once a window passes the public block (the scheduled end of m1), not its last print.
    assert t["ended_share_1d"] == 0.0
    assert t["ended_share_1w"] == pytest.approx(0.5 / gross)  # only the fill at block 880,000
    assert t["ended_share_1mo"] == pytest.approx(15.5 / gross)  # all three fills of m1
    # The last day of trading is counted from the last print of the market, not from its scheduled end.
    comp = tables.composition(cells)
    assert comp["last_day"]["share_fills"] == pytest.approx(1 / 4)
    assert comp["last_day"]["share_usd"] == pytest.approx(4.5 / 21.5)


def test_largest_accounts_and_taker_counts(hand_panel):
    cells = tables.build_cells("politics")
    # With one account left out, taker A (5 dollars against 2 of taker C) carries the flag.
    assert cells.loc[cells.top_account, "n"].sum() == 1
    assert cells.loc[cells.top_account, "usd"].sum() == pytest.approx(5.0)
    counts = tables.taker_counts("politics")
    assert counts["by_record"] == {"gain_big": 2, "new": 1}
    assert counts["top_group_share_largest_accounts"] == pytest.approx(5 / 7)


def test_gap_within_market_and_day(hand_panel):
    """Only market m1 on the day of block 100,000 holds fills of both groups."""
    res = tables.within_market_day_gap("politics")
    assert res["cells"] == 1
    assert res["covered_top"] == pytest.approx(10 / 20)
    assert res["covered_new"] == pytest.approx(20 / 25)
    assert res["markout_1d"]["diff"] == pytest.approx(100 * (1.0 / 10 - (-2.0 / 20)))
    assert res["value"]["diff"] == pytest.approx(100 * (5.0 / 10 - (-10.0 / 20)))
    assert res["drift_1d_1w"]["diff"] == pytest.approx(100 * (1.0 / 10 - (-2.0 / 20)))


@pytest.fixture()
def volume_panel(tmp_path, monkeypatch):
    """A panel written by hand for the comparisons that hold past volume or order size fixed.

    Event e1: taker G (past gain, past volume of 2 million dollars), taker L (past loss, 1.5
    million dollars) and taker N without a record, who sends one order that is filled in two
    parts. Event e2: taker G2 (past gain, 50,000 dollars) and taker L2 (past loss, 20 million).
    """
    d = tmp_path / "letter"
    d.mkdir()
    monkeypatch.setattr(tables, "LETTER_DIR", d)
    monkeypatch.setattr(tables, "OUTPUT_DIR", tmp_path / "out")
    rows = [
        # event, market, token, taker, block, s, p, y, later price, past profit, past volume, past markets
        ("e1", "m1", "t1", "G", 100_000, 10.0, 0.50, 1.0, 0.60, 5_000.0, 2_000_000.0, 9),
        ("e1", "m1", "t1", "L", 100_010, 20.0, 0.50, 1.0, 0.55, -5_000.0, 1_500_000.0, 9),
        ("e1", "m1", "t1", "N", 100_020, -10.0, 0.50, 1.0, 0.60, 0.0, 0.0, 0),
        ("e1", "m1", "t1", "N", 100_020, -12.0, 0.50, 1.0, 0.60, 0.0, 0.0, 0),
        ("e2", "m2", "t2", "G2", 500_000, 10.0, 0.40, 0.0, 0.30, 5_000.0, 50_000.0, 9),
        ("e2", "m2", "t2", "L2", 500_010, 10.0, 0.40, 0.0, 0.30, -5_000.0, 20_000_000.0, 9),
    ]
    cols = ["event_id", "market_id", "token_id", "taker", "block_number", "s", "p", "y", "later",
            "rec_pnl", "rec_vol", "rec_markets"]  # fmt: skip
    df = pd.DataFrame(rows, columns=cols)
    for h in HORIZON_BLOCKS:
        df[f"p_{h}"] = df["later"]
    df["t_end"] = 2_000_000
    df["own_gap"] = None
    df["own_gap"] = df["own_gap"].astype("float64")
    df.drop(columns="later").to_parquet(d / "panel_politics.parquet")
    return d


def test_record_cells_hold_past_volume_and_order_size(volume_panel):
    rc = tables.build_record_cells("politics")
    assert rc["n"].sum() == 6
    # bands of half a power of ten: 2 million and 1.5 million dollars share band 12
    assert set(rc.loc[rc.grp == "gain", "vb"]) == {12, 9}
    assert set(rc.loc[rc.grp == "loss", "vb"]) == {12, 14}
    assert set(rc.loc[rc.grp == "new", "vb"]) == {6}
    # The two fills of taker N are 5 and 6 dollars. Together they are one order of 11 dollars.
    new = rc[rc.grp == "new"]
    assert list(new["sb"]) == [1] and new["n"].sum() == 2
    # the fill of taker G alone is an order of 5 dollars
    assert set(rc.loc[(rc.grp == "gain") & (rc.vb == 12), "sb"]) == {0}
    assert set(rc["sgn"]) == {"gain", "loss", "none"}


def test_gap_between_gains_and_losses_at_the_same_past_volume(volume_panel):
    rc = tables.build_record_cells("politics")
    res = tables.volume_and_size_tests(rc)
    same = res["spread_samevol_event"]
    # Only band 12 of event e1 holds a taker with a gain and a taker with a loss.
    assert same["cells"] == 1
    assert same["covered_hi"] == pytest.approx(10 / 20)
    assert same["covered_lo"] == pytest.approx(20 / 30)
    assert same["markout_1d"]["diff"] == pytest.approx(100 * (1.0 / 10 - 1.0 / 20))
    assert same["value"]["diff"] == pytest.approx(100 * (5.0 / 10 - 10.0 / 20))
    assert same["remainder_1d"]["diff"] == pytest.approx(same["value"]["diff"] - same["markout_1d"]["diff"])
    assert same["drift_1d_1w"]["diff"] == pytest.approx(0.0)
    # Takers with a past loss and a past volume of one million dollars or more against takers without a
    # record, within the same event: only event e1 holds both (taker L against taker N).
    heavy = res["spread_heavyloss_event"]
    assert heavy["cells"] == 1
    assert heavy["markout_1d"]["diff"] == pytest.approx(100 * (1.0 / 20 - (-2.2 / 22)))
    assert heavy["markout_1d"]["lo"] == heavy["markout_1d"]["lo"]  # the interval is a number
    assert res["volume_shares"]["heavy_loss_of_sample"] == pytest.approx(30 / 72)
    # No event holds a heavy and a lighter trader with the same sign of the record.
    assert "spread_samesign_event" not in res
    # No band of order size holds both a taker of the top group and a taker without a record here.
    assert "spread_size_event" not in res


def test_matched_gap_weights_cells_as_a_fixed_effect_regression(tmp_path):
    """Two cells with different shares of the two groups: the weights are q_hi q_lo / (q_hi + q_lo)."""
    base = {f"m_{h}": 0.0 for h in HORIZON_BLOCKS}
    rows = [
        {"event_id": "e1", "cell": 1, "g": "hi", "q": 10.0, "v": 1.0, **base},
        {"event_id": "e1", "cell": 1, "g": "lo", "q": 30.0, "v": 0.0, **base},
        {"event_id": "e2", "cell": 2, "g": "hi", "q": 40.0, "v": 0.0, **base},
        {"event_id": "e2", "cell": 2, "g": "lo", "q": 40.0, "v": 4.0, **base},
        {"event_id": "e3", "cell": 3, "g": "hi", "q": 99.0, "v": 9.0, **base},  # no partner: drops out
    ]
    res = tables.matched_gap(pd.DataFrame(rows), ["cell"], "g", "hi", "lo")
    w1, w2 = 10 * 30 / 40, 40 * 40 / 80
    expected = 100 * (w1 * (1.0 / 10 - 0.0) + w2 * (0.0 - 4.0 / 40)) / (w1 + w2)
    assert res["value"]["diff"] == pytest.approx(expected)
    assert res["cells"] == 2
    assert res["covered_hi"] == pytest.approx(50 / 149)
    assert res["covered_lo"] == pytest.approx(1.0)
    # The cluster is part of the cell: the same cell value in two events is two cells, and a
    # cell that holds one group only drops out.
    more = rows + [
        {"event_id": "e4", "cell": 9, "g": "hi", "q": 5.0, "v": 5.0, **base},
        {"event_id": "e5", "cell": 9, "g": "lo", "q": 5.0, "v": 0.0, **base},
    ]
    again = tables.matched_gap(pd.DataFrame(more), ["cell"], "g", "hi", "lo")
    assert again["cells"] == 2
    assert again["value"]["diff"] == pytest.approx(expected)


@pytest.fixture()
def boundary_panel(tmp_path, monkeypatch):
    """A panel with a taker of the top group and with values that sit exactly on a boundary.

    Taker T (past gain of 200,000 dollars, past volume of exactly 1 million dollars) sends
    four orders: three fills in one block that add up to exactly 10 dollars, a sale in the
    same block, a purchase in the next block and a purchase of the other contract. Taker N
    has no record and sends one order of exactly 10 dollars. Takers P and M have a record
    of exactly plus and minus 1,000 dollars.
    """
    d = tmp_path / "letter"
    d.mkdir()
    monkeypatch.setattr(tables, "LETTER_DIR", d)
    monkeypatch.setattr(tables, "OUTPUT_DIR", tmp_path / "out")
    rows = [
        # token, taker, block, s, p, own_gap, past profit, past volume, past markets
        ("t1", "T", 1_000, 10.0, 0.33, None, 200_000.0, 1_000_000.0, 50),
        ("t1", "T", 1_000, 10.0, 0.33, None, 200_000.0, 1_000_000.0, 50),
        ("t1", "T", 1_000, 10.0, 0.34, None, 200_000.0, 1_000_000.0, 50),
        ("t1", "T", 1_000, -5.0, 0.50, None, 200_000.0, 1_000_000.0, 50),
        ("t1", "T", 1_001, 10.0, 0.50, 100.0, 200_000.0, 1_000_000.0, 50),
        ("t1b", "T", 1_000, 10.0, 0.50, None, 200_000.0, 1_000_000.0, 50),
        ("t1", "N", 1_000, 20.0, 0.50, None, 0.0, 0.0, 0),
        ("t1", "P", 1_000, 10.0, 0.05, None, 1_000.0, 999_999.99, 9),
        ("t1", "M", 1_000, 10.0, 0.50, None, -1_000.0, 1_000_000.0, 9),
    ]
    cols = ["token_id", "taker", "block_number", "s", "p", "own_gap", "rec_pnl", "rec_vol", "rec_markets"]
    df = pd.DataFrame(rows, columns=cols)
    df["event_id"], df["market_id"], df["y"], df["t_end"] = "e1", "m1", 1.0, 2_000_000
    for h in HORIZON_BLOCKS:
        df[f"p_{h}"] = 0.50
    df["own_gap"] = df["own_gap"].astype("float64")
    df.to_parquet(d / "panel_politics.parquet")
    return d


def test_orders_bands_and_boundaries(boundary_panel):
    rc = tables.build_record_cells("politics")
    top = rc[rc.grp == "gain_big"]
    # 3.3 + 3.3 + 3.4 dollars is an order of exactly 10 dollars and belongs to the band from 10 dollars on,
    # whatever the floating-point sum says. The sale, the next block and the other contract are orders of their own.
    assert top.loc[top.sb == 1, "n"].sum() == 3
    assert top.loc[top.sb == 0, "n"].sum() == 3
    assert set(rc.loc[rc.grp == "new", "sb"]) == {1}
    # A record of exactly 1,000 dollars is a gain, of exactly minus 1,000 dollars a loss.
    assert set(rc["grp"]) == {"gain_big", "new", "gain", "loss"}
    # A past volume of exactly 1 million dollars is in the band of the heavy traders, one cent less is not.
    assert set(top["vb"]) == {tables.HEAVY_BAND}
    assert set(rc.loc[rc.grp == "loss", "vb"]) == {tables.HEAVY_BAND}
    assert set(rc.loc[rc.grp == "gain", "vb"]) == {tables.HEAVY_BAND - 1}
    # Flags per fill: a follow-up within one day, a price outside 10 to 90 cents, the largest accounts.
    assert rc.loc[~rc.nofollow, "n"].sum() == 1
    assert rc.loc[~rc.interior, "n"].sum() == 1
    assert rc.loc[rc.top_account, "n"].sum() == 6


def test_top_group_comparisons(boundary_panel):
    rc = tables.build_record_cells("politics")
    res = tables.volume_and_size_tests(rc)
    # Top group against the first group in the band of orders from 10 to 100 dollars.
    size = res["spread_size_event"]
    assert size["cells"] == 1
    assert size["markout_1d"]["diff"] == pytest.approx(100 * (5.0 / 30 - 0.0))
    # Top group against the other takers with a record in the same band of past volume (taker M).
    assert res["spread_topsamevol_event"]["cells"] == 1
    assert res["spread_topsamevol_event"]["markout_1d"]["diff"] == pytest.approx(100 * (5.0 - 2.5 * 0) / 55 - 0.0)
    # Past volume with the sign of the record held fixed: among the takers with past gains, T has traded
    # 1 million dollars and P one cent less. Taker M has no lighter counterpart with a loss.
    sign = res["spread_samesign_event"]
    assert sign["cells"] == 1
    assert sign["markout_1d"]["diff"] == pytest.approx(100 * (5.0 / 55 - 4.5 / 10))
    assert "spread_samesignloss_event" not in res
    # Heavy traders (T and M) against the first group in the same event, and the shares by past volume.
    heavy = res["spread_heavy_event"]
    assert heavy["markout_1d"]["diff"] == pytest.approx(100 * 5.0 / 65 - 0.0)
    assert res["volume_shares"]["top_heavy"] == pytest.approx(1.0)
    assert res["volume_shares"]["heavy_of_sample"] == pytest.approx(65 / 95)
    by_size = tables.size_table(rc)
    assert list(by_size["band"]) == ["10 to 100 dollars"]
    assert by_size["share_top"].iloc[0] == pytest.approx(30 / 55)
    by_volume = tables.volume_table(rc).set_index("group")
    assert set(by_volume.index) == {"3_gain", "3_loss", "2_gain", "none"}
