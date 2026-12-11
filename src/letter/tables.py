"""Tables, figure and number macros of the letter.

Reads ``panel_<key>.parquet`` (see ``build_panel``) and writes

    output/letter/cells_<key>.parquet        sums per cluster, group and flag
    output/letter/term_structure_<key>.csv   Table 1 (all fills)
    output/letter/by_record_<key>.csv        Table 2 (groups by record before the fill)
    output/letter/by_outcome_<key>.csv       groups formed on realized accuracy over the sample
    output/letter/agreement_<key>.csv        investor-level rank agreement by horizon
    output/letter/price_pattern_<key>.csv    price one day after the fill against the outcome
    output/letter/cells_record_<key>.parquet sums per cluster, record group, band of past volume
                                             and band of order size
    output/letter/by_volume_<key>.csv        markout by past volume and sign of the past profit
    output/letter/by_size_<key>.csv          markout by order size, top group and first group
    output/letter/summary_<key>.json         counts, tests of the gap between the top group
                                             and the newcomers, takers per group, comparisons
                                             that hold past volume or order size fixed

Units. A contract pays one dollar or nothing, so prices are in dollars per contract.
For a fill with signed size s (positive for a buy), fill price p, price p(h) a time h
after the fill and outcome y:

    value at resolution   V    = s (y - p)
    markout               M(h) = s (p(h) - p)
    remainder             R(h) = s (y - p(h)) = V - M(h)

Group results are reported in cents per contract traded: 100 * sum(.) / sum(|s|).

Shares of gross value. The gross value of a set of fills is sum(|V|). Two shares by horizon:

    delivered   sum(M(h) * sign(V)) / sum(|V|)   markouts signed by the value of their fill at
                                                 resolution. Moves away from the outcome count
                                                 negatively, and delivered plus remaining share
                                                 add up to one. This is the measure of the letter.
    absolute    sum(|M(h)|) / sum(|V|)           the "gross realized share" of the thesis. It also
                                                 counts moves away from the outcome as realized.
    ended       sum(|V| of fills whose market    the part of the delivered share that comes from
                has ended within h) / sum(|V|)   markets that have ended within the horizon. For
                                                 these fills the price is the outcome, so their
                                                 value is delivered in full.

The delivered share does not depend on the direction of a fill: M(h) * sign(V) equals
|s| (p(h) - p) sign(y - p). It is the share of the distance between fill price and outcome
that the price covers within h, weighted by contracts, and it is what an investor would
see who took the side of the outcome in every fill.

Price-level pattern. Contracts at low prices resolve to one less often than their
price says and contracts at high prices more often (the favorite-longshot pattern, and
a discount for capital that is locked until resolution). A group that buys more
contracts at low prices therefore has a negative remainder whatever its trades reveal.
``price_pattern`` documents the pattern by band of the price at the horizon. The
remainder is not adjusted for it: an adjusted remainder depends on how the rate is
estimated.

Two parts of the record. The record of a taker before a fill has two public parts: the
profit at resolution and the dollar volume, both over all markets whose outcome was public
before the fill. The seven groups of the letter sort on the profit. A profit of 100,000
dollars needs a large volume, so the top group also holds the takers who have traded most.
``build_record_cells`` and ``volume_and_size_tests`` separate the two. They compare takers
with past gains and takers with past losses within the same event and band of past volume,
takers with a large and a smaller past volume within the same event and sign of the
record, and the top group with the first group within the same event and band of order
size.

Inference. Fills in one event share one outcome, so all intervals come from resampling
clusters with replacement. The main cluster is the event (the venue's grouping of
markets on one question). A stricter variant treats all markets that end on the same
day as one cluster. For the comparisons within cells (``matched_gap``) the cluster is part
of the cell, so that variant also compares within markets that end on the same day.
"""

from __future__ import annotations

import json
import sys

import duckdb
import numpy as np
import pandas as pd

from src.letter.config import CATEGORIES, HORIZON_BLOCKS, INTERMEDIATE, LETTER_DIR, ONE_DAY_BLOCKS, OUTPUT_DIR

HORIZONS = list(HORIZON_BLOCKS)
N_BOOT = 2000
SEED = 20261210

# Record of the taker before the fill: realized profit, both sides of the book, in all
# markets whose outcome was public before the fill. Wallets with fewer than
# MIN_RECORD_MARKETS such markets form their own group.
MIN_RECORD_MARKETS = 5
# Number of the largest accounts of the top group that one variant of the tables leaves out.
TOP_ACCOUNTS = 10
# Pairs of horizons between which the change of the markout is tested (see spread_test).
DRIFT_PAIRS = [("1m", "1h"), ("1h", "1d"), ("1d", "1w"), ("1w", "1mo")]
RECORD_GROUPS = [
    ("new", "Fewer than five resolved markets"),
    ("loss_big", r"Loss of \$10,000 or more"),
    ("loss", r"Loss of \$1,000 to \$10,000"),
    ("flat", r"Within \$1,000 of zero"),
    ("gain", r"Gain of \$1,000 to \$10,000"),
    ("gain_mid", r"Gain of \$10,000 to \$100,000"),
    ("gain_big", r"Gain of \$100,000 or more"),
]
RECORD_CASE = f"""
    CASE WHEN rec_markets < {MIN_RECORD_MARKETS} THEN 'new'
         WHEN rec_pnl <= -10000 THEN 'loss_big'
         WHEN rec_pnl <= -1000 THEN 'loss'
         WHEN rec_pnl < 1000 THEN 'flat'
         WHEN rec_pnl < 10000 THEN 'gain'
         WHEN rec_pnl < 100000 THEN 'gain_mid'
         ELSE 'gain_big' END
"""

# Past dollar volume of the taker before the fill (both sides of the book, markets whose outcome
# was public): bands of half a power of ten. Everything below 1,000 dollars is one band, so
# band 6 ends at 3,162 dollars, band 10 starts at 100,000 dollars and band 12 at one million.
VOLUME_BAND = "CAST(FLOOR(LOG10(GREATEST(rec_vol, 1000)) * 2) AS INTEGER)"
HEAVY_BAND = 12  # past volume of one million dollars or more
# Bands of past volume for tables and the figure: powers of ten, with their lower band number.
VOLUME_DECADES = [
    ("Below 10,000 dollars", 6),
    ("10,000 to 100,000 dollars", 8),
    ("100,000 to 1 million dollars", 10),
    ("1 to 10 million dollars", 12),
    ("10 million dollars or more", 14),
]
# Dollar size of an order: the fills of one taker in one contract, block and direction.
ORDER_BANDS = [
    ("Below 10 dollars", 10),
    ("10 to 100 dollars", 100),
    ("100 to 1,000 dollars", 1_000),
    ("1,000 to 10,000 dollars", 10_000),
    ("10,000 dollars or more", None),
]
# Sign of the past profit of the seven record groups. Takers within 1,000 dollars of zero are "flat".
SIGN_OF_GROUP = {
    "new": "none",
    "loss_big": "loss",
    "loss": "loss",
    "flat": "flat",
    "gain": "gain",
    "gain_mid": "gain",
    "gain_big": "gain",
}
RECORD_CELL_BUCKETS = 16

# Markets that end between 1 October 2024 and 31 January 2025 (the U.S. election cycle).
Q4_START_BLOCK, Q4_END_BLOCK = 62_479_906, 67_387_133

# Bands of the price at the horizon for the table of prices against outcomes.
PRICE_BANDS = [
    ("Below 5 cents", 0.00, 0.05),
    ("5 to 25 cents", 0.05, 0.25),
    ("25 to 50 cents", 0.25, 0.50),
    ("50 to 75 cents", 0.50, 0.75),
    ("75 to 95 cents", 0.75, 0.95),
    ("95 cents and above", 0.95, 1.01),
]


def _con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit = '5GB'")
    con.execute("SET threads = 4")
    return con


def build_cells(key: str) -> pd.DataFrame:
    """Sums per (event, end day, record group, typology label, flags)."""
    con = _con()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = LETTER_DIR / f"panel_{key}.parquet"
    labels = LETTER_DIR / f"typology_labels_{key}.parquet"
    label_join, label_col = "", "'none'"
    if labels.exists():
        label_join = f"LEFT JOIN read_parquet('{labels}') lab ON p.taker = lab.taker"
        label_col = "COALESCE(lab.label, 'inactive')"
    # The takers with the largest dollar volume among the fills of the top group. One variant
    # of the tables leaves out all their fills, to show what rests on a handful of accounts.
    top = f"""
        SELECT taker FROM read_parquet('{panel}')
        WHERE ({RECORD_CASE}) = 'gain_big'
        GROUP BY taker ORDER BY SUM(ABS(s) * p) DESC LIMIT {TOP_ACCOUNTS}
    """
    sums = ",\n".join(
        f"SUM(s * (p_{h} - p)) AS m_{h}, SUM(ABS(s * (p_{h} - p))) AS am_{h}, "
        f"SUM(ABS(s) * (p_{h} - p) * SIGN(y - p.p)) AS dm_{h}, "
        f"SUM(CASE WHEN seen_{h} THEN 1 ELSE 0 END) AS seen_{h}, "
        f"SUM(SIGN(s) * (p_{h} - p)) AS mt_{h}, "
        f"SUM(CASE WHEN p.block_number + {HORIZON_BLOCKS[h]} > p.t_public THEN ABS(s * (y - p.p)) ELSE 0 END) AS ev_{h}"
        for h in HORIZONS
    )

    df = con.execute(
        f"""
        WITH top_accounts AS ({top})
        SELECT p.event_id,
               CAST(FLOOR(p.t_end / {ONE_DAY_BLOCKS}) AS BIGINT) AS end_day,
               {RECORD_CASE} AS grp,
               {label_col} AS label,
               (own_gap IS NULL OR own_gap > {ONE_DAY_BLOCKS}) AS nofollow,
               (p.p >= 0.10 AND p.p <= 0.90) AS interior,
               (p.t_end BETWEEN {Q4_START_BLOCK} AND {Q4_END_BLOCK}) AS q4,
               (p.taker IN (SELECT taker FROM top_accounts)) AS top_account,
               (p.block_number > p.last_block - {ONE_DAY_BLOCKS}) AS last_day,
               COUNT(*) AS n,
               SUM(ABS(s)) AS q,
               SUM(ABS(s) * p.p) AS usd,
               SUM(s * (y - p.p)) AS v,
               SUM(ABS(s * (y - p.p))) AS av,
               SUM(SIGN(s) * (y - p.p)) AS vt,
               SUM(s * (p.p - p_pre)) AS step,
               {sums}
        FROM read_parquet('{panel}') p
        {label_join}
        GROUP BY ALL
        """
    ).df()
    df.to_parquet(OUTPUT_DIR / f"cells_{key}.parquet")
    return df


def _cluster_matrix(
    cells: pd.DataFrame, cluster: str, by: str, cols: list[str]
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Per-cluster sums as matrices (clusters x groups), one per column."""
    g = cells.groupby([cluster, by], observed=True)[cols].sum().reset_index()
    groups = sorted(g[by].unique())
    cl_codes, _ = pd.factorize(g[cluster])
    gr_codes = g[by].map({v: i for i, v in enumerate(groups)}).to_numpy()
    n_cl = cl_codes.max() + 1
    mats = {}
    for c in cols:
        m = np.zeros((n_cl, len(groups)))
        np.add.at(m, (cl_codes, gr_codes), g[c].to_numpy(np.float64))
        mats[c] = m
    return mats, groups


def _boot_weights(n_clusters: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_boot).astype(np.float64)


def group_table(cells: pd.DataFrame, by: str, cluster: str = "event_id") -> pd.DataFrame:
    """Cents per contract by group, with intervals from resampling clusters."""
    cols = (
        ["n", "q", "usd", "v", "av", "step"]
        + [f"m_{h}" for h in HORIZONS]
        + [f"am_{h}" for h in HORIZONS]
        + [f"dm_{h}" for h in HORIZONS]
        + [f"ev_{h}" for h in HORIZONS]
    )
    mats, groups = _cluster_matrix(cells, cluster, by, cols)
    w = _boot_weights(mats["q"].shape[0])
    tot = {c: mats[c].sum(0) for c in cols}
    bq = w @ mats["q"]
    out = pd.DataFrame({"group": groups, "fills": tot["n"], "contracts": tot["q"], "usd": tot["usd"]})
    out["share_usd"] = out["usd"] / out["usd"].sum()

    def add(name: str, num: np.ndarray, bnum: np.ndarray) -> None:
        out[name] = 100 * num / tot["q"]
        draws = 100 * bnum / bq
        out[f"{name}_lo"] = np.percentile(draws, 2.5, axis=0)
        out[f"{name}_hi"] = np.percentile(draws, 97.5, axis=0)

    add("value", tot["v"], w @ mats["v"])
    add("step", tot["step"], w @ mats["step"])
    for h in HORIZONS:
        add(f"markout_{h}", tot[f"m_{h}"], w @ mats[f"m_{h}"])
        add(f"remainder_{h}", tot["v"] - tot[f"m_{h}"], w @ (mats["v"] - mats[f"m_{h}"]))
        out[f"gross_share_{h}"] = tot[f"am_{h}"] / tot["av"]
        bs = (w @ mats[f"am_{h}"]) / (w @ mats["av"])
        out[f"gross_share_{h}_lo"] = np.percentile(bs, 2.5, axis=0)
        out[f"gross_share_{h}_hi"] = np.percentile(bs, 97.5, axis=0)
        out[f"delivered_share_{h}"] = tot[f"dm_{h}"] / tot["av"]
        bd = (w @ mats[f"dm_{h}"]) / (w @ mats["av"])
        out[f"delivered_share_{h}_lo"] = np.percentile(bd, 2.5, axis=0)
        out[f"delivered_share_{h}_hi"] = np.percentile(bd, 97.5, axis=0)
        out[f"ended_share_{h}"] = tot[f"ev_{h}"] / tot["av"]
    out["usd_value"] = tot["v"]
    for h in HORIZONS:
        out[f"usd_markout_{h}"] = tot[f"m_{h}"]
    out["n_clusters"] = mats["q"].shape[0]
    return out.copy()  # one block of memory, the frame was built column by column


def all_fills_table(cells: pd.DataFrame, cluster: str = "event_id") -> pd.DataFrame:
    """One row: every fill of the sample."""
    c = cells.assign(_all="all")
    t = group_table(c, "_all", cluster)
    for h in HORIZONS:
        t[f"seen_{h}"] = cells[f"seen_{h}"].sum() / cells["n"].sum()
    return t


def spread_test(cells: pd.DataFrame, by: str, hi: str, lo: str, cluster: str = "event_id") -> dict:
    """Difference between two groups in cents per contract, with interval."""
    cols = ["q", "v"] + [f"m_{h}" for h in HORIZONS]
    mats, groups = _cluster_matrix(cells, cluster, by, cols)
    i, j = groups.index(hi), groups.index(lo)
    w = _boot_weights(mats["q"].shape[0])
    bq = w @ mats["q"]
    res = {}

    def diff(name: str, m: np.ndarray) -> None:
        point = 100 * (m[:, i].sum() / mats["q"][:, i].sum() - m[:, j].sum() / mats["q"][:, j].sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 100 * ((w @ m)[:, i] / bq[:, i] - (w @ m)[:, j] / bq[:, j])
        # A draw that holds no contract of one group has no difference and is left out.
        res[name] = {
            "diff": float(point),
            "lo": float(np.nanpercentile(d, 2.5)),
            "hi": float(np.nanpercentile(d, 97.5)),
        }

    diff("value", mats["v"])
    for h in HORIZONS:
        diff(f"markout_{h}", mats[f"m_{h}"])
        diff(f"remainder_{h}", mats["v"] - mats[f"m_{h}"])
    # The change of the markout between two horizons. If the price at the earlier horizon holds
    # what the record says, this change does not differ between groups. The test uses prices only.
    for a, b in DRIFT_PAIRS:
        diff(f"drift_{a}_{b}", mats[f"m_{b}"] - mats[f"m_{a}"])
    return res


def own_free_gap(key: str, cluster: str = "event_id") -> dict:
    """Gap in the markout at each horizon on fills without a follow-up within that horizon.

    A follow-up is a later fill that the same taker takes in the same market in a later
    block. For a horizon h only the fills without a follow-up within h count, so the price
    path behind each markout holds no later fill that the taker takes (fills of the taker's
    resting orders are not excluded). The share of the fills of each group that this keeps
    is reported next to the gap. At every horizon the clusters that still hold a fill are
    resampled, as in the variant "nofollow" of the tables, so that the one-day numbers of
    the two agree.
    """
    con = _con()
    panel = LETTER_DIR / f"panel_{key}.parquet"
    sums = ", ".join(
        f"SUM(CASE WHEN own_gap IS NULL OR own_gap > {n} THEN s * (p_{h} - p) ELSE 0 END) AS m_{h}, "
        f"SUM(CASE WHEN own_gap IS NULL OR own_gap > {n} THEN ABS(s) ELSE 0 END) AS q_{h}, "
        f"SUM(CASE WHEN own_gap IS NULL OR own_gap > {n} THEN 1 ELSE 0 END) AS n_{h}"
        for h, n in HORIZON_BLOCKS.items()
    )
    df = con.execute(
        f"SELECT event_id, CAST(FLOOR(t_end / {ONE_DAY_BLOCKS}) AS BIGINT) AS end_day, {RECORD_CASE} AS grp, "
        f"COUNT(*) AS n, {sums} FROM read_parquet('{panel}') GROUP BY ALL"
    ).df()
    total = df.groupby("grp")["n"].sum()
    res = {}
    for h in HORIZONS:
        kept = df[df[f"n_{h}"] > 0]
        mats, groups = _cluster_matrix(kept, cluster, "grp", [f"m_{h}", f"q_{h}", f"n_{h}"])
        i, j = groups.index("gain_big"), groups.index("new")
        m, q = mats[f"m_{h}"], mats[f"q_{h}"]
        w = _boot_weights(m.shape[0])
        point = 100 * (m[:, i].sum() / q[:, i].sum() - m[:, j].sum() / q[:, j].sum())
        d = 100 * ((w @ m)[:, i] / (w @ q)[:, i] - (w @ m)[:, j] / (w @ q)[:, j])
        res[f"markout_{h}"] = {
            "diff": float(point),
            "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)),
            "top": float(100 * m[:, i].sum() / q[:, i].sum()),
            "new": float(100 * m[:, j].sum() / q[:, j].sum()),
            "kept_top": float(mats[f"n_{h}"][:, i].sum() / total["gain_big"]),
            "kept_new": float(mats[f"n_{h}"][:, j].sum() / total["new"]),
        }
    return res


def matched_gap(df: pd.DataFrame, cell_cols: list[str], by: str, hi: str, lo: str, cluster: str = "event_id") -> dict:
    """Difference between two groups within cells, in cents per contract, with intervals.

    ``df`` holds sums (``q``, ``v``, ``m_<h>``) per cluster, cell and group. For every cell
    that holds both groups the difference of the two groups' sums per contract is taken, and
    the cells are averaged with the weight that a regression with a fixed effect for every
    cell implies, q_hi * q_lo / (q_hi + q_lo). Cells with one group only drop out. Clusters
    are resampled with replacement, among the clusters that hold a cell with both groups.
    ``covered_hi`` and ``covered_lo`` are the shares of each group's contracts in cells that
    hold both groups. A cell never spans two clusters, because the cluster is part of its
    key. With another cluster the cells are therefore other cells and the point estimate
    changes too: clusters by end day compare within markets that end on the same day.
    """
    cols = ["q", "v"] + [f"m_{h}" for h in HORIZONS]
    sub = df[df[by].isin([hi, lo])]
    wide = sub.pivot_table(index=[cluster, *cell_cols], columns=by, values=cols, aggfunc="sum", observed=True)
    if ("q", hi) not in wide.columns or ("q", lo) not in wide.columns:
        return {}
    both = wide[("q", hi)].notna() & wide[("q", lo)].notna()
    if not both.any():
        return {}
    res: dict = {
        "covered_hi": float(wide.loc[both, ("q", hi)].sum() / sub.loc[sub[by] == hi, "q"].sum()),
        "covered_lo": float(wide.loc[both, ("q", lo)].sum() / sub.loc[sub[by] == lo, "q"].sum()),
        "cells": int(both.sum()),
    }
    wide = wide[both]
    a = {c: wide[(c, hi)].to_numpy(np.float64) for c in cols}
    b = {c: wide[(c, lo)].to_numpy(np.float64) for c in cols}
    weight = a["q"] * b["q"] / (a["q"] + b["q"])
    cl = pd.factorize(wide.index.get_level_values(cluster))[0]
    n_cl = int(cl.max()) + 1
    w = _boot_weights(n_cl)
    den = np.bincount(cl, weights=weight, minlength=n_cl)

    def diff(name: str, x: np.ndarray, y: np.ndarray) -> None:
        num = np.bincount(cl, weights=weight * (x / a["q"] - y / b["q"]), minlength=n_cl)
        draws = 100 * (w @ num) / (w @ den)
        res[name] = {
            "diff": float(100 * num.sum() / den.sum()),
            "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)),
        }

    diff("value", a["v"], b["v"])
    for h in HORIZONS:
        diff(f"markout_{h}", a[f"m_{h}"], b[f"m_{h}"])
        diff(f"remainder_{h}", a["v"] - a[f"m_{h}"], b["v"] - b[f"m_{h}"])
    for x, y in DRIFT_PAIRS:
        diff(f"drift_{x}_{y}", a[f"m_{y}"] - a[f"m_{x}"], b[f"m_{y}"] - b[f"m_{x}"])
    return res


def within_market_day_gap(key: str) -> dict:
    """Gap between the top group and the first group within the same market and the same day.

    The two groups can differ in where and when they trade. Here every comparison is made
    inside one market on one day of 43,200 blocks (see ``matched_gap``). ``covered_top``
    and ``covered_new`` are the shares of each group's contracts in markets and days that
    hold both groups.
    """
    con = _con()
    panel = LETTER_DIR / f"panel_{key}.parquet"
    sums = ", ".join(f"SUM(s * (p_{h} - p)) AS m_{h}" for h in HORIZONS)
    df = con.execute(
        f"""
        SELECT event_id, market_id, CAST(FLOOR(block_number / {ONE_DAY_BLOCKS}) AS BIGINT) AS day,
               {RECORD_CASE} AS grp, SUM(ABS(s)) AS q, SUM(s * (y - p)) AS v, {sums}
        FROM read_parquet('{panel}')
        GROUP BY ALL HAVING grp IN ('gain_big', 'new')
        """
    ).df()
    res = matched_gap(df, ["market_id", "day"], "grp", "gain_big", "new")
    if res:
        res["covered_top"] = res.pop("covered_hi")
        res["covered_new"] = res.pop("covered_lo")
    return res


def build_record_cells(key: str) -> pd.DataFrame:
    """Sums per (event, end day, record group, band of past volume, band of order size, flags).

    The lean companion of ``build_cells`` for the comparisons that hold past volume or order
    size fixed. The order of a fill is the set of fills of the same taker in the same
    contract, block and direction, and its size is their dollar sum, rounded to the six
    decimals of the currency so that an order of exactly 10 or 1,000 dollars lands in the
    same band whatever the order of summation. Takers are read in buckets, so the fills of
    one order always stay together. The flags are those of ``build_cells``, per fill.
    """
    con = _con()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = LETTER_DIR / f"panel_{key}.parquet"
    top = con.execute(
        f"""
        SELECT taker FROM read_parquet('{panel}')
        WHERE ({RECORD_CASE}) = 'gain_big'
        GROUP BY taker ORDER BY SUM(ABS(s) * p) DESC LIMIT {TOP_ACCOUNTS}
        """
    ).fetchall()
    top_sql = ", ".join(f"'{r[0]}'" for r in top) or "''"
    order_band = (
        "CASE "
        + " ".join(f"WHEN order_usd < {hi} THEN {i}" for i, (_, hi) in enumerate(ORDER_BANDS) if hi is not None)
        + f" ELSE {len(ORDER_BANDS) - 1} END"
    )
    sums = ", ".join(f"SUM(s * (p_{h} - p)) AS m_{h}" for h in HORIZONS)
    keys = ["event_id", "end_day", "grp", "vb", "sb", "nofollow", "interior", "q4", "top_account"]
    parts = []
    for k in range(RECORD_CELL_BUCKETS):
        parts.append(
            con.execute(
                f"""
                WITH f AS (
                    SELECT *, ROUND(SUM(ABS(s) * p) OVER (
                               PARTITION BY taker, token_id, block_number, SIGN(s)
                           ), 6) AS order_usd
                    FROM read_parquet('{panel}')
                    WHERE hash(taker) % {RECORD_CELL_BUCKETS} = {k}
                )
                SELECT event_id,
                       CAST(FLOOR(t_end / {ONE_DAY_BLOCKS}) AS BIGINT) AS end_day,
                       {RECORD_CASE} AS grp,
                       {VOLUME_BAND} AS vb,
                       {order_band} AS sb,
                       (own_gap IS NULL OR own_gap > {ONE_DAY_BLOCKS}) AS nofollow,
                       (p >= 0.10 AND p <= 0.90) AS interior,
                       (t_end BETWEEN {Q4_START_BLOCK} AND {Q4_END_BLOCK}) AS q4,
                       (taker IN ({top_sql})) AS top_account,
                       COUNT(*) AS n, SUM(ABS(s)) AS q, SUM(ABS(s) * p) AS usd,
                       SUM(s * (y - p)) AS v, {sums}
                FROM f GROUP BY ALL
                """
            ).df()
        )
    df = pd.concat(parts, ignore_index=True)
    if df[keys].isna().any().any():
        raise ValueError("a fill of the panel lacks an event, an end, a price or a record group")
    df = df.groupby(keys, as_index=False, observed=True).sum()
    df["sgn"] = df["grp"].map(SIGN_OF_GROUP)
    df.to_parquet(OUTPUT_DIR / f"cells_record_{key}.parquet")
    return df


def level_table(cells: pd.DataFrame, by: str, cluster: str = "event_id") -> pd.DataFrame:
    """Value and markouts in cents per contract by group, with intervals, from lean cells."""
    cols = ["n", "q", "usd", "v"] + [f"m_{h}" for h in HORIZONS]
    mats, groups = _cluster_matrix(cells, cluster, by, cols)
    w = _boot_weights(mats["q"].shape[0])
    tot = {c: mats[c].sum(0) for c in cols}
    bq = w @ mats["q"]
    out = pd.DataFrame({"group": groups, "fills": tot["n"], "contracts": tot["q"], "usd": tot["usd"]})

    def add(name: str, num: np.ndarray, bnum: np.ndarray) -> None:
        out[name] = 100 * num / tot["q"]
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = 100 * bnum / bq
        out[f"{name}_lo"] = np.nanpercentile(draws, 2.5, axis=0)
        out[f"{name}_hi"] = np.nanpercentile(draws, 97.5, axis=0)

    add("value", tot["v"], w @ mats["v"])
    for h in HORIZONS:
        add(f"markout_{h}", tot[f"m_{h}"], w @ mats[f"m_{h}"])
    return out.copy()


def volume_table(rc: pd.DataFrame) -> pd.DataFrame:
    """Markout by past volume (powers of ten) and sign of the past profit, with intervals.

    Rows for the takers with a record, by band of past volume and by whether the past profit
    is a gain of 1,000 dollars or more, a loss of 1,000 dollars or more, or in between. One
    further row holds the takers without a record.
    """
    lows = [low for _, low in VOLUME_DECADES]
    decade = np.select([rc.vb >= low for low in reversed(lows)], list(reversed(range(len(lows)))), default=0)
    key = np.where(rc.grp == "new", "none", pd.Series(decade, index=rc.index).astype(str) + "_" + rc.sgn)
    t = level_table(rc.assign(cell=key), "cell")
    t["share_contracts"] = t["contracts"] / t["contracts"].sum()
    t["share_usd"] = t["usd"] / t["usd"].sum()
    return t


def size_table(rc: pd.DataFrame) -> pd.DataFrame:
    """Markout by order size for the top group and the first group, and the gap between them."""
    rows = []
    for b, (label, _) in enumerate(ORDER_BANDS):
        c = rc[(rc.sb == b) & rc.grp.isin(["gain_big", "new"])]
        if c.empty or c.grp.nunique() < 2:
            continue
        lv = level_table(c, "grp").set_index("group")
        gap = spread_test(c, "grp", "gain_big", "new")
        row: dict = {"band": label}
        for g, name in (("gain_big", "top"), ("new", "first")):
            row[f"share_{name}"] = lv.loc[g, "contracts"] / rc.loc[rc.grp == g, "q"].sum()
            for col in ["markout_1m", "markout_1h", "markout_1d", "value"]:
                row[f"{name}_{col}"] = lv.loc[g, col]
        for col in ["markout_1m", "markout_1h", "markout_1d", "value"]:
            row[f"gap_{col}"] = gap[col]["diff"]
            row[f"gap_{col}_lo"] = gap[col]["lo"]
            row[f"gap_{col}_hi"] = gap[col]["hi"]
        rows.append(row)
    return pd.DataFrame(rows)


def volume_and_size_tests(rc: pd.DataFrame) -> dict:
    """Comparisons that hold past volume, the sign of the record or order size fixed.

    samevol*    past profit with past volume held fixed: takers with past gains of 1,000 dollars
                or more against takers with past losses of 1,000 dollars or more, within the
                same event and band of past volume.
    samesign*   past volume with the sign of the record held fixed: among the same takers, those
                with a past volume of one million dollars or more ("heavy") against those with
                less ("light"), within the same event and sign. ``samesignloss`` keeps the
                takers with past losses only.
    topsamevol  the top group against all other takers with a record, same event and band of
                past volume.
    size        the top group against the first group within the same event and band of order
                size.
    heavy       takers with a record and a past volume of one million dollars or more against
                the takers without a record, within the same event. ``heavyloss`` keeps those of
                them with a past loss.

    The variants of the first two comparisons are those of the gap between the top group and
    the first group. All comparisons use ``matched_gap``.
    """
    out: dict = {}
    rec = rc[rc.grp != "new"]
    signed = rec[rec.sgn.isin(["gain", "loss"])]
    signed = signed.assign(vol=np.where(signed.vb >= HEAVY_BAND, "heavy", "light"))

    def both(
        name: str, mask: pd.Series | None = None, extra: list[str] | None = None, cluster: str = "event_id"
    ) -> None:
        """One variant of the two comparisons. ``mask`` selects fills, ``extra`` adds to the cell."""
        r, s = (rec, signed) if mask is None else (rec[mask.loc[rec.index]], signed[mask.loc[signed.index]])
        tag = "event" if cluster == "event_id" else "day"
        out[f"spread_samevol{name}_{tag}"] = matched_gap(r, ["vb", *(extra or [])], "sgn", "gain", "loss", cluster)
        out[f"spread_samesign{name}_{tag}"] = matched_gap(s, ["sgn", *(extra or [])], "vol", "heavy", "light", cluster)

    both("")
    both("nofollow", rc.nofollow)
    both("notop", ~rc.top_account)
    both("exq", ~rc.q4)
    both("interior", rc.interior)
    both("size", extra=["sb"])
    both("", cluster="end_day")
    out["spread_samesignloss_event"] = matched_gap(signed[signed.sgn == "loss"], [], "vol", "heavy", "light")
    top = rec.assign(tg=np.where(rec.grp == "gain_big", "top", "rest"))
    out["spread_topsamevol_event"] = matched_gap(top, ["vb"], "tg", "top", "rest")
    out["spread_size_event"] = matched_gap(rc, ["sb"], "grp", "gain_big", "new")
    heavy = rc.vb >= HEAVY_BAND
    act = np.where(rc.grp == "new", "new", np.where(heavy, "heavy", "light"))
    out["spread_heavy_event"] = matched_gap(rc.assign(act=act), [], "act", "heavy", "new")
    act = np.where(rc.grp == "new", "new", np.where(heavy & (rc.sgn == "loss"), "heavyloss", "other"))
    out["spread_heavyloss_event"] = matched_gap(rc.assign(act=act), [], "act", "heavyloss", "new")
    # Where the contracts of the groups sit, for the text: shares by past volume.
    q = rc.groupby("grp")["q"].sum()
    qh = rc[heavy].groupby("grp")["q"].sum()
    out["volume_shares"] = {
        "top_heavy": float(qh.get("gain_big", 0.0) / q["gain_big"]) if "gain_big" in q else 0.0,
        "loss_big_heavy": float(qh.get("loss_big", 0.0) / q["loss_big"]) if "loss_big" in q else 0.0,
        "heavy_of_sample": float(rc.loc[heavy & (rc.grp != "new"), "q"].sum() / rc["q"].sum()),
        "heavy_loss_of_sample": float(rc.loc[heavy & (rc.sgn == "loss"), "q"].sum() / rc["q"].sum()),
        "gain_of_sample": float(rc.loc[rc.sgn == "gain", "q"].sum() / rc["q"].sum()),
        "loss_of_sample": float(rc.loc[rc.sgn == "loss", "q"].sum() / rc["q"].sum()),
    }
    return {k: v for k, v in out.items() if v}


def taker_counts(key: str) -> dict:
    """Takers per group, and how much of the top group's volume its largest accounts carry.

    A taker counts in every group in which it has at least one fill, because the record of
    a taker changes over time.
    """
    con = _con()
    panel = LETTER_DIR / f"panel_{key}.parquet"
    by_group = con.execute(
        f"SELECT {RECORD_CASE} AS grp, COUNT(DISTINCT taker) AS takers FROM read_parquet('{panel}') GROUP BY 1 ORDER BY 1"
    ).df()
    out: dict = {"by_record": {g: int(n) for g, n in zip(by_group.grp, by_group.takers)}}
    labels = LETTER_DIR / f"typology_labels_{key}.parquet"
    if labels.exists():
        by_label = con.execute(
            f"""
            SELECT COALESCE(lab.label, 'inactive') AS label, COUNT(DISTINCT p.taker) AS takers
            FROM read_parquet('{panel}') p LEFT JOIN read_parquet('{labels}') lab ON p.taker = lab.taker
            GROUP BY 1 ORDER BY 1
            """
        ).df()
        out["by_outcome"] = {g: int(n) for g, n in zip(by_label.label, by_label.takers)}
    usd = con.execute(
        f"""
        SELECT SUM(ABS(s) * p) AS usd FROM read_parquet('{panel}')
        WHERE ({RECORD_CASE}) = 'gain_big' GROUP BY taker ORDER BY usd DESC
        """
    ).df()["usd"]
    out["top_group_share_largest_accounts"] = float(usd.head(TOP_ACCOUNTS).sum() / usd.sum()) if len(usd) else 0.0
    out["top_group_accounts"] = int(len(usd))
    return out


def composition(cells: pd.DataFrame) -> dict:
    """What the sample holds besides trading long before an outcome is known.

    ``last_day`` describes the fills made within one day before the last fill of their
    market. The sample rule cuts at the scheduled end, so the last day of trading stays in
    the sample wherever a market stops trading before its scheduled end. ``election``
    describes the markets that end between October 2024 and January 2025.
    """
    av = cells["av"].sum()
    out = {}
    for name, flag in (("last_day", cells.last_day), ("election", cells.q4)):
        c = cells[flag]
        out[name] = {
            "share_fills": float(c["n"].sum() / cells["n"].sum()),
            "share_usd": float(c["usd"].sum() / cells["usd"].sum()),
            "share_gross_value": float(c["av"].sum() / av),
            # points of the share delivered within one day that these fills carry
            "delivered_1d_points": float(c["dm_1d"].sum() / av),
            # the share delivered within one day among these fills alone
            "delivered_1d_within": float(c["dm_1d"].sum() / c["av"].sum()) if c["av"].sum() else 0.0,
        }
    return out


def price_pattern(key: str, horizon: str = "1d") -> pd.DataFrame:
    """Price at the horizon against the outcome, by band of that price.

    For every band: the number of contracts, their average price at the horizon and the
    share that resolves to one, both in cents and weighted by contracts, and the
    difference between the two with an interval from resampling events. Reported for all
    markets and without the markets that end in the months of the U.S. election of 2024,
    because in those months one outcome decides the middle of the price range.
    """
    con = _con()
    panel = LETTER_DIR / f"panel_{key}.parquet"
    band = "CASE " + " ".join(f"WHEN p_{horizon} < {hi} THEN {i}" for i, (_, _, hi) in enumerate(PRICE_BANDS)) + " END"
    ev = con.execute(
        f"""
        SELECT event_id, {band} AS band,
               (t_end BETWEEN {Q4_START_BLOCK} AND {Q4_END_BLOCK}) AS q4,
               SUM(ABS(s)) AS q, SUM(ABS(s) * y) AS qy, SUM(ABS(s) * p_{horizon}) AS qp
        FROM read_parquet('{panel}')
        WHERE block_number + {HORIZON_BLOCKS[horizon]} <= t_public
        GROUP BY ALL
        """
    ).df()
    rows = []
    for sample, df in (("all", ev), ("exq4", ev[~ev.q4])):
        mats, bands = _cluster_matrix(df, "event_id", "band", ["q", "qy", "qp"])
        w = _boot_weights(mats["q"].shape[0])
        bq = w @ mats["q"]
        draws = 100 * (w @ (mats["qy"] - mats["qp"])) / bq
        for j, b in enumerate(bands):
            q = mats["q"][:, j].sum()
            rows.append(
                {
                    "sample": sample,
                    "band": PRICE_BANDS[int(b)][0],
                    "contracts": q,
                    "events": int((mats["q"][:, j] > 0).sum()),
                    "price": 100 * mats["qp"][:, j].sum() / q,
                    "outcome": 100 * mats["qy"][:, j].sum() / q,
                    "diff": 100 * (mats["qy"][:, j].sum() - mats["qp"][:, j].sum()) / q,
                    "diff_lo": float(np.percentile(draws[:, j], 2.5)),
                    "diff_hi": float(np.percentile(draws[:, j], 97.5)),
                }
            )
    return pd.DataFrame(rows)


def agreement_table(key: str, min_fills: int = 10) -> pd.DataFrame:
    """How well the markout of an investor at each horizon agrees with the value at resolution."""
    from scipy.stats import spearmanr

    con = _con()
    panel = LETTER_DIR / f"panel_{key}.parquet"
    sums = ", ".join(f"SUM(s * (p_{h} - p)) AS m_{h}" for h in HORIZONS)
    inv = con.execute(
        f"SELECT taker, COUNT(*) AS n, SUM(s * (y - p)) AS v, {sums} "
        f"FROM read_parquet('{panel}') GROUP BY taker HAVING COUNT(*) >= {min_fills}"
    ).df()
    rows = []
    for h in HORIZONS:
        x, y = inv[f"m_{h}"], inv["v"]
        nz = (x != 0) & (y != 0)
        rows.append(
            {
                "horizon": h,
                "investors": len(inv),
                "spearman": float(spearmanr(x, y).correlation),
                "same_sign": float((np.sign(x[nz]) == np.sign(y[nz])).mean()),
            }
        )
    return pd.DataFrame(rows)


def run(key: str) -> dict:
    cells = build_cells(key)
    out: dict = {"category": CATEGORIES[key]}
    con = _con()
    panel = LETTER_DIR / f"panel_{key}.parquet"
    n = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT market_id), COUNT(DISTINCT event_id), COUNT(DISTINCT taker), "
        f"SUM(ABS(s) * p), SUM(ABS(s)) FROM read_parquet('{panel}')"
    ).fetchone()
    out["sample"] = {
        "fills": int(n[0]),
        "markets": int(n[1]),
        "events": int(n[2]),
        "takers": int(n[3]),
        "usd": float(n[4]),
        "contracts": float(n[5]),
    }
    variants = {
        "main": cells,
        "nofollow": cells[cells.nofollow],
        "interior": cells[cells.interior],
        "exq4": cells[~cells.q4],
        "notop": cells[~cells.top_account],
    }
    out["takers"] = taker_counts(key)
    out["composition"] = composition(cells)
    out["spread_ownfree_event"] = own_free_gap(key, "event_id")
    out["spread_within_event"] = within_market_day_gap(key)
    rc = build_record_cells(key)
    out.update(volume_and_size_tests(rc))
    volume_table(rc).to_csv(OUTPUT_DIR / f"by_volume_{key}.csv", index=False)
    size_table(rc).to_csv(OUTPUT_DIR / f"by_size_{key}.csv", index=False)
    for name, c in variants.items():
        if len(c) == 0:
            continue
        for cluster in ("event_id", "end_day"):
            tag = f"{name}_{'event' if cluster == 'event_id' else 'day'}"
            all_fills_table(c, cluster).to_csv(OUTPUT_DIR / f"term_structure_{key}_{tag}.csv", index=False)
            group_table(c, "grp", cluster).to_csv(OUTPUT_DIR / f"by_record_{key}_{tag}.csv", index=False)
            out[f"spread_{tag}"] = spread_test(c, "grp", "gain_big", "new", cluster)
    if (cells.label != "none").any():
        group_table(cells, "label", "event_id").to_csv(OUTPUT_DIR / f"by_outcome_{key}_main_event.csv", index=False)
    agreement_table(key).to_csv(OUTPUT_DIR / f"agreement_{key}.csv", index=False)
    price_pattern(key).to_csv(OUTPUT_DIR / f"price_pattern_{key}.csv", index=False)
    (OUTPUT_DIR / f"summary_{key}.json").write_text(json.dumps(out, indent=1))
    return out


# Groups formed on accuracy over the whole sample, among takers with ten fills or more:
# accuracy is the share of fills on the side of the outcome.
ACCURACY_MIN_FILLS = 10
ACCURACY_TOP_QUANTILE = 0.90  # "high" volume and "high" value per fill mean the top decile
ACCURACY_LOW = 0.50
ACCURACY_HIGH = 0.60


def accuracy_groups(df: pd.DataFrame) -> pd.Series:
    """Group of every taker by accuracy, dollar volume and average absolute value per fill.

    ``df`` holds one row per taker with the columns ``volume``, ``value_per_fill`` and
    ``accuracy``. "Market Maker": accuracy below 50 percent and a dollar volume in the top
    decile. "Informed": accuracy above 60 percent and an average absolute value per fill
    in the top decile. "Noise": all other takers. The names are those of the doctoral
    thesis on which the paper is based.
    """
    high_volume = df["volume"] >= df["volume"].quantile(ACCURACY_TOP_QUANTILE)
    high_value = df["value_per_fill"] >= df["value_per_fill"].quantile(ACCURACY_TOP_QUANTILE)
    is_mm = high_volume & (df["accuracy"] < ACCURACY_LOW)
    is_informed = high_value & (df["accuracy"] > ACCURACY_HIGH) & ~is_mm
    out = pd.Series("Noise", index=df.index, dtype="object")
    out[is_mm] = "Market Maker"
    out[is_informed] = "Informed"
    return out


def typology_labels(key: str = "politics") -> None:
    """Write the group of every taker with ten fills or more (see ``accuracy_groups``)."""
    slug = {"politics": "politics_elections", "sports": "sports", "crypto": "crypto_web3"}[key]
    path = INTERMEDIATE / f"address_corrective_impact_{slug}.parquet"
    df = pd.read_parquet(path)
    df = df[(df.n_trades >= ACCURACY_MIN_FILLS) & ((df.n_correct + df.n_incorrect) > 0)].copy()
    df["volume"] = df["total_volume_usd"]
    df["value_per_fill"] = df["sum_abs_ci_eom"] / df["n_trades"]
    df["accuracy"] = df["n_correct"] / (df["n_correct"] + df["n_incorrect"])
    df["label"] = accuracy_groups(df)
    df[["taker", "label"]].to_parquet(LETTER_DIR / f"typology_labels_{key}.parquet")
    print(df.label.value_counts().to_string())


if __name__ == "__main__":
    for k in sys.argv[1:] or ["politics"]:
        typology_labels(k)
        print(json.dumps(run(k)["sample"], indent=1))
