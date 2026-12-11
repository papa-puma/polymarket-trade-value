"""Shared microstructure utilities.

Centralises idioms used across the price-discovery builders and analyses:

* Constants (block-bucket size, resolution threshold, standard horizons)
* Python helpers for resolution classification and corrective-impact arithmetic
* SQL fragments (returned as strings) for use inside DuckDB queries:
    - the CASE classifier that maps a market's question text to a category
    - signed-size and YES-token-price expressions over the CTF trades schema
    - bucketed block->timestamp lookup table

Callers open their own DuckDB connection and embed the returned SQL fragments
into their queries. Pure-Python helpers operate on scalars / pandas series.
"""

from __future__ import annotations

import json
import math
from datetime import timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Bucket size for approximate block->timestamp joins (10800 blocks ~ 6 hours
# at 2 sec/block).
BLOCK_BUCKET_SIZE = 10800

# Polygon block time. Used for trade-level horizon computations when no exact
# timestamp join is available.
APPROX_SECONDS_PER_BLOCK = 2

# A market is treated as resolved when one outcome price closes above this
# threshold and the complementary outcome closes below (1 - threshold).
RESOLUTION_THRESHOLD = 0.99

# Standard horizons for trade-level price measures. Downstream builders may
# select a subset.
HORIZONS: dict[str, timedelta] = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "1h": timedelta(hours=1),
    "1d": timedelta(days=1),
}


# Polymarket settlement contracts: the CTF Exchange and NegRisk CTF
# Exchange (verified at src/indexers/polymarket/blockchain.py).
#
# Emission semantics (verified against the deployed Solidity, which is
# byte-identical to github.com/Polymarket/ctf-exchange Trading.sol):
# matchOrders(takerOrder, makerOrders[]) emits N+1 OrderFilled events.
# Each of the N maker legs carries maker = the passive maker's wallet
# and taker = the AGGRESSOR's wallet (takerOrder.maker), with amounts
# and asset ids from the maker order's perspective. The final summary
# leg carries maker = the AGGRESSOR's wallet and taker = the exchange
# contract itself, with amounts from the taker order's perspective.
# This holds for all match types (COMPLEMENTARY, MINT, MERGE) on both
# venues; the contracts never appear in the maker field.
#
# Therefore: contract-as-taker rows are per-call aggregate DUPLICATES
# of the maker legs and must be excluded from taker-side aggregations
# (double counting) AND from maker-side aggregations (their maker
# field is the aggressor, not a resting party). Their prints stay in
# the price chain (p_pre/p_post): on MINT/MERGE matches the summary
# row is the only print in the taker-side token (the maker leg prints
# on the complement token), and CPC credits those prints to the maker
# field, which is the aggressor.
POLYMARKET_CTF_EXCHANGE = "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e"
POLYMARKET_NEGRISK_CTF_EXCHANGE = "0xc5d563a36ae78145c45a50134d48a1215220f80a"
POLYMARKET_EXCHANGE_CONTRACTS: frozenset[str] = frozenset({POLYMARKET_CTF_EXCHANGE, POLYMARKET_NEGRISK_CTF_EXCHANGE})


def exchange_contract_exclusion_sql(column: str) -> str:
    """SQL predicate that drops rows where ``column`` is a settlement contract.

    Used in WHERE clauses on the trade-features and address-level
    aggregation queries to exclude Polymarket's exchange contracts.

    Args:
        column: fully-qualified column reference (e.g. ``tf.taker``).
    """
    addrs = ", ".join(f"'{a}'" for a in sorted(POLYMARKET_EXCHANGE_CONTRACTS))
    return f"lower({column}) NOT IN ({addrs})"


# ---------------------------------------------------------------------------
# Python helpers
# ---------------------------------------------------------------------------


def parse_resolved_outcome(outcome_prices_json: str | None) -> int | None:
    """Return 0 or 1 if the market resolved unambiguously, else None.

    Reads the 2-element JSON-encoded `outcome_prices` field stored in the
    Polymarket markets parquet. A market is resolved if one outcome's price
    closes above ``RESOLUTION_THRESHOLD`` and the other below
    ``1 - RESOLUTION_THRESHOLD``. The returned value is the index of the
    winning outcome (0 or 1).

    Args:
        outcome_prices_json: JSON string ``"[p0, p1]"`` or ``None``.

    Returns:
        0 if outcome 0 won, 1 if outcome 1 won, ``None`` if not resolved
        or malformed.
    """
    if not outcome_prices_json:
        return None
    try:
        prices = json.loads(outcome_prices_json)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(prices, list) or len(prices) != 2:
        return None
    try:
        p0, p1 = float(prices[0]), float(prices[1])
    except (ValueError, TypeError):
        return None
    lo = 1.0 - RESOLUTION_THRESHOLD
    if p0 > RESOLUTION_THRESHOLD and p1 < lo:
        return 0
    if p0 < lo and p1 > RESOLUTION_THRESHOLD:
        return 1
    return None


def corrective_impact(
    p_pre: float,
    p_post: float,
    outcome: int,
    signed_size: float,
) -> float:
    """Per-trade resolution-anchored corrective impact.

    .. math::
        \\mathrm{CI} = s \\cdot |p^+ - p^-| \\cdot \\mathrm{sgn}(y - p^-)

    The sign is governed by ``sgn(s) * sgn(y - p_pre)``: positive when the
    trader's direction matched the direction toward the eventual outcome
    (a buy when y > p_pre, a sell when y < p_pre). The magnitude is
    ``|s| * |p_post - p_pre|``: the absolute price displacement at horizon
    h scaled by the trade size, regardless of which way the price moved.

    Args:
        p_pre: YES-token mid price immediately before the trade, in [0, 1].
        p_post: YES-token mid price ``h`` later, in [0, 1].
        outcome: Realised binary resolution of the YES token (0 or 1).
        signed_size: Signed taker size in token units (positive = buy).

    Returns:
        The corrective-impact contribution of this trade at horizon ``h``.
    """
    if outcome == p_pre:
        return 0.0
    direction = math.copysign(1.0, outcome - p_pre)
    return signed_size * abs(p_post - p_pre) * direction


def realized_corrective_impact(
    p_pre: float,
    p_post: float,
    signed_size: float,
) -> float:
    """Per-trade realized corrective impact at horizon h.

    .. math::
        \\mathrm{RCI}(h) = s \\cdot (p^+(h) - p^-)

    The dollar value of the realized price move from just before the trade
    to ``h`` blocks after it, signed by the trade's direction: a markout.
    A trade that moves the price by nothing earns zero. Together with
    :func:`convergence_residual` it decomposes the mark-to-resolution
    profit exactly: ``ci_eom = rci(h) + cr(h)`` at every horizon.

    Args:
        p_pre: previous print on the traded token, in [0, 1].
        p_post: prevailing price ``h`` blocks after the trade
            (``COALESCE(p_post_h, price)`` -- the last print stands when no
            trade lands in the window).
        signed_size: Signed taker size in token units (positive = buy).

    Returns:
        The realized-impact component of the trade's corrective impact.
    """
    return signed_size * (p_post - p_pre)


def convergence_residual(
    p_post: float,
    outcome: int,
    signed_size: float,
) -> float:
    """Per-trade convergence residual at horizon h.

    .. math::
        \\mathrm{CR}(h) = s \\cdot (y - p^+(h))

    The part of the mark-to-resolution profit delivered by price movement
    *after* the impact window: anticipation of later news, or luck.
    Complements :func:`realized_corrective_impact` in the exact identity
    ``ci_eom = rci(h) + cr(h)``.

    Args:
        p_post: prevailing price ``h`` blocks after the trade.
        outcome: Realised binary resolution of the traded token (0 or 1).
        signed_size: Signed taker size in token units (positive = buy).

    Returns:
        The convergence-residual component of the trade's corrective impact.
    """
    return signed_size * (outcome - p_post)


def corrective_price_contribution(
    p_pre: float,
    price: float,
    outcome: int,
) -> float:
    """Per-trade corrective price contribution.

    .. math::
        \\mathrm{CPC} = (2y - 1) \\cdot (p - p^-)

    The reduction in the token price's distance to its resolution value
    delivered by this trade's own print (positive = moved the price toward
    the outcome). Because consecutive prints chain, CPC telescopes exactly
    within a token: the sum over a token's trades equals
    ``(2y - 1) * (p_last - p_first)``, the token's total realized
    convergence -- so address-level contributions exhaust each token's
    price discovery by construction (Barclay-Warner 1993 weighted price
    contribution, adapted to a resolution anchor). Does not depend on the
    trade's size or side.

    Args:
        p_pre: previous print on the traded token, in [0, 1].
        price: execution price of this trade, in [0, 1].
        outcome: Realised binary resolution of the traded token (0 or 1).

    Returns:
        The trade's own-print contribution to the token's convergence,
        in price (probability) units.
    """
    return (2.0 * outcome - 1.0) * (price - p_pre)


def realized_corrective_impact_sql(prefix: str = "tf.", horizon: str = "1h") -> str:
    """SQL fragment for :func:`realized_corrective_impact` on trade_features.

    Uses the price-stands convention ``COALESCE(p_post_h, price)`` for the
    prevailing price at the horizon. NULL ``p_pre`` (each token's first
    trade) propagates to NULL, matching ``ci_eom`` semantics.

    Args:
        prefix: table alias prefix (e.g. ``"tf."``).
        horizon: one of the trade_features horizon labels (1m/5m/1h/1d).
    """
    return f"{prefix}signed_size * (COALESCE({prefix}p_post_{horizon}, {prefix}price) - {prefix}p_pre)"


def convergence_residual_sql(prefix: str = "tf.", horizon: str = "1h") -> str:
    """SQL fragment for :func:`convergence_residual` on trade_features.

    Args:
        prefix: table alias prefix (e.g. ``"tf."``).
        horizon: one of the trade_features horizon labels (1m/5m/1h/1d).
    """
    return (
        f"{prefix}signed_size * (CAST({prefix}outcome AS DOUBLE) - COALESCE({prefix}p_post_{horizon}, {prefix}price))"
    )


def corrective_price_contribution_sql(prefix: str = "tf.") -> str:
    """SQL fragment for :func:`corrective_price_contribution` on trade_features.

    Args:
        prefix: table alias prefix (e.g. ``"tf."``).
    """
    return f"(2.0 * CAST({prefix}outcome AS DOUBLE) - 1.0) * ({prefix}price - {prefix}p_pre)"


# ---------------------------------------------------------------------------
# SQL fragments (return strings; caller embeds into DuckDB queries)
# ---------------------------------------------------------------------------


# Per-category keyword lists. The same vocabulary feeds both the legacy
# argmax CASE classifier (``category_sql_case``) and the score-based
# multi-field classifier (``category_score_sql``). Patterns are matched
# against ``LOWER(COALESCE(col, ''))`` via SQL ``LIKE '%kw%'``; leading or
# trailing spaces inside the pattern guard against false positives
# (e.g. `` vote`` does not match "promote").
KEYWORDS: dict[str, list[str]] = {
    "Politics & Elections": [
        "election",
        "president",
        "senator",
        "congress",
        "parliament",
        "inaugur",
        "governor",
        "mayor",
        "prime minister",
        "chancellor",
        "republican",
        "democrat",
        "shutdown",
        "legislation",
        "ballot",
        " vote",
        "impeach",
        "cabinet",
        # Expanded keyword set:
        "supreme court",
        "scotus",
        "judicial",
        "confirmation hearing",
        "nominee",
        "executive order",
        " veto",
        "pardon",
        "caucus",
        " primary ",
        " dnc",
        " rnc",
        "polit",
        "tariff",
    ],
    "Sports": [
        "nba",
        "nfl",
        "mlb",
        "nhl",
        "super bowl",
        "world cup",
        "champions league",
        "premier league",
        "la liga",
        "bundesliga",
        "serie a",
        "wimbledon",
        "olympics",
        " ufc",
        "championship",
        "playoff",
        "fifa",
        "uefa",
        " golf",
        " tennis",
        "stanley cup",
        "world series",
        "march madness",
        "ncaa",
        " boxing",
        "grand prix",
        "drivers champ",
        "eastern conference",
        "western conference",
        "esport",
        "league of legends",
        "formula 1",
        # Expanded keyword set:
        " epl",
        " mls",
        "wnba",
        "cricket",
        "rugby",
        " f1 ",
        " pga",
        " atp",
        " wta",
        " mma",
        "nascar",
    ],
    "Crypto & Web3": [
        "bitcoin",
        " btc",
        "ethereum",
        "solana",
        " eth ",
        " sol ",
        "crypto",
        "defi",
        "blockchain",
        "coinbase",
        "binance",
        " nft",
        " doge",
        " xrp",
        "altcoin",
        " web3",
        "market cap",
        # Expanded keyword set:
        " dao",
        "governance",
        "airdrop",
        "staking",
        "validator",
        "rollup",
        " l2 ",
        " zk ",
        " tvl",
        "tokenomics",
        " dex",
        " cex",
    ],
    # tariff moved to Politics; Finance keeps macro/markets vocabulary.
    "Finance & Economics": [
        "federal reserve",
        " fed ",
        "interest rate",
        " gdp",
        "inflation",
        "unemployment",
        "recession",
        "s&p",
        "nasdaq",
        " bps",
        "basis point",
        "trade war",
        " ipo",
        "stock market",
        "dow jones",
        # Expanded keyword set:
        " cpi",
        " pce",
        "treasury yield",
        " bond ",
        "m&a",
        "merger",
        "acquisition",
        "earnings",
        "fomc",
        " nfp",
        "russell",
    ],
    "Geopolitics": [
        " war",
        "ukraine",
        "russia",
        "israel",
        "gaza",
        "nato",
        "nuclear",
        "ceasefire",
        " iran",
        "north korea",
        "taiwan",
        "sanctions",
        "geopolit",
        # Expanded keyword set:
        " coup",
        "regime",
        "summit",
        " unsc",
        "sanction",
        "embargo",
        "houthi",
        "hezbollah",
        "hamas",
        "border",
    ],
    "Science & Technology": [
        "openai",
        " gpt",
        "chatgpt",
        "artificial intelligence",
        "spacex",
        "nasa",
        "rocket launch",
        "machine learning",
        "large language",
        # Expanded keyword set (incl. public-health):
        "vaccine",
        "pandemic",
        "clinical trial",
        " fda",
        " mrna",
        " cdc",
        "climate",
        "temperature record",
        "hurricane",
        "earthquake",
        "eclipse",
        " mars",
        " moon",
        "quantum",
        "apple event",
        "boeing",
        "lawsuit",
        "patent",
    ],
    # New 8th category. Absorbs the long tail of celebrity / awards /
    # entertainment markets that previously fell through to "Other".
    "Entertainment & Culture": [
        "movie",
        "box office",
        "oscar",
        " emmy",
        "grammy",
        "taylor swift",
        "kardashian",
        "kanye",
        " drake ",
        "divorce",
        "engagement",
        "netflix top",
        "billboard",
        " album",
        " tour ",
    ],
}


# Tiebreak chain: when two categories tie on score, the category earlier
# in this list wins. "Other" is the implicit default when all scores are
# zero.
CATEGORY_PRIORITY: list[str] = [
    "Politics & Elections",
    "Geopolitics",
    "Finance & Economics",
    "Crypto & Web3",
    "Sports",
    "Science & Technology",
    "Entertainment & Culture",
]

ALL_CATEGORIES: list[str] = CATEGORY_PRIORITY + ["Other"]


def _category_slug(category: str) -> str:
    """Stable column-name slug for a category label.

    "Politics & Elections" -> "politics_elections", etc.
    """
    return category.lower().replace(" & ", "_").replace(" ", "_")


def category_sql_case(question_col: str = "question") -> str:
    """SQL CASE expression mapping a market's question text to a category.

    Backward-compatible single-field argmax classifier driven by
    ``KEYWORDS`` and ``CATEGORY_PRIORITY``. The branches are evaluated in
    priority order, so the first category whose keyword set matches wins.
    For multi-field score-based classification, see ``category_score_sql``.

    Args:
        question_col: Name of the column to classify. Default ``"question"``.

    Returns:
        A SQL expression (no surrounding parentheses) suitable for use in
        SELECT and GROUP BY clauses. The output domain is
        ``ALL_CATEGORIES`` (8 categories including "Other").
    """
    q = f"LOWER(COALESCE({question_col}, ''))"
    branches = []
    for category in CATEGORY_PRIORITY:
        like_clauses = "\n          OR ".join(
            f"{q} LIKE '%{kw.replace(chr(39), chr(39) * 2)}%'" for kw in KEYWORDS[category]
        )
        branches.append(f"WHEN {like_clauses}\n        THEN '{category}'")
    branches_sql = "\n\n        ".join(branches)
    return f"""
    CASE
        {branches_sql}

        ELSE 'Other'
    END
    """


def category_score_sql(text_cols: dict[str, float] | None = None) -> str:
    """SQL fragment emitting one numeric score column per non-Other category.

    For each (category, field, keyword) triple, contributes ``field_weight``
    to ``score_<slug>`` if ``LOWER(COALESCE(field, ''))`` LIKE ``'%kw%'``.
    The sum across keywords and fields is the per-category score.

    Caller wraps in a CTE; downstream Python (``classify_scores``)
    computes the argmax + tiebreak + runner-up over the emitted columns.
    Higher field weight = stronger signal: ``question`` is short and
    on-topic, ``slug`` is the human-curated kebab string Polymarket uses
    for routing (high precision), ``description`` is verbose and noisier.

    Args:
        text_cols: Mapping of column name to field weight. The columns
            must exist in the surrounding query (project them as NULLs
            first if they are not present in the source). Defaults to
            ``{"question": 3.0, "slug": 2.0, "description": 1.0}``.

    Returns:
        A comma-separated SQL fragment of the form
        ``"(...) AS score_politics_elections, (...) AS score_sports, ..."``.
        One column per category in ``CATEGORY_PRIORITY``; ``Other`` is
        derived later as the implicit default.
    """
    if text_cols is None:
        text_cols = {"question": 3.0, "slug": 2.0, "description": 1.0}

    parts: list[str] = []
    for category in CATEGORY_PRIORITY:
        keywords = KEYWORDS[category]
        terms: list[str] = []
        for col_name, weight in text_cols.items():
            col_expr = f"LOWER(COALESCE({col_name}, ''))"
            for kw in keywords:
                kw_escaped = kw.replace("'", "''")
                terms.append(f"CASE WHEN {col_expr} LIKE '%{kw_escaped}%' THEN {weight} ELSE 0 END")
        score_expr = "(\n            " + "\n          + ".join(terms) + "\n        )"
        parts.append(f"{score_expr} AS score_{_category_slug(category)}")

    return ",\n        ".join(parts)


def classify_scores(scores_df):  # type: ignore[no-untyped-def]
    """Pick the winning category from a DataFrame of per-category scores.

    Expects the DataFrame to have one column per category in
    ``CATEGORY_PRIORITY``, named ``score_<slug>``. Returns a new DataFrame
    (same row order, no index reset) with columns:

    * ``category`` -- argmax category, with ``Other`` when all scores are
      zero. Ties are broken by ``CATEGORY_PRIORITY`` order via a tiny
      priority epsilon (1e-9 spacing) that cannot override real keyword
      hits (smallest hit contributes >= 1.0).
    * ``category_score`` -- the raw winning score (no priority epsilon).
    * ``category_runner_up`` -- second-best category, ``Other`` if its
      raw score is zero.
    * ``category_runner_up_score`` -- raw runner-up score.
    * ``classifier_tier`` -- always ``"sql"`` for this entrypoint; the
      future LR-fallback path will set it to ``"lr"`` or ``"fallback"``.
    """
    import numpy as np
    import pandas as pd

    score_cols = [f"score_{_category_slug(c)}" for c in CATEGORY_PRIORITY]
    scores = scores_df[score_cols].to_numpy(dtype=float)
    n_rows, n_cats = scores.shape

    # Priority epsilon: 1e-9 per category, decreasing with priority. Far
    # smaller than the smallest keyword-hit contribution so it only acts
    # on exact ties.
    priority_boost = np.array([(n_cats - i) * 1e-9 for i in range(n_cats)], dtype=float)
    adjusted = scores + priority_boost

    top1_idx = adjusted.argmax(axis=1)
    row_idx = np.arange(n_rows)
    top1_score_raw = scores[row_idx, top1_idx]

    adj2 = adjusted.copy()
    adj2[row_idx, top1_idx] = -np.inf
    top2_idx = adj2.argmax(axis=1)
    top2_score_raw = scores[row_idx, top2_idx]

    cat_array = np.array(CATEGORY_PRIORITY)
    top1_categories = cat_array[top1_idx]
    top2_categories = cat_array[top2_idx]

    other_mask = top1_score_raw <= 0
    final_categories = np.where(other_mask, "Other", top1_categories)
    final_scores = np.where(other_mask, 0.0, top1_score_raw)

    runner_up_zero = top2_score_raw <= 0
    runner_up = np.where(runner_up_zero | other_mask, "Other", top2_categories)
    runner_up_scores = np.where(runner_up_zero | other_mask, 0.0, top2_score_raw)

    return pd.DataFrame(
        {
            "category": final_categories,
            "category_score": final_scores,
            "category_runner_up": runner_up,
            "category_runner_up_score": runner_up_scores,
            "classifier_tier": "sql",
        },
        index=scores_df.index,
    )


def signed_taker_size_sql(prefix: str = "t.") -> str:
    """SQL expression for taker-side signed token size.

    Convention: positive = taker bought outcome tokens (paid USDC, received
    tokens). Negative = taker sold outcome tokens (delivered tokens, received
    USDC). Magnitude is in token units (raw int / 1e6).

    The CTF Exchange ``OrderFilled`` schema has ``maker_asset_id = '0'`` when
    the maker holds USDC; in that case the maker is the buyer of tokens and
    the taker is the seller. When ``maker_asset_id != '0'`` the maker holds
    tokens and the taker is the buyer.

    Args:
        prefix: Column prefix (e.g. ``"t."`` for an aliased table).

    Returns:
        A SQL expression with type ``DOUBLE``.
    """
    return f"""
        CASE
            WHEN {prefix}maker_asset_id = '0'
                THEN -CAST({prefix}taker_amount AS DOUBLE) / 1e6
            ELSE
                 CAST({prefix}maker_amount AS DOUBLE) / 1e6
        END
    """


def yes_token_price_cents_sql(prefix: str = "t.") -> str:
    """SQL expression for the traded outcome token's price in cents.

    Convention:
    ``price = 100 * usdc_amount / token_amount``. Returns a value in
    [0, 100]. NULL if amounts are zero.

    Args:
        prefix: Column prefix (e.g. ``"t."``).

    Returns:
        A SQL expression with type ``DOUBLE``.
    """
    return f"""
        CASE
            WHEN {prefix}taker_amount > 0 AND {prefix}maker_amount > 0 THEN
                CASE
                    WHEN {prefix}maker_asset_id = '0'
                        THEN 100.0 * CAST({prefix}maker_amount AS DOUBLE) / CAST({prefix}taker_amount AS DOUBLE)
                    ELSE
                         100.0 * CAST({prefix}taker_amount AS DOUBLE) / CAST({prefix}maker_amount AS DOUBLE)
                END
            ELSE NULL
        END
    """


def traded_token_id_sql(prefix: str = "t.") -> str:
    """SQL expression for the outcome-token id traded (i.e. the non-USDC side).

    Returns the ``maker_asset_id`` if it is non-zero, otherwise ``taker_asset_id``.
    """
    return f"CASE WHEN {prefix}maker_asset_id = '0' THEN {prefix}taker_asset_id ELSE {prefix}maker_asset_id END"


def blocks_bucket_lookup_sql(blocks_glob: str | Path, bucket_size: int = BLOCK_BUCKET_SIZE) -> str:
    """SQL ``CREATE TABLE`` statement for a bucketed block->timestamp lookup.

    Bucketing trades exact precision for cheap joins: the resulting table
    has roughly ``num_blocks / bucket_size`` rows. Use this when
    quarterly / daily aggregates are sufficient. For trade-level precision,
    join the raw blocks parquet directly on ``block_number``.

    Args:
        blocks_glob: Glob path to the blocks parquet files.
        bucket_size: Block bucket width. Defaults to ``BLOCK_BUCKET_SIZE``.

    Returns:
        A multi-statement-safe ``CREATE TABLE`` query.
    """
    return f"""
        CREATE OR REPLACE TABLE blocks_bucketed AS
        SELECT
            block_number // {bucket_size}     AS bucket,
            FIRST(timestamp::TIMESTAMP)        AS timestamp
        FROM '{blocks_glob}'
        GROUP BY block_number // {bucket_size}
    """
