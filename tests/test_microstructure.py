"""Unit tests for src/common/microstructure.py."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.common.microstructure import (
    ALL_CATEGORIES,
    BLOCK_BUCKET_SIZE,
    CATEGORY_PRIORITY,
    HORIZONS,
    KEYWORDS,
    RESOLUTION_THRESHOLD,
    _category_slug,
    blocks_bucket_lookup_sql,
    category_score_sql,
    category_sql_case,
    classify_scores,
    corrective_impact,
    parse_resolved_outcome,
    signed_taker_size_sql,
    traded_token_id_sql,
    yes_token_price_cents_sql,
)

# -- parse_resolved_outcome ---------------------------------------------------


def test_parse_resolved_outcome_yes():
    assert parse_resolved_outcome(json.dumps([1.0, 0.0])) == 0


def test_parse_resolved_outcome_no():
    assert parse_resolved_outcome(json.dumps([0.0, 1.0])) == 1


def test_parse_resolved_outcome_unresolved_returns_none():
    # Both prices in the middle: not resolved.
    assert parse_resolved_outcome(json.dumps([0.5, 0.5])) is None
    assert parse_resolved_outcome(json.dumps([0.6, 0.4])) is None


def test_parse_resolved_outcome_threshold_boundary():
    # Just below threshold: still unresolved.
    just_below = RESOLUTION_THRESHOLD - 0.001
    assert parse_resolved_outcome(json.dumps([just_below, 1 - just_below])) is None


def test_parse_resolved_outcome_malformed():
    assert parse_resolved_outcome(None) is None
    assert parse_resolved_outcome("") is None
    assert parse_resolved_outcome("not-json") is None
    assert parse_resolved_outcome(json.dumps([1.0])) is None  # wrong length
    assert parse_resolved_outcome(json.dumps(["not", "numbers"])) is None


# -- corrective_impact --------------------------------------------------------


def test_corrective_impact_buy_correct_direction_positive():
    # Bought at 0.4, price moved up to 0.6, outcome was YES (1).
    # signed_size > 0, p_post > p_pre, sgn(1 - 0.4) = +1 -> CI > 0.
    ci = corrective_impact(p_pre=0.4, p_post=0.6, outcome=1, signed_size=10.0)
    assert ci > 0


def test_corrective_impact_buy_wrong_direction_negative():
    # Bought at 0.4, price moved up to 0.6, outcome was NO (0).
    # signed_size > 0, p_post > p_pre, sgn(0 - 0.4) = -1 -> CI < 0.
    ci = corrective_impact(p_pre=0.4, p_post=0.6, outcome=0, signed_size=10.0)
    assert ci < 0


def test_corrective_impact_sell_correct_direction_positive():
    # Sold at 0.7, price moved down to 0.5, outcome was NO (0).
    # signed_size < 0, p_post < p_pre, sgn(0 - 0.7) = -1 -> CI > 0.
    ci = corrective_impact(p_pre=0.7, p_post=0.5, outcome=0, signed_size=-10.0)
    assert ci > 0


def test_corrective_impact_zero_when_no_move():
    ci = corrective_impact(p_pre=0.4, p_post=0.4, outcome=1, signed_size=10.0)
    assert ci == 0.0


# -- SQL fragment builders ----------------------------------------------------


def test_category_sql_case_returns_nonempty_string():
    sql = category_sql_case()
    assert isinstance(sql, str)
    assert "CASE" in sql
    assert "Politics & Elections" in sql
    assert "ELSE 'Other'" in sql


def test_category_sql_case_classifies_against_real_query(polymarket_markets_dir: Path):
    """Run the CASE expression on the synthetic markets fixture."""
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT id, {category_sql_case()} AS category
        FROM '{polymarket_markets_dir}/*.parquet'
        ORDER BY id
        """
    ).df()
    assert df.loc[df["id"] == "market_a", "category"].iloc[0] == "Politics & Elections"
    assert df.loc[df["id"] == "market_b", "category"].iloc[0] == "Sports"


# Phase 1 vocabulary expansion + 8th category. Each row asserts a question
# the previous classifier got wrong.
@pytest.mark.parametrize(
    "question, expected",
    [
        ("Will the Supreme Court overturn Roe v. Wade?", "Politics & Elections"),
        ("Will SCOTUS hear the case before June?", "Politics & Elections"),
        ("Will Trump issue a tariff on China?", "Politics & Elections"),
        ("Will Biden sign an executive order on climate?", "Politics & Elections"),
        ("Will Kim Kardashian and Kanye West divorce in 2024?", "Entertainment & Culture"),
        ("Will Drake release a new album by year-end?", "Entertainment & Culture"),
        ("Will Oppenheimer win Best Picture at the Oscars?", "Entertainment & Culture"),
        ("Will the DAO governance proposal pass?", "Crypto & Web3"),
        ("Will the airdrop occur before Q3?", "Crypto & Web3"),
        ("Will the new L2 launch by end of year?", "Crypto & Web3"),
        ("Will the FDA approve the mRNA vaccine?", "Science & Technology"),
        ("Will the F1 championship be decided in Abu Dhabi?", "Sports"),
        ("Will the EPL title be decided on the final day?", "Sports"),
        ("Will Saudi Arabia host the next UN summit?", "Geopolitics"),
        ("Will US sanctions on Iran be lifted?", "Geopolitics"),
        ("Will CPI come in below 3.0%?", "Finance & Economics"),
        ("Will FOMC raise rates this meeting?", "Finance & Economics"),
        ("Some random unrelated chatter about nothing in particular", "Other"),
    ],
)
def test_category_sql_case_classifies_phase1_vocabulary(question: str, expected: str):
    con = duckdb.connect()
    result = con.execute(
        f"SELECT {category_sql_case('q')} FROM (SELECT ? AS q)",
        [question],
    ).fetchone()[0]
    assert result == expected, f"{question!r} -> {result!r}, expected {expected!r}"


def test_category_sql_case_emits_eight_categories():
    """The CASE expression now covers all 8 labels including Entertainment."""
    sql = category_sql_case()
    for category in ALL_CATEGORIES:
        assert f"'{category}'" in sql


# -- category_score_sql + classify_scores ------------------------------------


def test_category_score_sql_emits_one_score_column_per_category():
    """The fragment must emit exactly len(CATEGORY_PRIORITY) score_<slug> cols."""
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT {category_score_sql()}
        FROM (
            SELECT
                'Will Trump win the 2024 election?' AS question,
                CAST(NULL AS VARCHAR)               AS slug,
                CAST(NULL AS VARCHAR)               AS description
        )
        """
    ).df()
    expected_cols = {f"score_{_category_slug(c)}" for c in CATEGORY_PRIORITY}
    assert set(df.columns) == expected_cols
    # The "election" keyword must score in Politics & Elections.
    assert df["score_politics_elections"].iloc[0] >= 3.0


def test_category_score_sql_multi_field_weighting():
    """Slug hits weigh 2.0, description hits 1.0 (vs question 3.0)."""
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT {category_score_sql()}
        FROM (
            SELECT
                'no match here'    AS question,
                'crypto-airdrop'   AS slug,
                'mentions a dao'   AS description
        )
        """
    ).df()
    # slug = "crypto-airdrop" hits "crypto" + "airdrop" -> 2 * 2.0 = 4.0
    # description = "mentions a dao" hits " dao " -> 1.0
    # total Crypto score = 5.0
    assert df["score_crypto_web3"].iloc[0] == 5.0


def test_classify_scores_argmax_and_runner_up():
    """Highest score wins; second-highest becomes the runner-up."""
    cols = {f"score_{_category_slug(c)}": [0.0] for c in CATEGORY_PRIORITY}
    cols["score_politics_elections"] = [9.0]
    cols["score_sports"] = [4.0]
    cols["score_crypto_web3"] = [1.0]
    df = pd.DataFrame(cols)
    out = classify_scores(df)
    assert out.loc[0, "category"] == "Politics & Elections"
    assert out.loc[0, "category_score"] == 9.0
    assert out.loc[0, "category_runner_up"] == "Sports"
    assert out.loc[0, "category_runner_up_score"] == 4.0
    assert out.loc[0, "classifier_tier"] == "sql"


def test_classify_scores_priority_tiebreak():
    """On exact tie, the higher-priority category wins (Politics > Sports)."""
    cols = {f"score_{_category_slug(c)}": [0.0] for c in CATEGORY_PRIORITY}
    cols["score_politics_elections"] = [5.0]
    cols["score_sports"] = [5.0]
    df = pd.DataFrame(cols)
    out = classify_scores(df)
    assert out.loc[0, "category"] == "Politics & Elections"
    # Sports -> runner-up.
    assert out.loc[0, "category_runner_up"] == "Sports"


def test_classify_scores_other_when_all_zero():
    """All-zero scores must classify as Other (with runner_up Other / 0.0)."""
    cols = {f"score_{_category_slug(c)}": [0.0] for c in CATEGORY_PRIORITY}
    df = pd.DataFrame(cols)
    out = classify_scores(df)
    assert out.loc[0, "category"] == "Other"
    assert out.loc[0, "category_score"] == 0.0
    assert out.loc[0, "category_runner_up"] == "Other"
    assert out.loc[0, "category_runner_up_score"] == 0.0


def test_keywords_entertainment_culture_present():
    """Sanity: Entertainment & Culture is the new 8th category."""
    assert "Entertainment & Culture" in KEYWORDS
    assert "kardashian" in KEYWORDS["Entertainment & Culture"]


def test_keywords_tariff_routes_to_politics():
    """tariff was moved from Finance to Politics in the Phase 1 expansion."""
    assert "tariff" in KEYWORDS["Politics & Elections"]
    assert "tariff" not in KEYWORDS["Finance & Economics"]


def test_signed_taker_size_sql_against_fixture(polymarket_trades_dir: Path):
    """Run signed-size expression and verify sign convention."""
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT
            maker_asset_id,
            taker_amount,
            maker_amount,
            {signed_taker_size_sql("")} AS signed_size
        FROM '{polymarket_trades_dir}/*.parquet'
        """
    ).df()
    # All fixture trades have maker_asset_id='0' -> taker is seller -> negative.
    assert (df["maker_asset_id"] == "0").all()
    assert (df["signed_size"] < 0).all()


def test_yes_token_price_cents_sql_against_fixture(polymarket_trades_dir: Path):
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT {yes_token_price_cents_sql("")} AS price
        FROM '{polymarket_trades_dir}/*.parquet'
        """
    ).df()
    # Fixture builds CTF trades at prices {20, 40, 50, 60, 80} cents on each side.
    assert df["price"].between(0, 100).all()
    assert sorted(df["price"].unique().tolist()) == [20.0, 40.0, 50.0, 60.0, 80.0]


def test_traded_token_id_sql_against_fixture(polymarket_trades_dir: Path):
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT {traded_token_id_sql("")} AS token_id
        FROM '{polymarket_trades_dir}/*.parquet'
        """
    ).df()
    assert set(df["token_id"].unique()) == {"token_yes_a", "token_yes_b"}


def test_blocks_bucket_lookup_sql_runs(polymarket_blocks_dir: Path):
    """The bucketed lookup table should build without error."""
    con = duckdb.connect()
    con.execute(blocks_bucket_lookup_sql(f"{polymarket_blocks_dir}/*.parquet"))
    rows = con.execute("SELECT COUNT(*) FROM blocks_bucketed").fetchone()[0]
    assert rows >= 1


# -- Constants ----------------------------------------------------------------


def test_horizons_dict_has_expected_keys():
    assert set(HORIZONS.keys()) == {"1m", "5m", "1h", "1d"}


def test_block_bucket_size_matches_legacy_constant():
    # Sanity check that we did not drift from polymarket_volume_over_time.py.
    assert BLOCK_BUCKET_SIZE == 10800


@pytest.mark.parametrize("threshold", [RESOLUTION_THRESHOLD])
def test_resolution_threshold_in_unit_interval(threshold: float):
    assert 0.5 < threshold < 1.0


# -- Phase-1 estimator decomposition ------------------------------------------


def test_rci_plus_cr_equals_ci_eom_identity():
    """RCI(h) + CR(h) must reconstruct s*(y - p_pre) exactly at any horizon."""
    from src.common.microstructure import convergence_residual, realized_corrective_impact

    cases = [
        # (p_pre, p_post, outcome, signed_size)
        (0.40, 0.55, 1, 100.0),
        (0.40, 0.30, 1, 100.0),  # adverse move within the window
        (0.70, 0.70, 0, -50.0),  # no move: RCI must be zero
        (0.95, 0.10, 0, 250.0),
        (0.01, 0.02, 1, -3.5),
    ]
    for p_pre, p_post, outcome, s in cases:
        rci = realized_corrective_impact(p_pre, p_post, s)
        cr = convergence_residual(p_post, outcome, s)
        ci_eom = s * (outcome - p_pre)
        assert rci + cr == pytest.approx(ci_eom, abs=1e-12)
        if p_post == p_pre:
            assert rci == 0.0


def test_rci_signs_favorable_and_adverse_moves_differently():
    """Unlike the legacy |dp| statistic, RCI is negative on adverse moves."""
    from src.common.microstructure import corrective_impact, realized_corrective_impact

    # Buy at p_pre = 0.40; price falls to 0.30; token resolves 1.
    legacy = corrective_impact(p_pre=0.40, p_post=0.30, outcome=1, signed_size=100.0)
    rci = realized_corrective_impact(p_pre=0.40, p_post=0.30, signed_size=100.0)
    assert legacy > 0  # direction-blind magnitude scores the adverse move positive
    assert rci < 0  # the markout books the realized loss


def test_cpc_telescopes_over_a_token_series():
    """Sum of per-trade CPC equals (2y-1) * (p_last - p_first) exactly."""
    from src.common.microstructure import corrective_price_contribution

    prices = [0.30, 0.42, 0.38, 0.61, 0.55, 0.97]
    for outcome in (0, 1):
        total = sum(corrective_price_contribution(p_pre, p, outcome) for p_pre, p in zip(prices[:-1], prices[1:]))
        expected = (2 * outcome - 1) * (prices[-1] - prices[0])
        assert total == pytest.approx(expected, abs=1e-12)


def test_phase1_sql_fragments_match_python_in_duckdb():
    """The SQL fragments must agree with the Python reference implementations."""
    from src.common.microstructure import (
        convergence_residual,
        convergence_residual_sql,
        corrective_price_contribution,
        corrective_price_contribution_sql,
        realized_corrective_impact,
        realized_corrective_impact_sql,
    )

    df = pd.DataFrame(
        {
            "signed_size": [100.0, -40.0, 12.5, 7.0],
            "p_pre": [0.40, 0.70, 0.05, 0.50],
            "price": [0.45, 0.66, 0.05, 0.52],
            # Last row: no later print in the window -> p_post NULL.
            "p_post_1h": [0.55, 0.71, 0.04, None],
            "outcome": [1, 0, 0, 1],
        }
    )
    con = duckdb.connect()
    con.register("tf", df)
    got = con.execute(
        f"""
        SELECT
            {realized_corrective_impact_sql("tf.", "1h")} AS rci,
            {convergence_residual_sql("tf.", "1h")}       AS cr,
            {corrective_price_contribution_sql("tf.")}    AS cpc,
            tf.signed_size * (CAST(tf.outcome AS DOUBLE) - tf.p_pre) AS ci_eom
        FROM tf
        """
    ).df()
    for i, row in df.iterrows():
        p_post = row["price"] if pd.isna(row["p_post_1h"]) else row["p_post_1h"]
        assert got.loc[i, "rci"] == pytest.approx(
            realized_corrective_impact(row["p_pre"], p_post, row["signed_size"]), abs=1e-12
        )
        assert got.loc[i, "cr"] == pytest.approx(
            convergence_residual(p_post, row["outcome"], row["signed_size"]), abs=1e-12
        )
        assert got.loc[i, "cpc"] == pytest.approx(
            corrective_price_contribution(row["p_pre"], row["price"], row["outcome"]), abs=1e-12
        )
        assert got.loc[i, "rci"] + got.loc[i, "cr"] == pytest.approx(got.loc[i, "ci_eom"], abs=1e-12)
