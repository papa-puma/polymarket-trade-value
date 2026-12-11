"""Tests for the intermediate builders.

Exercises each builder against the synthetic Polymarket fixtures from
``conftest.py`` and asserts the expected schema and key values.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.intermediate.polymarket import (
    build_market_categories,
    build_market_features,
    build_token_resolution,
    build_trade_features,
)


def test_build_token_resolution_produces_4_rows(polymarket_markets_dir: Path, tmp_path: Path):
    out = build_token_resolution.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "token_resolution.parquet",
    )
    df = pd.read_parquet(out)

    # Two resolved markets x two tokens each.
    assert len(df) == 4
    assert set(df.columns) == {
        "token_id",
        "condition_id",
        "market_id",
        "outcome_index",
        "won",
    }


def test_build_token_resolution_correct_winners(polymarket_markets_dir: Path, tmp_path: Path):
    out = build_token_resolution.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "token_resolution.parquet",
    )
    df = pd.read_parquet(out).set_index("token_id")["won"].to_dict()

    # market_a: outcome_prices=[1.0, 0.0] -> token at index 0 (token_yes_a) won.
    assert df["token_yes_a"] is True or df["token_yes_a"] == 1
    assert df["token_no_a"] is False or df["token_no_a"] == 0

    # market_b: outcome_prices=[0.0, 1.0] -> token at index 1 (token_no_b) won.
    assert df["token_no_b"] is True or df["token_no_b"] == 1
    assert df["token_yes_b"] is False or df["token_yes_b"] == 0


def test_build_token_resolution_includes_condition_id(polymarket_markets_dir: Path, tmp_path: Path):
    out = build_token_resolution.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "token_resolution.parquet",
    )
    df = pd.read_parquet(out)
    assert df["condition_id"].notna().all()
    assert "0xcondition_market_a" in df["condition_id"].values


# Helper kwargs to skip Tier 0 in tests (fixture markets don't have real
# Gamma tags, and the production market_tags.parquet would leak in via
# the default and hang the suite).
def _NO_TAG_KWARGS(tmp_path: Path) -> dict:
    return {
        "market_tags_path": tmp_path / "no_tags.parquet",
        "tag_map_path": tmp_path / "no_map.csv",
    }


def test_build_market_categories_classifies_known_markets(polymarket_markets_dir: Path, tmp_path: Path):
    out = build_market_categories.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "market_categories.parquet",
        **_NO_TAG_KWARGS(tmp_path),
    )
    df = pd.read_parquet(out).set_index("market_id")["category"].to_dict()

    assert df["market_a"] == "Politics & Elections"
    assert df["market_b"] == "Sports"


def test_build_market_categories_schema(polymarket_markets_dir: Path, tmp_path: Path):
    out = build_market_categories.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "market_categories.parquet",
        **_NO_TAG_KWARGS(tmp_path),
    )
    df = pd.read_parquet(out)
    assert set(df.columns) == {
        "market_id",
        "condition_id",
        "category",
        "category_score",
        "category_runner_up",
        "category_runner_up_score",
        "classifier_tier",
    }


def test_build_market_categories_score_and_tier_populated(polymarket_markets_dir: Path, tmp_path: Path):
    """Both fixture markets match a category, so score > 0 and tier == 'sql'."""
    out = build_market_categories.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "market_categories.parquet",
        **_NO_TAG_KWARGS(tmp_path),
    )
    df = pd.read_parquet(out)
    assert (df["category_score"] > 0).all()
    assert (df["classifier_tier"] == "sql").all()
    # Runner-up may or may not be Other, but if it is "Other" the score must be 0.
    other_mask = df["category_runner_up"] == "Other"
    assert (df.loc[other_mask, "category_runner_up_score"] == 0).all()


def test_build_market_categories_tier0_tag_wins_over_sql(polymarket_markets_dir: Path, tmp_path: Path):
    """A Gamma tag for market_a overrides the Tier-1 SQL classification.

    market_a's question matches Politics keywords (Tier 1 = Politics & Elections).
    We feed Tier 0 a synthetic tag that maps market_a to "Crypto & Web3".
    Tier 0 wins -> category = Crypto & Web3, tier = 'tag'.
    """
    tags_path = tmp_path / "market_tags.parquet"
    pd.DataFrame(
        {
            "market_id": ["market_a"],
            "event_id": ["e1"],
            "tag_id": ["t1"],
            "tag_label": ["Crypto"],
            "tag_slug": ["crypto"],
        }
    ).to_parquet(tags_path)
    tag_map_path = tmp_path / "tag_map.csv"
    pd.DataFrame([{"tag_slug": "crypto", "tag_label": "Crypto", "category": "Crypto & Web3"}]).to_csv(
        tag_map_path, index=False
    )

    out = build_market_categories.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "market_categories.parquet",
        market_tags_path=tags_path,
        tag_map_path=tag_map_path,
    )
    df = pd.read_parquet(out).set_index("market_id")
    assert df.loc["market_a", "category"] == "Crypto & Web3"
    assert df.loc["market_a", "classifier_tier"] == "tag"
    # market_a's runner-up should be the SQL pick (Politics & Elections)
    # since the tags fixture only mapped one category for it.
    assert df.loc["market_a", "category_runner_up"] == "Politics & Elections"
    # market_b has no tags -> falls through to Tier 1 (SQL).
    assert df.loc["market_b", "classifier_tier"] == "sql"


def test_build_market_categories_tier0_priority_chain(polymarket_markets_dir: Path, tmp_path: Path):
    """When a market has two mapped tags, the higher-priority category wins.

    Politics outranks Sports in CATEGORY_PRIORITY; for a market tagged with
    both, primary should be Politics and runner-up Sports.
    """
    tags_path = tmp_path / "market_tags.parquet"
    pd.DataFrame(
        {
            "market_id": ["market_a", "market_a"],
            "event_id": ["e1", "e1"],
            "tag_id": ["t1", "t2"],
            "tag_label": ["Sports", "Politics"],
            "tag_slug": ["sports", "politics"],
        }
    ).to_parquet(tags_path)
    tag_map_path = tmp_path / "tag_map.csv"
    pd.DataFrame(
        [
            {"tag_slug": "sports", "tag_label": "Sports", "category": "Sports"},
            {"tag_slug": "politics", "tag_label": "Politics", "category": "Politics & Elections"},
        ]
    ).to_csv(tag_map_path, index=False)

    out = build_market_categories.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "market_categories.parquet",
        market_tags_path=tags_path,
        tag_map_path=tag_map_path,
    )
    df = pd.read_parquet(out).set_index("market_id")
    assert df.loc["market_a", "category"] == "Politics & Elections"
    assert df.loc["market_a", "category_runner_up"] == "Sports"
    assert df.loc["market_a", "classifier_tier"] == "tag"


def test_build_market_features_with_categories(polymarket_markets_dir: Path, tmp_path: Path):
    cats_path = build_market_categories.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "market_categories.parquet",
        **_NO_TAG_KWARGS(tmp_path),
    )
    out = build_market_features.build(
        markets_dir=polymarket_markets_dir,
        categories_path=cats_path,
        blocks_dir=tmp_path / "no_blocks",
        out_path=tmp_path / "market_features.parquet",
    )
    df = pd.read_parquet(out)

    expected_cols = {
        "market_id",
        "condition_id",
        "end_date",
        "created_at",
        "volume",
        "liquidity",
        "closed",
        "active",
        "is_resolved",
        "winning_outcome_index",
        "category",
        "start_block",
        "end_block",
    }
    assert expected_cols.issubset(df.columns)
    assert len(df) == 2

    by_id = df.set_index("market_id")
    # Both fixture markets are resolved.
    assert by_id.loc["market_a", "is_resolved"]
    assert by_id.loc["market_b", "is_resolved"]
    assert int(by_id.loc["market_a", "winning_outcome_index"]) == 0
    assert int(by_id.loc["market_b", "winning_outcome_index"]) == 1
    # Category was joined.
    assert by_id.loc["market_a", "category"] == "Politics & Elections"
    assert by_id.loc["market_b", "category"] == "Sports"


def test_build_market_features_without_categories_defaults_to_other(polymarket_markets_dir: Path, tmp_path: Path):
    # Pass a non-existent categories path; builder should fall back.
    out = build_market_features.build(
        markets_dir=polymarket_markets_dir,
        categories_path=tmp_path / "does_not_exist.parquet",
        blocks_dir=tmp_path / "no_blocks",
        out_path=tmp_path / "market_features.parquet",
    )
    df = pd.read_parquet(out)
    assert (df["category"] == "Other").all()


def test_build_market_features_parses_end_date(polymarket_markets_dir: Path, tmp_path: Path):
    out = build_market_features.build(
        markets_dir=polymarket_markets_dir,
        categories_path=tmp_path / "missing.parquet",
        blocks_dir=tmp_path / "no_blocks",  # absent -> start_block / end_block NULL
        out_path=tmp_path / "market_features.parquet",
    )
    df = pd.read_parquet(out)
    assert df["end_date"].notna().all()
    # end_date should be a pandas/numpy datetime, not a string.
    assert pd.api.types.is_datetime64_any_dtype(df["end_date"])


def test_build_market_features_block_anchors_when_blocks_provided(
    polymarket_markets_dir: Path,
    polymarket_blocks_dir: Path,
    tmp_path: Path,
):
    """ASOF JOIN to blocks populates end_block; NULLs are correct for
    markets whose anchors fall outside the blocks coverage.

    The fixture blocks cover 100..109 (CTF trades) and 200..209 (legacy
    trades), all with timestamps in a narrow window of mid-2024. Both
    fixture markets' end_dates fall AFTER all fixture blocks, so end_block
    resolves to the latest block (209). Both markets' created_at fall
    BEFORE the earliest fixture block, so start_block is correctly NULL
    (no block satisfies ``b.timestamp <= created_at``)."""
    out = build_market_features.build(
        markets_dir=polymarket_markets_dir,
        categories_path=tmp_path / "missing.parquet",
        blocks_dir=polymarket_blocks_dir,
        out_path=tmp_path / "market_features.parquet",
    )
    df = pd.read_parquet(out)
    assert "start_block" in df.columns
    assert "end_block" in df.columns
    # end_dates fall after all fixture blocks -> ASOF returns the max block.
    assert df["end_block"].notna().all()
    assert df["end_block"].between(100, 209).all()
    # created_at falls before all fixture blocks -> ASOF returns NULL.
    assert df["start_block"].isna().all()


def test_build_market_features_block_anchors_null_without_blocks(polymarket_markets_dir: Path, tmp_path: Path):
    """If blocks_dir is absent or empty, start_block / end_block must be NULL."""
    out = build_market_features.build(
        markets_dir=polymarket_markets_dir,
        categories_path=tmp_path / "missing.parquet",
        blocks_dir=tmp_path / "no_blocks_here",
        out_path=tmp_path / "market_features.parquet",
    )
    df = pd.read_parquet(out)
    assert df["start_block"].isna().all()
    assert df["end_block"].isna().all()


def _build_token_resolution_for_features(polymarket_markets_dir: Path, tmp_path: Path) -> Path:
    """Helper: write a token_resolution parquet for the trade-features tests."""
    return build_token_resolution.build(
        markets_dir=polymarket_markets_dir,
        out_path=tmp_path / "token_resolution.parquet",
    )


def test_build_trade_features_schema(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    out = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "trade_features.parquet",
    )
    df = pd.read_parquet(out)

    expected = {
        "transaction_hash",
        "log_index",
        "block_number",
        "token_id",
        "maker",
        "taker",
        "signed_size",
        "price",
        "p_pre",
        "p_post_1m",
        "p_post_5m",
        "p_post_1h",
        "p_post_1d",
        "outcome",
        "condition_id",
        "market_id",
        "ci_1m",
        "ci_5m",
        "ci_1h",
        "ci_1d",
        "ci_eom",
    }
    assert expected.issubset(df.columns)


def test_build_trade_features_filters_to_resolved_markets(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    """Both fixture markets are resolved, both fixture tokens (token_yes_a,
    token_yes_b) appear in token_resolution. Total trades = 5 + 5 = 10."""
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    out = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "trade_features.parquet",
    )
    df = pd.read_parquet(out)
    assert len(df) == 10
    assert set(df["token_id"].unique()) == {"token_yes_a", "token_yes_b"}


def test_build_trade_features_signed_size_sign(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    """Fixture trades all have maker_asset_id='0' so the taker is the seller;
    signed_size should be negative for every row."""
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    out = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "trade_features.parquet",
    )
    df = pd.read_parquet(out)
    assert (df["signed_size"] < 0).all()


def test_build_trade_features_ci_eom_signs(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    """token_yes_a wins (outcome=1); all-sell trades on it have ci_eom < 0.
    token_yes_b loses (outcome=0); all-sell trades on it have ci_eom > 0.

    The first trade per token has p_pre = NULL (strict LAG) and therefore
    ci_eom = NULL, so it is excluded from this sign check."""
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    out = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "trade_features.parquet",
    )
    df = pd.read_parquet(out)
    yes_a = df[(df["token_id"] == "token_yes_a") & df["ci_eom"].notna()]
    yes_b = df[(df["token_id"] == "token_yes_b") & df["ci_eom"].notna()]
    assert (yes_a["ci_eom"] < 0).all()
    assert (yes_b["ci_eom"] > 0).all()
    # And the first trade per token has NULL ci_eom (no prior price).
    first_per_token = df.sort_values(["token_id", "block_number", "log_index"]).groupby("token_id").head(1)
    assert first_per_token["ci_eom"].isna().all()


def test_build_trade_features_p_pre_lag(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    """For each token's earliest trade, p_pre is NULL (strict LAG: no prior
    trade exists). For subsequent trades it's the previous trade's price."""
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    out = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "trade_features.parquet",
    )
    df = pd.read_parquet(out).sort_values(["token_id", "block_number"]).reset_index(drop=True)

    for token in ["token_yes_a", "token_yes_b"]:
        sub = df[df["token_id"] == token].sort_values("block_number").reset_index(drop=True)
        # First trade: p_pre is NULL (strict LAG, no prior trade).
        assert pd.isna(sub.loc[0, "p_pre"])
        # Subsequent trades: p_pre == previous trade's price.
        for i in range(1, len(sub)):
            assert sub.loc[i, "p_pre"] == sub.loc[i - 1, "price"]


def test_build_trade_features_p_post_within_window(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    """The 30-block 1m window covers all 10 trades on each token (blocks
    100-108 / 101-109). For each token's first trade, p_post_1m should equal
    the price of the LAST trade in the partition. For the last trade it
    should be NULL (no rows strictly after)."""
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    out = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "trade_features.parquet",
    )
    df = pd.read_parquet(out)

    for token in ["token_yes_a", "token_yes_b"]:
        sub = df[df["token_id"] == token].sort_values("block_number").reset_index(drop=True)
        # First trade: p_post_1m == last trade's price (0.80).
        assert sub.loc[0, "p_post_1m"] == sub.iloc[-1]["price"]
        # Last trade: p_post_1m is NULL.
        assert pd.isna(sub.iloc[-1]["p_post_1m"])


def test_build_trade_features_market_id_filter(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    """Filtering to a single market should yield only that market's rows."""
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    out = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "trade_features.parquet",
        market_ids=["market_a"],
    )
    df = pd.read_parquet(out)
    assert (df["market_id"] == "market_a").all()
    assert len(df) == 5  # 5 trades for token_yes_a


def test_build_trade_features_token_bucket_partitions_exhaustively(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    """Union of all hash buckets must equal the no-bucket build, with no
    token appearing in two buckets."""
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)

    full = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "full.parquet",
    )
    full_df = pd.read_parquet(full)

    n_buckets = 4
    parts: list[pd.DataFrame] = []
    bucket_tokens: list[set[str]] = []
    for b in range(n_buckets):
        out = build_trade_features.build(
            trades_dir=polymarket_trades_dir,
            token_resolution_path=tr_path,
            out_path=tmp_path / f"bucket_{b}.parquet",
            token_bucket=(b, n_buckets),
        )
        sub = pd.read_parquet(out)
        parts.append(sub)
        bucket_tokens.append(set(sub["token_id"].unique()))

    union_df = pd.concat(parts, ignore_index=True)
    assert len(union_df) == len(full_df), "bucket union must cover every row"
    # Buckets are disjoint at token granularity.
    for i in range(n_buckets):
        for j in range(i + 1, n_buckets):
            assert not (bucket_tokens[i] & bucket_tokens[j]), f"buckets {i}/{j} overlap"
    # Every full-build token lands in exactly one bucket.
    assert set().union(*bucket_tokens) == set(full_df["token_id"].unique())


def test_build_trade_features_token_bucket_validation(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    common = {
        "trades_dir": polymarket_trades_dir,
        "token_resolution_path": tr_path,
        "out_path": tmp_path / "tf.parquet",
    }
    import pytest

    with pytest.raises(ValueError):
        build_trade_features.build(**common, token_bucket=(4, 4))  # idx == n
    with pytest.raises(ValueError):
        build_trade_features.build(**common, token_bucket=(-1, 4))  # negative idx
    with pytest.raises(ValueError):
        build_trade_features.build(**common, token_bucket=(0, 0))  # zero buckets


def test_build_address_corrective_impact_rci_columns(
    polymarket_trades_dir: Path,
    polymarket_markets_dir: Path,
    tmp_path: Path,
):
    """The per-address builder emits Phase-1 RCI sums matching hand math.

    Fixture: one taker sells 1 token at prices .2/.4/.5/.6/.8 on each of
    token_yes_a (y=1) and token_yes_b (y=0). With the 30-block window
    covering the whole series, p_post(1m) is .80 for every trade (price
    stands on the last one), so per token
    sum_rci_1m = -( (.8-.2)+(.8-.4)+(.8-.5)+(.8-.6) ) = -1.5.
    """
    from src.intermediate.polymarket import build_address_corrective_impact

    tr_path = _build_token_resolution_for_features(polymarket_markets_dir, tmp_path)
    tf_path = build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=tr_path,
        out_path=tmp_path / "trade_features.parquet",
    )
    out = build_address_corrective_impact.build(
        trade_features_path=tf_path,
        market_features_path=tmp_path / "missing_market_features.parquet",
        out_path=tmp_path / "address_ci.parquet",
    )
    df = pd.read_parquet(out)
    assert len(df) == 1
    row = df.iloc[0]
    for h in ("1m", "5m", "1h", "1d"):
        assert f"sum_rci_{h}" in df.columns
        assert f"sum_abs_rci_{h}" in df.columns
    assert row["sum_rci_1m"] == pytest.approx(-3.0, abs=1e-9)
    assert row["sum_abs_rci_1m"] == pytest.approx(3.0, abs=1e-9)
    # ci_eom: token a -(1-p_pre) sums to -2.3; token b +p_pre sums to +1.7.
    assert row["sum_ci_eom"] == pytest.approx(-0.6, abs=1e-9)
