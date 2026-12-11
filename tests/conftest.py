"""Shared fixtures: a small synthetic data set."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

# Use non-interactive backend for headless CI
matplotlib.use("Agg")


def _make_polymarket_ctf_trades() -> pd.DataFrame:
    """Build minimal Polymarket CTF trades DataFrame (~10 rows).

    5 price levels x 2 sides (buying token_yes_a and token_yes_b).
    maker_asset_id='0' means buyer pays USDC.
    Price = 100 * maker_amount / taker_amount.
    """
    rows = []
    prices = [20, 40, 50, 60, 80]

    for i, price in enumerate(prices):
        rows.append(
            {
                "block_number": 100 + i * 2,
                "transaction_hash": f"0x{'a' * 62}{i:02d}",
                "log_index": 0,
                "maker": "0x" + "1" * 40,
                "taker": "0x" + "2" * 40,
                "maker_asset_id": "0",
                "taker_asset_id": "token_yes_a",
                "maker_amount": price * 10000,
                "taker_amount": 1000000,
                "_contract": "CTF Exchange",
            }
        )
        rows.append(
            {
                "block_number": 100 + i * 2 + 1,
                "transaction_hash": f"0x{'b' * 62}{i:02d}",
                "log_index": 0,
                "maker": "0x" + "1" * 40,
                "taker": "0x" + "2" * 40,
                "maker_asset_id": "0",
                "taker_asset_id": "token_yes_b",
                "maker_amount": price * 10000,
                "taker_amount": 1000000,
                "_contract": "NegRisk CTF Exchange",
            }
        )

    return pd.DataFrame(rows)


def _make_polymarket_legacy_trades() -> pd.DataFrame:
    """Build minimal Polymarket legacy FPMM trades DataFrame (~10 rows).

    5 price levels x 2 outcome indices, all for the same FPMM address.
    """
    rows = []
    prices = [20, 40, 50, 60, 80]

    for i, price in enumerate(prices):
        rows.append(
            {
                "block_number": 200 + i * 2,
                "fpmm_address": "0xfpmm_address_a",
                "amount": str(price * 10000),
                "outcome_tokens": str(1000000),
                "outcome_index": 0,
            }
        )
        rows.append(
            {
                "block_number": 200 + i * 2 + 1,
                "fpmm_address": "0xfpmm_address_a",
                "amount": str(price * 10000),
                "outcome_tokens": str(1000000),
                "outcome_index": 1,
            }
        )

    return pd.DataFrame(rows)


def _make_polymarket_markets() -> pd.DataFrame:
    """Build minimal Polymarket markets DataFrame (2 rows).

    Market A resolved YES (outcome_prices=[1.0, 0.0]), has FPMM address.
    Market B resolved NO (outcome_prices=[0.0, 1.0]).

    Schema mirrors the real Polymarket Gamma API parquet (incl. condition_id,
    end_date, liquidity, created_at) so the intermediate builders exercise the
    same path on test fixtures and on production data.
    """
    return pd.DataFrame(
        [
            {
                "id": "market_a",
                "condition_id": "0xcondition_market_a",
                "question": "Will Trump win the 2024 US Presidential Election?",
                "clob_token_ids": json.dumps(["token_yes_a", "token_no_a"]),
                "outcome_prices": json.dumps([1.0, 0.0]),
                "market_maker_address": "0xfpmm_address_a",
                "closed": True,
                "active": False,
                "volume": 1000.0,
                "liquidity": 50.0,
                "end_date": "2024-11-05T23:59:59Z",
                "created_at": "2023-06-01T00:00:00Z",
            },
            {
                "id": "market_b",
                "condition_id": "0xcondition_market_b",
                "question": "Will the NBA Finals go to 7 games?",
                "clob_token_ids": json.dumps(["token_yes_b", "token_no_b"]),
                "outcome_prices": json.dumps([0.0, 1.0]),
                "market_maker_address": None,
                "closed": True,
                "active": False,
                "volume": 500.0,
                "liquidity": 25.0,
                "end_date": "2024-06-20T03:00:00Z",
                "created_at": "2024-04-01T00:00:00Z",
            },
        ]
    )


def _make_polymarket_blocks(ctf_trades: pd.DataFrame, legacy_trades: pd.DataFrame) -> pd.DataFrame:
    """Build blocks DataFrame with an entry for every exact block_number in trades.

    Needed by PolymarketTradesOverTimeAnalysis (direct join) and volume/animated
    analyses (bucketed join — all blocks fall in bucket 0 since block_number < 10800).
    """
    block_numbers = sorted(set(ctf_trades["block_number"].tolist()) | set(legacy_trades["block_number"].tolist()))
    base_time = pd.Timestamp("2024-06-01 12:00:00", tz="UTC")

    return pd.DataFrame(
        [
            {
                "block_number": bn,
                "timestamp": (base_time + pd.Timedelta(seconds=bn * 2)).isoformat(),
            }
            for bn in block_numbers
        ]
    )


@pytest.fixture(scope="session")
def polymarket_trades_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("polymarket_trades")
    _make_polymarket_ctf_trades().to_parquet(d / "trades.parquet")
    return d


@pytest.fixture(scope="session")
def polymarket_legacy_trades_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("polymarket_legacy_trades")
    _make_polymarket_legacy_trades().to_parquet(d / "legacy_trades.parquet")
    return d


@pytest.fixture(scope="session")
def polymarket_markets_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("polymarket_markets")
    _make_polymarket_markets().to_parquet(d / "markets.parquet")
    return d


@pytest.fixture(scope="session")
def polymarket_blocks_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    ctf = _make_polymarket_ctf_trades()
    legacy = _make_polymarket_legacy_trades()
    d = tmp_path_factory.mktemp("polymarket_blocks")
    _make_polymarket_blocks(ctf, legacy).to_parquet(d / "blocks.parquet")
    return d


@pytest.fixture(scope="session")
def collateral_lookup_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("polymarket_collateral")
    p = d / "fpmm_collateral_lookup.json"
    p.write_text(
        json.dumps(
            {
                "0xfpmm_address_a": {"collateral_symbol": "USDC", "collateral_decimals": 6},
            }
        )
    )
    return p


@pytest.fixture(scope="session")
def polymarket_token_resolution_path(
    polymarket_markets_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Pre-build token_resolution.parquet for analyses that consume it."""
    from src.intermediate.polymarket import build_token_resolution

    d = tmp_path_factory.mktemp("polymarket_intermediate_token_resolution")
    return build_token_resolution.build(
        markets_dir=polymarket_markets_dir,
        out_path=d / "token_resolution.parquet",
    )


@pytest.fixture(scope="session")
def polymarket_market_categories_path(
    polymarket_markets_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Pre-build market_categories.parquet for analyses that consume it."""
    from src.intermediate.polymarket import build_market_categories

    d = tmp_path_factory.mktemp("polymarket_intermediate_market_categories")
    return build_market_categories.build(
        markets_dir=polymarket_markets_dir,
        out_path=d / "market_categories.parquet",
        # Skip Tier 0 in tests: the fixture markets don't have real
        # Gamma tags, and the production market_tags.parquet (6 M rows)
        # would hang the suite if it leaked in via the default.
        market_tags_path=d / "no_tags.parquet",
        tag_map_path=d / "no_map.csv",
    )


@pytest.fixture(scope="session")
def polymarket_trade_features_path(
    polymarket_trades_dir: Path,
    polymarket_token_resolution_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Pre-build trade_features.parquet."""
    from src.intermediate.polymarket import build_trade_features

    d = tmp_path_factory.mktemp("polymarket_intermediate_trade_features")
    return build_trade_features.build(
        trades_dir=polymarket_trades_dir,
        token_resolution_path=polymarket_token_resolution_path,
        out_path=d / "trade_features.parquet",
    )


@pytest.fixture(scope="session")
def polymarket_market_features_path(
    polymarket_markets_dir: Path,
    polymarket_market_categories_path: Path,
    polymarket_blocks_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Pre-build market_features.parquet for (end_date persistence split)."""
    from src.intermediate.polymarket import build_market_features

    d = tmp_path_factory.mktemp("polymarket_intermediate_market_features")
    return build_market_features.build(
        markets_dir=polymarket_markets_dir,
        categories_path=polymarket_market_categories_path,
        blocks_dir=polymarket_blocks_dir,
        out_path=d / "market_features.parquet",
    )


@pytest.fixture(scope="session")
def polymarket_address_ci_path(
    polymarket_trade_features_path: Path,
    polymarket_market_features_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Pre-build address_corrective_impact.parquet for the analysis."""
    from src.intermediate.polymarket import build_address_corrective_impact

    d = tmp_path_factory.mktemp("polymarket_intermediate_address_ci")
    return build_address_corrective_impact.build(
        trade_features_path=polymarket_trade_features_path,
        market_features_path=polymarket_market_features_path,
        out_path=d / "address_corrective_impact.parquet",
    )
