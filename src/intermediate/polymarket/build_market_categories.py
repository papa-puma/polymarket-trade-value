"""Build the market_id -> category lookup for Polymarket markets.

Output: ``DATA_DIR/intermediate/market_categories.parquet``

Schema:
    market_id                  VARCHAR  Polymarket market id
    condition_id               VARCHAR  parent market condition id (NULL if missing)
    category                   VARCHAR  one of eight categorical labels
    category_score             DOUBLE   confidence score for the winning category
    category_runner_up         VARCHAR  second-best category (or "Other" if absent)
    category_runner_up_score   DOUBLE   confidence score for the runner-up
    classifier_tier            VARCHAR  "tag" | "sql" | "lr" | "fallback"

Categories: Politics & Elections / Geopolitics / Finance & Economics /
Crypto & Web3 / Sports / Science & Technology / Entertainment & Culture /
Other.

Three-tier classifier pipeline:

* **Tier 0 (Gamma tags, authoritative when available).** Polymarket
  groups markets into *events*; each event carries a list of tags
  (`Politics`, `Sports`, `Crypto`, `Culture`, etc.) drawn from a
  platform-wide vocabulary. The backfill in
  ``scripts/provenance/backfill_market_tags.py`` writes
  ``data/intermediate/market_tags.parquet`` (one row per
  ``(market_id, tag_id)``) by paginating ``/events?include_tags=true``.
  A hand-curated mapping under ``data/labels/tag_to_category.csv``
  projects the ~200 most-common tags onto the 8-category schema. When a
  market has at least one mapped tag, the highest-priority mapped tag
  (per ``CATEGORY_PRIORITY``) wins; ``classifier_tier = "tag"`` and
  ``category_score = 1.0``.
* **Tier 1 (SQL keyword score).** For markets with no mapped tag,
  ``category_score_sql`` (multi-field score over question, slug,
  description) plus ``classify_scores`` (Python argmax + priority
  tiebreak + runner-up).
* **Tier 2 (TF-IDF + LR, optional).** Loaded from
  ``data/models/category_lr.joblib`` when present. Re-classifies the
  residual markets the SQL classifier left as ``"Other"`` or with
  ``category_score < 1.0``. The LR posterior must clear
  ``DEFAULT_POSTERIOR_THRESHOLD`` for a non-Other label to stick.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.common.microstructure import (
    ALL_CATEGORIES,
    CATEGORY_PRIORITY,
    _category_slug,
    category_score_sql,
    classify_scores,
)
from src.common.paths import DATA_DIR
from src.intermediate.polymarket import text_classifier

_OUTPUT_COLS = [
    "market_id",
    "condition_id",
    "category",
    "category_score",
    "category_runner_up",
    "category_runner_up_score",
    "classifier_tier",
]

# Markets with a SQL category_score below this threshold are sent through
# the Tier-2 LR classifier (if the model is available). 1.0 = the smallest
# possible single-keyword hit weighted by the description (lowest-weight)
# field; anything matching at least one keyword in question or slug
# clears this comfortably.
_LR_RESCUE_SCORE_THRESHOLD = 1.0

# Tag-tier confidence assignment: a Polymarket tag is authoritative, so we
# stamp these rows with score 1.0 (well above the LR rescue threshold) so
# downstream consumers can rely on `category_score >= 1.0` as "tag-backed".
_TAG_TIER_SCORE = 1.0

_DEFAULT_TAGS_PATH = DATA_DIR / "intermediate" / "market_tags.parquet"
_DEFAULT_TAG_MAP_PATH = Path(__file__).resolve().parents[3] / "data" / "labels" / "tag_to_category.csv"


def _tier0_tag_classify(
    market_ids: pd.Series,
    market_tags_path: Path,
    tag_map_path: Path,
) -> pd.DataFrame | None:
    """Apply the Tier-0 (Gamma tag) classifier to a series of market_ids.

    Returns ``None`` when either input is missing, signalling the caller
    to skip Tier 0 entirely. Otherwise returns a DataFrame indexed like
    ``market_ids`` with columns matching the rest of the pipeline
    (``category``, ``category_score``, ``category_runner_up``,
    ``category_runner_up_score``, ``classifier_tier``). Markets with no
    mapped tag get ``category = NaN`` so the caller can fall through to
    Tier 1 cleanly.
    """
    if not market_tags_path.exists() or not tag_map_path.exists():
        return None

    tag_map = pd.read_csv(tag_map_path).dropna(subset=["category"])
    valid = tag_map[tag_map["category"].isin(ALL_CATEGORIES)]
    if valid.empty:
        return None
    slug_to_cat: dict[str, str] = dict(zip(valid["tag_slug"], valid["category"]))

    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT market_id, tag_slug
        FROM read_parquet('{market_tags_path}')
        WHERE tag_slug IN ({", ".join("?" for _ in slug_to_cat)})
        """,
        list(slug_to_cat.keys()),
    ).df()
    if rows.empty:
        return None

    rows["category"] = rows["tag_slug"].map(slug_to_cat)
    rows["_priority"] = rows["category"].map({c: i for i, c in enumerate(CATEGORY_PRIORITY)})
    # Per (market, category) keep one row, then rank by priority within
    # each market. Rank 1 = primary, rank 2 = runner-up. Fully vectorised
    # so the per-row groupby.apply (~400k Python calls on the full
    # dataset) is avoided.
    deduped = rows.drop_duplicates(subset=["market_id", "category"]).copy()
    deduped["_rank"] = deduped.groupby("market_id")["_priority"].rank(method="first")

    primary = deduped[deduped["_rank"] == 1.0][["market_id", "category"]].rename(columns={"category": "category"})
    runner = deduped[deduped["_rank"] == 2.0][["market_id", "category"]].rename(
        columns={"category": "category_runner_up"}
    )
    by_market = primary.merge(runner, on="market_id", how="left")

    out = pd.DataFrame({"market_id": market_ids.astype(str).values})
    out = out.merge(by_market, on="market_id", how="left")
    has_tag = out["category"].notna()
    out["category_score"] = np.where(has_tag, _TAG_TIER_SCORE, np.nan)
    out["category_runner_up_score"] = np.where(out["category_runner_up"].notna(), _TAG_TIER_SCORE, 0.0)
    out["category_runner_up"] = out["category_runner_up"].fillna("Other")
    out["classifier_tier"] = np.where(has_tag, "tag", None)
    return out.drop(columns=["market_id"])


def build(
    markets_dir: Path | str | None = None,
    out_path: Path | str | None = None,
    lr_model_path: Path | str | None = None,
    market_tags_path: Path | str | None = None,
    tag_map_path: Path | str | None = None,
) -> Path:
    """Read markets parquet, classify each market, write the lookup.

    Args:
        markets_dir: Directory containing ``markets_*.parquet``. Defaults to
            ``DATA_DIR/polymarket/markets``.
        out_path: Destination parquet path. Defaults to
            ``DATA_DIR/intermediate/market_categories.parquet``.
        lr_model_path: Optional override for the Tier-2 classifier joblib.
        market_tags_path: Optional override for the Tier-0 (market, tag)
            parquet produced by ``scripts/provenance/backfill_market_tags.py``.
        tag_map_path: Optional override for the tag -> category mapping CSV.

    Returns:
        Path to the written parquet file.
    """
    markets_dir = Path(markets_dir or DATA_DIR / "polymarket" / "markets")
    out_path = Path(out_path or DATA_DIR / "intermediate" / "market_categories.parquet")
    market_tags_path = Path(market_tags_path or _DEFAULT_TAGS_PATH)
    tag_map_path = Path(tag_map_path or _DEFAULT_TAG_MAP_PATH)

    con = duckdb.connect()

    available = con.execute(f"SELECT * FROM '{markets_dir}/*.parquet' LIMIT 0").df().columns.tolist()

    def col_or_null(name: str) -> str:
        return name if name in available else "CAST(NULL AS VARCHAR)"

    # Always project the three text columns (NULL-as-VARCHAR if missing) so
    # the score expressions can reference them by name.
    df = con.execute(
        f"""
        WITH markets_with_text AS (
            SELECT
                id                                          AS market_id,
                {col_or_null("condition_id")}               AS condition_id,
                {col_or_null("question")}                   AS question,
                {col_or_null("slug")}                       AS slug,
                {col_or_null("description")}                AS description
            FROM '{markets_dir}/*.parquet'
        )
        SELECT
            market_id,
            condition_id,
            question,
            slug,
            description,
            {category_score_sql()}
        FROM markets_with_text
        """
    ).df()

    # ---- Tier 1 baseline (always runs; produces a category for every row)
    classified = classify_scores(df)
    out = pd.concat(
        [df[["market_id", "condition_id"]].reset_index(drop=True), classified.reset_index(drop=True)],
        axis=1,
    )
    # Mark the SQL tier; Tier 0 / Tier 2 may overwrite this below.
    out["classifier_tier"] = "sql"

    # ---- Tier 0: authoritative tags
    tier0 = _tier0_tag_classify(out["market_id"], market_tags_path, tag_map_path)
    if tier0 is not None:
        has_tag = tier0["category"].notna()
        # Take Tier 0's category as primary; keep Tier 1's pick as the
        # runner-up so consumers can audit semantic agreement.
        runner_up_from_sql = out.loc[has_tag, "category"].values
        runner_up_score_from_sql = out.loc[has_tag, "category_score"].values
        out.loc[has_tag, "category"] = tier0.loc[has_tag, "category"].values
        out.loc[has_tag, "category_score"] = tier0.loc[has_tag, "category_score"].values
        # Prefer the Tier-0 runner-up (a second tag from a different
        # category); fall back to Tier 1's pick when only one tag mapped.
        tier0_ru = tier0.loc[has_tag, "category_runner_up"].values
        tier0_ru_other = tier0_ru == "Other"
        out.loc[has_tag, "category_runner_up"] = np.where(tier0_ru_other, runner_up_from_sql, tier0_ru)
        out.loc[has_tag, "category_runner_up_score"] = np.where(
            tier0_ru_other,
            runner_up_score_from_sql,
            tier0.loc[has_tag, "category_runner_up_score"].values,
        )
        out.loc[has_tag, "classifier_tier"] = "tag"

    # ---- Tier 2: LR rescue for residual low-confidence rows
    classifier = text_classifier.load(lr_model_path)
    if classifier is not None:
        # Only rows still on the SQL tier are eligible: Tier 0 wins were
        # authoritative and shouldn't be overridden by LR.
        sql_residual = out["classifier_tier"] == "sql"
        rescue_mask = sql_residual & (
            (out["category"] == "Other") | (out["category_score"] < _LR_RESCUE_SCORE_THRESHOLD)
        )
        if rescue_mask.any():
            preds = text_classifier.predict(
                classifier,
                df.loc[rescue_mask, ["question", "slug", "description"]],
            )
            promoted = preds["category"] != "Other"
            promote_idx = preds.index[promoted]
            keep_idx = preds.index[~promoted]
            out.loc[promote_idx, "category"] = preds.loc[promote_idx, "category"].values
            out.loc[promote_idx, "category_score"] = preds.loc[promote_idx, "posterior"].values
            out.loc[promote_idx, "classifier_tier"] = "lr"
            out.loc[keep_idx, "classifier_tier"] = "fallback"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out[_OUTPUT_COLS].to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path}")


# Used by tests / introspection: the score column names emitted by the SQL
# fragment, in the order classify_scores expects.
SCORE_COLUMNS: list[str] = [f"score_{_category_slug(c)}" for c in CATEGORY_PRIORITY]
