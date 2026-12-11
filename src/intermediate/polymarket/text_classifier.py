"""Tier-2 logistic-regression classifier for Polymarket market categories.

Used by ``build_market_categories`` as the fallback when the SQL keyword
classifier (Tier 1) returns ``"Other"`` or a low-confidence (``score <
1.0``) match. The model is a TF-IDF vectoriser + multinomial Logistic
Regression trained on a hand-labelled seed of ~480 markets. Posteriors
are exposed so downstream filtering can keep low-confidence predictions
in the ``"Other"`` bucket rather than forcing a confident-looking but
unsupported label.

Operational entry points:

* ``train(seed_csv, model_path)`` -- fit the model and write joblib.
* ``predict(model, market_rows)`` -- predict on a DataFrame of markets.
* ``load(model_path)`` -- load a previously-trained joblib.

The expected seed CSV columns are: ``market_id``, ``question``, ``slug``,
``description`` (optional), ``gold_category``. Categories must come from
``ALL_CATEGORIES``.

Model file: ``DATA_DIR/../data/models/category_lr.joblib`` by default
(committed to the repo when present).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.microstructure import ALL_CATEGORIES
from src.common.paths import DATA_DIR

DEFAULT_MODEL_PATH = (DATA_DIR.parent / "data" / "models" / "category_lr.joblib").resolve()
# Posterior threshold: predictions below this confidence stay in "Other".
DEFAULT_POSTERIOR_THRESHOLD = 0.4


@dataclass
class CategoryClassifier:
    """A trained classifier with its label vocabulary.

    The fields are chosen so the classifier can be persisted via
    ``joblib.dump`` and reloaded without depending on this module's
    private state.
    """

    pipeline: object  # sklearn Pipeline (TF-IDF + LogisticRegression)
    classes: tuple[str, ...]

    def predict_with_posterior(
        self, texts: list[str], threshold: float = DEFAULT_POSTERIOR_THRESHOLD
    ) -> list[tuple[str, float]]:
        """Predict (category, posterior) per text.

        Returns ``("Other", posterior)`` when the top class' posterior
        falls below ``threshold`` -- this avoids relocating low-confidence
        bias from "Other" to a real category.
        """
        if not texts:
            return []
        proba = self.pipeline.predict_proba(texts)  # type: ignore[attr-defined]
        top_idx = proba.argmax(axis=1)
        top_post = proba[np.arange(len(texts)), top_idx]
        out: list[tuple[str, float]] = []
        for idx, post in zip(top_idx, top_post):
            label = self.classes[idx]
            if post < threshold or label not in ALL_CATEGORIES:
                out.append(("Other", float(post)))
            else:
                out.append((label, float(post)))
        return out


def _texts_for_market(rows: pd.DataFrame) -> list[str]:
    """Combine question / slug / description into a single classifier input."""
    parts = [
        rows.get("question", "").fillna("").astype(str),
        rows.get("slug", "").fillna("").astype(str),
        rows.get("description", "").fillna("").astype(str),
    ]
    return [" || ".join(p for p in (q, s, d) if p) for q, s, d in zip(*parts)]


def train(
    seed_csv: Path | str,
    model_path: Path | str | None = None,
    min_df: int = 2,
    max_df: float = 0.95,
    C: float = 1.0,
) -> Path:
    """Train the LR classifier on a labelled seed CSV.

    Args:
        seed_csv: Path to a CSV with columns
            ``market_id, question, slug, description, gold_category``.
            ``gold_category`` must be in ``ALL_CATEGORIES``.
        model_path: Output joblib path. Defaults to ``DEFAULT_MODEL_PATH``.
        min_df, max_df, C: TF-IDF / LR hyperparameters. Defaults are
            conservative starting points; tune via the eval split.

    Returns:
        Path to the persisted joblib.
    """
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    seed_csv = Path(seed_csv)
    model_path = Path(model_path or DEFAULT_MODEL_PATH)

    seed = pd.read_csv(seed_csv)
    expected_cols = {"market_id", "question", "gold_category"}
    if not expected_cols.issubset(seed.columns):
        raise ValueError(f"seed CSV missing columns. Have {set(seed.columns)}; need at least {expected_cols}.")
    bad = ~seed["gold_category"].isin(ALL_CATEGORIES)
    if bad.any():
        raise ValueError(f"Invalid gold_category values in seed: {seed.loc[bad, 'gold_category'].unique().tolist()}")

    texts = _texts_for_market(seed)
    labels = seed["gold_category"].tolist()
    classes = tuple(sorted(set(labels)))

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_df=max_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "lr",
                LogisticRegression(
                    C=C,
                    max_iter=2_000,
                    class_weight="balanced",
                    multi_class="auto",
                    n_jobs=1,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(texts, labels)

    classifier = CategoryClassifier(pipeline=pipeline, classes=classes)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, model_path)
    return model_path


def load(model_path: Path | str | None = None) -> CategoryClassifier | None:
    """Load a trained classifier from joblib; return None if missing."""
    import joblib

    model_path = Path(model_path or DEFAULT_MODEL_PATH)
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def predict(
    classifier: CategoryClassifier,
    market_rows: pd.DataFrame,
    threshold: float = DEFAULT_POSTERIOR_THRESHOLD,
) -> pd.DataFrame:
    """Predict (category, posterior) for each row of ``market_rows``.

    Args:
        classifier: A loaded ``CategoryClassifier``.
        market_rows: DataFrame with at least ``question``; optionally
            ``slug`` and ``description``. Index is preserved.
        threshold: Minimum posterior to accept a non-Other label.

    Returns:
        DataFrame with columns ``category, posterior`` and the same index.
    """
    texts = _texts_for_market(market_rows)
    pairs = classifier.predict_with_posterior(texts, threshold=threshold)
    return pd.DataFrame(
        {
            "category": [p[0] for p in pairs],
            "posterior": [p[1] for p in pairs],
        },
        index=market_rows.index,
    )
