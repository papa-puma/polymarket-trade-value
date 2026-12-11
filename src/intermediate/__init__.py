"""Builders of the shared intermediate tables.

Builders read the raw data under ``DATA_DIR/<platform>/`` and write derived
parquet files under ``DATA_DIR/intermediate/``. They produce no figures and
fetch nothing from the network; they are plain modules with a ``build()``
function.

Run individually:

    python -m src.intermediate.polymarket.build_token_resolution
"""
