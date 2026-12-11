# When the Outcome Is Observable: A Model-Free Decomposition of Trade Value by Horizon

Replication package for the paper by Oliver Padmaperuma and Andre Guettler (Ulm University).

Prediction market contracts pay one dollar or nothing, so the value of every trade at resolution is
observed. The paper splits this value into the part that the price delivers within a fixed time after the
trade (the markout) and the part that arrives later (the remainder), for every trade in resolved
Polymarket markets and for six horizons from one minute to one month. This repository holds the code
that builds the sample, computes every number, table and figure of the paper and its online appendix,
and the result files behind them.

## Contents

```
├── README.md
├── Makefile                 the steps below as make targets
├── pyproject.toml, uv.lock  Python environment (Python 3.9, pinned package versions)
├── scripts/
│   ├── download.sh          download and unpack the data release
│   ├── check_data.py        check that the download is the release the paper uses
│   ├── build_intermediates.py   shared tables built from the release
│   └── provenance/          how the market tags in data/intermediate/ were collected
├── src/
│   ├── common/              data paths, rules of the exchange's trade records
│   ├── intermediate/        builders of the shared tables
│   └── letter/              sample, panels, estimates, tables and figures of the paper
├── data/
│   ├── labels/, models/     labeled markets and the classifier used for market categories
│   └── intermediate/        market tags, and the counts of fills before the sample cut
├── output/letter/           result files behind every table and figure (CSV, JSON)
├── research/letter/         manuscript and online appendix (LaTeX, PDF), their tables and figures
├── docs/pipeline.md         every step: inputs, outputs, columns, rules
└── tests/
```

## The paper

`research/letter/main.pdf` is the manuscript and `research/letter/supplement.pdf` the online appendix.
`make paper` builds both from the LaTeX sources in the same folder. They use the class `cas-sc` of
Elsevier's CAS bundle, which is part of TeX Live. No number in the text is typed by hand: every number is
a macro from `research/letter/numbers.tex`, and the tables and figures are the generated files listed
below. `make exhibits` writes all of them from the result files. Building the PDFs needs a LaTeX
installation with `latexmk`.

## Requirements

- Linux or macOS, [uv](https://github.com/astral-sh/uv), and `zstd` for unpacking the download
  (`scripts/install-tools.sh` installs `zstd` and `aria2`).
- Python 3.9. The file `.python-version` selects it, and `uv.lock` then installs the package versions
  that produced the results of the paper (DuckDB 1.4.2, pandas 2.3.3, NumPy 2.0.2, SciPy 1.13.1).
- For the full build from the raw data: 16 GB of memory and about 150 GB of free disk space (36 GB for
  the compressed download, 46 GB unpacked, the rest for the tables built from it).

```bash
uv sync
uv run pytest tests/ -q     # a few seconds, needs no data
```

## Two ways to use this repository

**Rebuild the tables and figures from the result files (seconds, no download).** The folder
`output/letter/` holds the estimates with their intervals. This command writes all tables and figures of
the paper and the online appendix into `research/letter/` again:

```bash
make exhibits
```

**Replicate everything from the raw data (about a day of computing).** Follow the five steps below.

## Data

The paper uses the public data release of Becker (2026), which holds every trade record of the two
exchange contracts of Polymarket on the Polygon ledger together with the market descriptions and
outcomes:

> Becker, J. (2026). Prediction market analysis: Trade-level datasets for Polymarket and Kalshi.
> https://github.com/jon-becker/prediction-market-analysis

The release is one archive, `data.tar.zst`, at https://s3.jbecker.dev/data.tar.zst.

| | |
|---|---|
| Size of the archive | 36,020,641,508 bytes (about 36 GB) |
| Last modified on the server | 5 February 2026 |
| Trade records (`data/polymarket/trades/`) | 404,540,000 rows in 40,454 files, blocks 40,000,176 to 82,120,997 (March 2023 to 25 January 2026) |
| Earlier trade records (`data/polymarket/legacy_trades/`) | 2,207,336 rows in 221 files |
| Blocks with their time stamps (`data/polymarket/blocks/`) | 78,468,431 rows in 785 files, up to block 82,468,430 (2 February 2026) |
| Markets with outcomes (`data/polymarket/markets/`) | 408,863 rows in 41 files |

`make setup` downloads the archive and unpacks it into `data/`. `make check-data` compares the download
with the counts above. If the archive on the server has been replaced by a later release, the counts
differ, and the numbers of the paper cannot be reproduced exactly: later releases hold more trades and
more resolved markets.

Three small inputs are not part of the release and are stored in this repository:

- `data/intermediate/market_tags.parquet`: the tags and the event of every market, collected from the
  public interface of the venue with `scripts/provenance/backfill_market_tags.py`. The tags give the
  category of a market, and the event is the unit that the intervals of the paper resample. The venue
  can change tags over time, so the file is stored as it was used.
- `data/labels/`: the mapping from tags to categories, and markets labeled by hand for the classifier
  that assigns a category to markets without a usable tag.
- `data/models/category_lr.joblib`: that classifier.

By default all data live in `./data`, which is the simplest setup. The code reads the location from the
environment variable `DATA_DIR`. To keep the data on another drive, set it to a folder there that is
named `data`, move the unpacked release into it, and copy `data/labels`, `data/models` and
`data/intermediate` from this repository into it. The folders `output/` and `research/` are then written
next to that folder.

## Replication from the raw data

```bash
make setup           # 1. download and unpack the release (36 GB)
make check-data      #    compare it with the release the paper uses
make intermediates   # 2. shared tables: outcomes, categories, market features, the trade table
make panels          # 3. sample, record of every investor, one panel per sample
make tables          # 4. estimates and intervals, then tables and figures
```

| Step | What it does | Time on a laptop (8 cores, 16 GB) |
|---|---|---|
| `make setup` | Download and unpack | depends on the connection |
| `make intermediates` | Builds the table of all trade records of resolved markets with the price before each trade and 1 minute, 5 minutes, 1 hour and 1 day after it (26 GB), and the tables it needs | several hours |
| `make panels` | Applies the sample rules, adds the prices after one week and one month, computes the record of every investor at every trade, and writes one panel per sample (Politics, Sports, Crypto) | a few hours |
| `make tables` | Sums by group and event, resamples events, writes `output/letter/` and `research/letter/` | 7 minutes |

Every step can be run again on its own. The trade table is built in 32 parts and resumes where it
stopped. `docs/pipeline.md` describes every step with its inputs, outputs and rules.

The intervals come from resampling events with a fixed seed, so a rerun returns the same estimates and
the same intervals. Sums over hundreds of millions of rows are added up in parallel, which leaves
rounding noise beyond the tenth significant digit. The result files of a rerun are therefore not
identical byte for byte, while every number that the tables print is.

## What to expect

Size of the three samples (`output/letter/summary_<sample>.json`, key `sample`, written by `make tables`):

| Sample | Fills | Markets | Events | Investors who take fills |
|---|---|---|---|---|
| Politics | 34,051,034 | 16,414 | 4,758 | 1,143,537 |
| Sports | 29,676,041 | 48,440 | 22,459 | 1,067,030 |
| Crypto | 9,716,058 | 20,089 | 5,909 | 655,011 |

## Where each table and figure comes from

All estimates are computed in `src/letter/tables.py` and written to `output/letter/`. All tables and
figures are formatted in `src/letter/exhibits.py` and written to `research/letter/`.

| Exhibit | File in `research/letter/` | Result files in `output/letter/` | Computed by |
|---|---|---|---|
| Table 1, value of a fill by time after the fill | `tab_term.tex` | `term_structure_politics_main_event.csv` | `all_fills_table` |
| Table 2, markout and remainder by the record of the investor | `tab_record.tex` | `by_record_politics_main_event.csv`, `summary_politics.json` | `group_table`, `spread_test`, `volume_and_size_tests` |
| Figure 1, markout by past volume and sign of the record | `Figure_1.pdf` | `by_volume_politics.csv` | `volume_table` |
| Figure 2, the gap between two groups by time after the fill | `Figure_2.pdf` | `summary_politics.json` | `spread_test` |
| Table S1, the samples | `tab_s_samples.tex` | `summary_<sample>.json`, `data/intermediate/letter/sample_counts_<sample>.json` | `run`, `composition` |
| Table S2, Table 1 for Sports and Crypto | `tab_s_term.tex` | `term_structure_<sample>_main_event.csv` | `all_fills_table` |
| Tables S3 and S4, record groups in Sports and Crypto | `tab_s_record_sports.tex`, `tab_s_record_crypto.tex` | `by_record_<sample>_main_event.csv` | `group_table` |
| Table S5, the gap between the top group and the first group in all variants | `tab_s_gaps.tex` | `summary_<sample>.json` | `spread_test`, `own_free_gap`, `within_market_day_gap`, `volume_and_size_tests` |
| Tables S6 and S7, past volume and past profit | `tab_s_volgaps.tex`, `tab_s_volgaps_other.tex` | `summary_<sample>.json` | `volume_and_size_tests` |
| Table S8, markout by past volume and sign of the record | `tab_s_volume.tex` | `by_volume_<sample>.csv` | `volume_table` |
| Table S9, markout by size of the order | `tab_s_size.tex` | `by_size_<sample>.csv` | `size_table` |
| Table S10, change of the gap between horizons | `tab_s_drift.tex` | `summary_<sample>.json` | `spread_test`, `matched_gap` |
| Tables S11 to S14, variants of Table 2 in Politics | `tab_s_nofollow.tex`, `tab_s_exq4.tex`, `tab_s_interior.tex`, `tab_s_day.tex` | `by_record_politics_<variant>.csv` | `group_table` |
| Table S15, prices and outcomes | `tab_s_pattern.tex` | `price_pattern_politics.csv` | `price_pattern` |
| Table S16, markout and value across investors | `tab_s_agreement.tex` | `agreement_<sample>.csv` | `agreement_table` |
| Table S17, groups formed on accuracy over the sample | `tab_s_accuracy.tex` | `by_outcome_politics_main_event.csv` | `accuracy_groups`, `group_table` |
| Figure S1, markout of all record groups by time after the fill | `Figure_S1.pdf` | `by_record_politics_main_event.csv` | `group_table` |

Every number that the text of the paper quotes is written to `output/letter/numbers_all.tex` as a LaTeX
macro by `make tables` or `make exhibits`.

## Definitions in brief

A fill is one execution of a resting order against an incoming order. The investor who sends the
incoming order is the taker. For a fill of signed size `s` (positive when the taker buys) at price `p`
in a contract that pays `y` (one or zero), and with `p(h)` the price of the last trade of the contract
within the time `h` after the fill:

```
value at resolution   s (y - p)      =   markout   s (p(h) - p)   +   remainder   s (y - p(h))
```

If no trade follows within `h`, the fill price stands. If `h` reaches beyond the end of the market,
`p(h)` is the outcome. Group results are in cents per contract: 100 times the sum over the fills of a
group divided by the number of contracts traded. The record of a taker at a fill is the profit at
resolution on all earlier fills, taken and supplied, in markets that ended at least one day before the
fill. The past volume is the dollar volume of the same fills. Intervals come from resampling events,
the venue's groups of markets on one question, 2,000 times. `docs/pipeline.md` gives the full rules.

## Tests

```bash
make test    # unit tests on small synthetic data
make lint    # ruff
```

The tests cover the identity above, the rule for the price at a horizon, the sample rules, the record
of an investor, the sums behind the tables, the comparisons within cells, and the builders of the
shared tables.

## License and credits

The code builds on the open-source framework that accompanies the data release of Becker (2026) and is
distributed under the same MIT license (see `LICENSE`). Please cite the data release when you use the
data, and the paper when you use this code.

Contact: Oliver Padmaperuma, Institute of Strategic Management and Finance, Ulm University.
