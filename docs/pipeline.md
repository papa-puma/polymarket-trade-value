# The pipeline, step by step

All paths are relative to the data folder (`./data` unless the environment variable `DATA_DIR` names
another place). Blocks are blocks of the Polygon ledger. A block takes about two seconds, and all
horizons are counted in blocks: 30 blocks for one minute, 150 for five minutes, 1,800 for one hour,
43,200 for one day, 302,400 for one week and 1,296,000 for one month.

## 1. Raw data (`make setup`)

| Folder | Content |
|---|---|
| `polymarket/trades/` | Trade records of the two exchange contracts: transaction, position in the block, block, maker, taker, amounts and contract ids. Blocks 40,000,176 to 82,120,997 |
| `polymarket/blocks/` | Block number and time stamp, up to block 82,468,430 |
| `polymarket/markets/` | One row per market as the venue describes it: question, contract ids, end date, volume, final prices of the outcomes |
| `polymarket/legacy_trades/` | Trade records of the venue's earlier trading mechanism. Not used by the paper |

When an incoming order is matched, the exchange writes one record for every resting order it executes
and one further record that sums them up and names the exchange contract as taker. The paper treats the
first kind as fills. The summing records are left out of all sums, and their prices stay in the sequence
of prices of the contract.

## 2. Shared tables (`make intermediates`, `scripts/build_intermediates.py`)

Each builder is a module in `src/intermediate/polymarket/` with a `build()` function and writes one
parquet file into `intermediate/`.

| File | Builder | Content |
|---|---|---|
| `token_resolution.parquet` | `build_token_resolution` | For every resolved market, which of its two contracts paid one dollar. A market is resolved when the final price of one outcome is above 0.99 and that of the other below 0.01 |
| `market_categories.parquet` | `build_market_categories` | Category of every market. First choice: the tags of the venue (`intermediate/market_tags.parquet`, mapped by `labels/tag_to_category.csv`). Then keywords in the question. Then a text classifier (`models/category_lr.joblib`) |
| `market_features.parquet` | `build_market_features` | End date, creation date, volume, resolution state and category of every market, with the blocks of the two dates |
| `trade_features.parquet` | `build_trade_features` | One row per trade record of a resolved market: block, maker, taker, signed size (positive when the taker buys), price, the price of the previous trade record of the contract, the price of the last trade record within 1 minute, 5 minutes, 1 hour and 1 day after it, and the outcome. About 26 GB |
| `address_corrective_impact_<category>.parquet` | `build_address_corrective_impact` | Per taker and category: number of fills, dollar volume, and the number of fills on the side of the outcome and against it. Used only for the groups formed on accuracy over the sample |

The trade table is built in 32 passes over the trade records, one per bucket of contract ids, and the
passes are then written into one file. A pass that is present is skipped, so the build resumes where it
stopped. The files in `intermediate/trade_features_buckets/` can be deleted afterwards.

## 3. The sample and the panels (`make panels`)

### `src/letter/build_market_ends.py` → `intermediate/letter/market_ends.parquet`

One row per resolved market with its category, its event and three blocks:

- `t_end`, the end used for the sample cut: the block of the scheduled end date, read as UTC. For
  markets without a usable end date, the block of the last trade record of the market.
- `t_public`, the block from which the outcome counts as public: the later of the scheduled end and the
  last trade record. From here on the price of the contract is the outcome. A scheduled end beyond the
  block table counts as the last block of that table.
- `t_known`, one day after `t_public`. A market enters the record of an investor from this block on.

The event of a market comes from the market tags. A market without an event forms an event of its own.

### `src/letter/build_wallet_record.py` → `wallet_market_pnl.parquet`, `wallet_record.parquet`

For every investor and every resolved market of the venue, in all categories: the profit at resolution
on the fills the investor took and on the fills the investor supplied, and the dollars traded. The
profit of a fill for the taker is signed size times (outcome minus price). The supplier holds the
opposite position at the same price. `wallet_record.parquet` holds the running totals per investor in
the order in which markets become known (`t_known`): profit, dollar volume and number of markets.

### `src/letter/build_panel.py` → `raw_<sample>.parquet`, `sample_<sample>.parquet`, `panel_<sample>.parquet`

Three stages for each of the samples Politics, Sports and Crypto.

1. `extract`: all trade records of the resolved markets of the category.
2. `sample`: the fills that enter the sample, with two further prices and one further block.
   - A fill enters if maker and taker are different accounts, neither is an exchange contract, the
     market has a volume of at least 1,000 dollars (or none recorded), a previous trade record of the
     contract exists, and the fill lies at least 43,200 blocks before `t_end`.
   - Added: the price of the last trade record of the contract within one week and within one month
     after the fill, and the block of the next fill that the same taker takes in the same market in a
     later block (the follow-up). Fills of one order share a block and are not follow-ups of each other.
   - `sample_counts_<sample>.json` holds fills, dollars and markets before and after the cut of one day
     before the end.
3. `panel`: one row per fill of the sample with
   - `s`, `p`, `y`: signed size, fill price and outcome,
   - `p_1m`, `p_5m`, `p_1h`, `p_1d`, `p_1w`, `p_1mo`: the price at each horizon. It is the outcome if
     the horizon reaches beyond `t_public`, else the price of the last trade record of the contract
     within the horizon, else the fill price,
   - `own_gap`: blocks until the follow-up, empty if there is none,
   - `rec_pnl`, `rec_vol`, `rec_markets`: the record of the taker at the fill, from all markets with
     `t_known` before the block of the fill: profit, dollar volume and number of markets,
   - the market, the event and the blocks of `market_ends`.

From the panel follow, per fill, the value at resolution `s (y - p)`, the markout `s (p(h) - p)` and the
remainder `s (y - p(h))`.

## 4. Estimates (`make tables`, `src/letter/tables.py`)

`run(sample)` writes all result files of one sample into `output/letter/`.

- **Groups by record.** Takers with fewer than five resolved markets in their record form the first
  group. The others fall into six bands of profit: a loss of 10,000 dollars or more, a loss of 1,000 to
  10,000 dollars, within 1,000 dollars of zero, and gains of 1,000 to 10,000, 10,000 to 100,000 and
  100,000 dollars or more (the top group).
- **Sums.** `build_cells` sums value, markouts and contracts per event, end day, group and flag.
  `group_table` turns the sums into cents per contract. `all_fills_table` does the same for all fills
  and adds the shares of gross value.
- **Intervals.** Events are resampled with replacement 2,000 times with a fixed seed (multinomial
  weights on the sums per event). Intervals are the 2.5th and 97.5th percentiles. One variant resamples
  the days on which markets end.
- **Differences between two groups.** `spread_test` gives the difference in value, markout and
  remainder at every horizon, and the change of the markout between horizons.
- **Variants.** Fills without a follow-up within one day (`nofollow`) or within the horizon
  (`own_free_gap`), fills at prices between 10 and 90 cents (`interior`), without the markets that end
  between October 2024 and January 2025 (`exq4`), without the ten takers with the largest dollar volume
  in the top group (`notop`), and within the same market and day (`within_market_day_gap`).
- **Comparisons within cells.** `matched_gap` compares two groups inside cells and averages the
  differences with the weights of a regression that has a fixed effect for every cell,
  `q_a q_b / (q_a + q_b)` with `q` the contracts of each group in the cell. Cells with one group only
  drop out. `volume_and_size_tests` uses it for takers with past gains against takers with past losses
  within the same event and band of past volume, for takers with a past volume of one million dollars
  or more against takers with less within the same event and sign of the record, and for the top group
  against the first group within the same event and band of order size. An order is the set of fills
  of one taker in one contract, block and direction.
- **Groups formed on accuracy over the sample.** `accuracy_groups` sorts takers with ten fills or more
  by the share of their fills on the side of the outcome. These groups appear in the online appendix
  only.

Keys of `summary_<sample>.json`: `sample` (counts), `takers` (takers per group), `composition` (shares
of the last day of trading and of the election months), and one entry `spread_<variant>` per
difference, each with `diff`, `lo` and `hi` per measure.

## 5. Tables and figures (`make exhibits`, `src/letter/exhibits.py`)

Reads the result files and writes the tables as LaTeX and the figures as PDF into `research/letter/`,
and every number that the text of the paper quotes into `output/letter/numbers_all.tex`. The step needs
no data beyond the result files.

## Settings

The builders limit the memory of DuckDB (5 to 9 GB, depending on the step) and write temporary files to
`tmp_duckdb/` inside the data folder. The limits are arguments or constants at the top of each module
and can be lowered on a smaller machine at the cost of time.
