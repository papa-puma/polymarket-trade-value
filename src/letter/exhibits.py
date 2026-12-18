"""Write the tables, the figure and the number macros of the letter into research/letter.

Reads the CSV and JSON files that ``src.letter.tables`` leaves in ``output/letter``.
Nothing in the text is typed by hand: every number comes from ``numbers.tex``.
"""

from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.letter.config import (  # noqa: E402
    CATEGORIES,
    HORIZON_BLOCKS,
    HORIZON_LABELS,
    LETTER_DIR,
    OUTPUT_DIR,
    PAPER_DIR,
)
from src.letter.tables import N_BOOT, RECORD_GROUPS, VOLUME_DECADES  # noqa: E402

HORIZONS = list(HORIZON_BLOCKS)
PANEL_NAMES = {"politics": "Politics", "sports": "Sports", "crypto": "Crypto"}

# Layout of the tables. The journal's template (cas-sc.cls) sets a table as a short title
# above the body and stretches the body to the width of the table. The guide for authors
# asks for notes below the body and for tables that can be read without the text, so every
# table repeats the definitions it needs.
VARDEF = r"Variable definitions: see Table~\ref{tab:vardef}."
VARDEF_PAPER = r"Variable definitions: see Table~A.1 of the paper."
PAIR = r"R@{\extracolsep{0pt}\hspace{0.5em}}l"  # an estimate and its interval, kept together
TAKER = "The taker is the investor who sends the incoming order."
SPLIT = (
    r"For a fill of $s$ contracts at price $p$, with $s$ positive when the taker buys, and a payoff $y$ of one "
    r"or zero, the value at resolution is $s\,(y-p)$, the markout is $s\,(p(h)-p)$ and the remainder is "
    r"$s\,(y-p(h))$. Here $p(h)$ is the price of the last trade of the contract within the horizon. If no trade "
    r"follows within the horizon, the fill price stands. If the horizon reaches beyond the end of the market, "
    r"$p(h)$ is the payoff."
)
SPLIT_SHORT = (
    r"For a fill of $s$ contracts at price $p$ with a payoff $y$ of one or zero, the value at resolution is "
    r"$s\,(y-p)$, the markout is $s\,(p(h)-p)$ and the remainder is $s\,(y-p(h))$, where $p(h)$ is the price of "
    r"the last trade of the contract within the horizon, or the payoff once the market has ended."
)
RECORD = (
    "The record is the profit of the taker at resolution on all fills taken and supplied, in all resolved markets "
    "of the venue that ended at least one day before the fill."
)
PAST_VOLUME = (
    "The past volume of a taker is the dollar volume of all fills taken and supplied in the resolved markets of "
    "the venue that ended at least one day before the fill."
)
SAME_VOLUME = (
    "takers with past gains of 1,000 dollars or more and takers with past losses of 1,000 dollars or more are "
    "compared within the same event and the same band of past volume. The bands are half powers of ten. The "
    "differences are averaged with the weights of a regression that has a fixed effect for every event and band"
)
SAME_SIGN = (
    "takers with a past volume of 1 million dollars or more (heavy) and takers with a smaller past volume "
    "(lighter) are compared within the same event and the same sign of the record, among takers with past gains "
    "or past losses of 1,000 dollars or more"
)
CENTS = "100 times the sum over the fills divided by the number of contracts traded"
EVENT = "An event is the venue's group of markets on one question."


def _plain(x: float, d: int = 2) -> str:
    """Number with d decimals, thousands separators for LaTeX math, and no negative zero."""
    if round(x, d) == 0:
        x = 0.0
    return f"{x:,.{d}f}".replace(",", "{,}")


def _f(x: float, d: int = 2) -> str:
    """Number for a table cell. Digits stay in the text font of the table, the minus sign is a true minus."""
    if round(x, d) == 0:
        x = 0.0
    s = f"{abs(x):,.{d}f}"
    return f"$-${s}" if x < 0 else s


def _bound(x: float, d: int = 2) -> str:
    """Bound of an interval. Unlike a cell, it keeps its minus sign when it rounds to zero.

    A lower bound of -0.002 printed as 0.00 would read as an interval that excludes zero.
    """
    s = f"{abs(x):,.{d}f}"
    return f"$-${s}" if x < 0 else s


def _ci(lo: float, hi: float, d: int = 2) -> str:
    return f"[{_bound(lo, d)}, {_bound(hi, d)}]"


def _read(name: str) -> pd.DataFrame | None:
    path = OUTPUT_DIR / name
    return pd.read_csv(path) if path.exists() else None


def _table(label: str, title: str, colspec: str, body: list[str], notes: str, pos: str = "p", size: str = "") -> str:
    """A table in the layout of the journal's template: title, body, notes below the body.

    ``size`` is a font size command for bodies that are too wide at the size of the template.
    """
    lines = [
        rf"\begin{{table}}[width=\textwidth,pos={pos}]",
        rf"\caption{{{title}}}",
        rf"\label{{{label}}}",
        *([size] if size else []),
        rf"\begin{{tabular*}}{{\tblwidth}}{{{colspec}}}",
        r"\toprule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\vspace{3pt}",
        rf"\parbox{{\tblwidth}}{{\footnotesize\emph{{Notes:}} {notes}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def table_term_structure(keys: list[str], label: str = "tab:term", paper: bool = True) -> str:
    """All fills, one row per horizon. Table 1 of the paper holds Politics, the online appendix the other samples."""
    body = [
        r"Horizon & Later price & \multicolumn{3}{c}{Value delivered (\%)} & Absolute & "
        r"\multicolumn{2}{c}{Markout} & \multicolumn{2}{c}{Remainder} \\",
        r"\cmidrule{3-5}",
        r" & (\%) & \multicolumn{2}{c}{All} & Market ended & markouts (\%) & \multicolumn{2}{c}{(cents per contract)} & "
        r"\multicolumn{2}{c}{(cents per contract)} \\",
    ]
    counts = []
    for i, key in enumerate(keys):
        t = _read(f"term_structure_{key}_main_event.csv")
        if t is None:
            continue
        r = t.iloc[0]
        summ = json.loads((OUTPUT_DIR / f"summary_{key}.json").read_text())["sample"]
        size = (
            f"{_f(summ['fills'] / 1e6, 1)} million fills, {_f(summ['markets'], 0)} markets, "
            f"{_f(summ['events'], 0)} events"
        )
        counts.append(size)
        body.append(r"\midrule")
        if len(keys) > 1:
            body.append(
                rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{Panel {chr(65 + i)}: {PANEL_NAMES[key]}}} ({size})}} \\"
            )
        for h in HORIZONS:
            body.append(
                f"{HORIZON_LABELS[h].capitalize()} & {_f(100 * r[f'seen_{h}'], 1)} & "
                f"{_f(100 * r[f'delivered_share_{h}'], 1)} & "
                f"{_ci(100 * r[f'delivered_share_{h}_lo'], 100 * r[f'delivered_share_{h}_hi'], 1)} & "
                f"{_f(100 * r[f'ended_share_{h}'], 1)} & "
                f"{_f(100 * r[f'gross_share_{h}'], 1)} & "
                f"{_f(r[f'markout_{h}'])} & {_ci(r[f'markout_{h}_lo'], r[f'markout_{h}_hi'])} & "
                f"{_f(r[f'remainder_{h}'])} & {_ci(r[f'remainder_{h}_lo'], r[f'remainder_{h}_hi'])} \\\\"
            )
        body.append(
            f"Resolution & & 100.0 & & 100.0 & 100.0 & {_f(r['value'])} & {_ci(r['value_lo'], r['value_hi'])} & & \\\\"
        )
    lead = "The table follows all fills of each sample."
    if len(keys) == 1:
        lead = f"The table follows all fills of the sample ({counts[0]})."
    notes = (
        f"{lead} A fill is one execution of a resting order against an "
        f"incoming order. {TAKER} {SPLIT} Later price is the share of fills for which a price after the fill "
        "exists within the horizon, a later fill of the contract or the payoff. Value delivered is the sum of the "
        "markouts, each counted with the sign of the value of its fill, as a share of the sum of absolute values. "
        "It does not depend on the direction of the fills and equals the share that an investor would see who "
        "took the side of the payoff in every fill. The column Market ended is the part of it that comes from "
        "fills whose market has ended within the horizon, so that the price is the payoff. "
        "Absolute markouts is the sum of absolute markouts as a share of the sum of absolute values. Markout and "
        "remainder are in cents per "
        f"contract, {CENTS}. The row Resolution reports the value at resolution. Brackets hold 95 percent "
        f"intervals from resampling events with replacement. {EVENT} {VARDEF if paper else VARDEF_PAPER}"
    )
    colspec = "@{}LR" + PAIR + "RR" + PAIR + PAIR + "@{}"
    names = " and ".join(PANEL_NAMES[k] for k in keys)
    title = f"The value of a fill by time after the fill, {names}."
    return _table(label, title, colspec, body, notes, pos="p" if paper else "!htbp")


def _group_rows(
    t: pd.DataFrame, order: list[tuple[str, str]], cols: list[str], takers: dict[str, int] | None = None
) -> list[str]:
    rows = []
    t = t.set_index("group")
    for code, label in order:
        if code not in t.index:
            continue
        r = t.loc[code]
        cells = [label, _f(100 * r["share_usd"], 1)]
        cis = ["", ""]
        if takers is not None:
            cells.insert(1, _f(takers.get(code, 0), 0))
            cis.insert(1, "")
        for c in cols:
            cells.append(_f(r[c]))
            cis.append(_ci(r[f"{c}_lo"], r[f"{c}_hi"]))
        rows.append(" & ".join(cells) + r" \\")
        rows.append(" & ".join(cis) + r" \\")
    return rows


MAIN_COLS = ["markout_1m", "markout_1d", "markout_1w", "remainder_1d", "value"]
GAP_LABEL = "Top group minus first group"
GAP_NOTE = (
    "The row Top group minus first group is the difference between takers with gains of 100,000 dollars or more "
    "and takers with fewer than five resolved markets, with its interval from the same resampling."
)
SAMEVOL_LABEL = "Gains minus losses, same past volume"
SAMESIGN_LABEL = "Heavy minus lighter traders, same sign"


def _gap_rows(key: str, variant: str, cols: list[str], label: str = GAP_LABEL, lead: int = 2) -> list[str]:
    """The difference between the top group and the newcomers, from the tests in summary_<key>.json."""
    sp = json.loads((OUTPUT_DIR / f"summary_{key}.json").read_text()).get(f"spread_{variant}")
    if sp is None or not any(c in sp for c in cols):
        return []
    cells = [label] + [""] * (lead - 1) + [_f(sp[c]["diff"]) if c in sp else "" for c in cols]
    cis = [""] * lead + [_ci(sp[c]["lo"], sp[c]["hi"]) if c in sp else "" for c in cols]
    return [" & ".join(cells) + r" \\", " & ".join(cis) + r" \\"]


MDE_SE = 2.8  # 1.96 + 0.84: a two-sided test at 5 percent with 80 percent power

SPLIT_ROWS = [("1m", "1h"), ("1h", "1d"), ("1d", "1w"), ("1w", "1mo")]


def table_split_gap(key: str = "politics") -> str:
    """Table 3 of the paper: the gap in the remainder at a horizon, split at the next horizon.

    The identity of the paper at two horizons h and h' gives R(h) = s (p(h') - p(h)) + R(h'), so in every
    row the remainder at h equals the change of the markout up to h' plus the remainder at h'. The change
    uses prices alone and is measured with far more precision than the remainder, which uses outcomes.
    """
    path = OUTPUT_DIR / f"summary_{key}.json"
    if not path.exists():
        return ""
    sp = json.loads(path.read_text())["spread_main_event"]

    def cell(name: str) -> str:
        d = sp[name]
        return f"{_f(d['diff'])} & {_ci(d['lo'], d['hi'])}"

    body = [
        r" & \multicolumn{2}{c}{Markout at $h$} & \multicolumn{2}{c}{Remainder at $h$} & "
        r"\multicolumn{2}{c}{Change of the markout} & \multicolumn{2}{c}{Remainder at $h'$} \\",
        r"From $h$ to $h'$ & \multicolumn{2}{c}{(1)} & \multicolumn{2}{c}{(2) = (3) + (4)} & "
        r"\multicolumn{2}{c}{from $h$ to $h'$ (3)} & \multicolumn{2}{c}{(4)} \\",
        r"\midrule",
    ]
    for a, b in SPLIT_ROWS:
        label = f"{HORIZON_LABELS[a].capitalize()} to {HORIZON_LABELS[b]}"
        body.append(
            f"{label} & {cell(f'markout_{a}')} & {cell(f'remainder_{a}')} & "
            f"{cell(f'drift_{a}_{b}')} & {cell(f'remainder_{b}')} \\\\"
        )
    body += [r"\midrule", f"Value at resolution, (1) + (2) & {cell('value')} & & & & & & \\\\"]
    notes = (
        "Every number is the difference between takers with gains of 100,000 dollars or more before the fill "
        "and takers with fewer than five resolved markets, in cents per contract, "
        f"{CENTS}. {TAKER} The record of a taker is the profit at resolution on all fills taken and supplied "
        "in all resolved markets that ended at least one day before the fill. For a fill of $s$ contracts at "
        "price $p$, with $s$ positive when the taker buys, and a payoff $y$ of one or zero, the markout at "
        "$h$ is $s\\,(p(h)-p)$ and the remainder is $s\\,(y-p(h))$, where $p(h)$ is the price of the last "
        "trade of the contract within $h$. Applied at two horizons, Equation~(\\ref{eq:split}) gives "
        "$s\\,(y-p(h)) = s\\,(p(h')-p(h)) + s\\,(y-p(h'))$: the remainder at $h$, column (2), is the change "
        "of the markout from $h$ to $h'$, column (3), plus the remainder at $h'$, column (4). Column (3) uses "
        "prices alone, columns (2) and (4) use the outcome. At every horizon (1) + (2) is the difference in "
        "the value at resolution. Brackets hold 95 percent intervals from resampling events with replacement. "
        f"{EVENT} {VARDEF}"
    )
    colspec = "@{}L" + PAIR * 4 + "@{}"
    title = (
        "The gap between investors with large past gains and investors without a record, split at two "
        "horizons, Politics."
    )
    return _table("tab:split", title, colspec, body, notes, size=r"\footnotesize")


def table_by_record(key: str = "politics", label: str = "tab:record", variant: str = "main_event") -> str:
    """Table 2: groups formed on the record before the fill, with the two gaps of the paper."""
    rec = _read(f"by_record_{key}_{variant}.csv")
    takers = json.loads((OUTPUT_DIR / f"summary_{key}.json").read_text())["takers"]
    body = [
        r" & Takers & Volume & \multicolumn{3}{c}{Markout} & Remainder & Value \\",
        r"\cmidrule{4-6}",
        r" & & (\%) & 1 minute & 1 day & 1 week & 1 day & \\",
        r"\midrule",
    ]
    body += _group_rows(rec, RECORD_GROUPS, MAIN_COLS, takers["by_record"])
    body += [r"\addlinespace", *_gap_rows(key, variant, MAIN_COLS, lead=3)]
    body += _gap_rows(key, "samesign_event", MAIN_COLS, label=SAMESIGN_LABEL, lead=3)
    body += _gap_rows(key, "samevol_event", MAIN_COLS, label=SAMEVOL_LABEL, lead=3)
    notes = (
        f"The table sorts every fill by the record of its taker before the fill. {TAKER} {RECORD} Takers with "
        f"fewer than five such markets form the first group. {GAP_NOTE} In the row {SAMESIGN_LABEL}, "
        f"{SAME_SIGN}. In the row {SAMEVOL_LABEL}, {SAME_VOLUME}. In both rows, events that hold one of the two "
        f"groups only drop out. {PAST_VOLUME} Takers is the number of takers with at least one fill "
        "in the group. A taker can appear in several groups, because the record changes over time. "
        "Volume is the group's "
        f"share of the dollars traded. All other columns are in cents per contract, {CENTS}. {SPLIT} Brackets "
        f"hold 95 percent intervals from resampling events with replacement. {EVENT} {VARDEF}"
    )
    title = f"Markout and remainder by the record of the taker before the fill, {PANEL_NAMES[key]}."
    return _table(label, title, "@{}LRRRRRRR@{}", body, notes, size=r"\footnotesize")


def table_accuracy(key: str = "politics") -> str:
    """Online appendix: the groups of the thesis chapter, formed on accuracy over the whole sample."""
    out = _read(f"by_outcome_{key}_main_event.csv")
    if out is None:
        return ""
    takers = json.loads((OUTPUT_DIR / f"summary_{key}.json").read_text())["takers"]
    body = [
        r" & Takers & Volume & \multicolumn{3}{c}{Markout} & Remainder & Value \\",
        r"\cmidrule{4-6}",
        r" & & (\%) & 1 minute & 1 day & 1 week & 1 day & \\",
        r"\midrule",
    ]
    order = [
        ("Informed", "High accuracy, high value per fill"),
        ("Market Maker", "Low accuracy, high volume"),
        ("Noise", "Other takers with ten fills or more"),
        ("inactive", "Fewer than ten fills"),
    ]
    body += _group_rows(out, order, MAIN_COLS, takers.get("by_outcome"))
    notes = (
        f"The table sorts takers by their accuracy over the whole sample, the share of their fills on the side "
        f"of the payoff: above 60 percent with an average absolute value per fill in the top decile (high), "
        "below 50 percent with a dollar volume in the top decile (low), both among takers with ten fills or "
        f"more in the sample of the thesis on which the paper is based. {TAKER} Takers is the number of takers "
        f"in the group. Volume is the group's share of the dollars traded. All other columns are in cents per "
        f"contract, {CENTS}. {SPLIT} Brackets hold 95 percent intervals from resampling events with "
        f"replacement. {EVENT} {VARDEF_PAPER}"
    )
    title = f"Markout and remainder by groups formed on realized accuracy, {PANEL_NAMES[key]}."
    return _table("tab:s_accuracy", title, "@{}LRRRRRRR@{}", body, notes, pos="!htbp", size=r"\footnotesize")


# Colors of the figure: one hue per side of the record, validated for color-blind separation
# (all pairs) and contrast with the palette validator of the chart guidelines. Line style
# and marker repeat the information, so the figure also reads in grayscale.
INK, RED, GRAY, BLUE = "#191919", "#ec4647", "#8c8c8c", "#257de0"
FIGURE_STYLES = {
    # code: (color, marker, line style, label)
    "new": (INK, "o", "-", "Fewer than five resolved markets"),
    "loss_big": (RED, "v", "-", "Loss of 10,000 dollars or more"),
    "loss": (RED, "v", "--", "Loss of 1,000 to 10,000 dollars"),
    "flat": (GRAY, "s", "-", "Within 1,000 dollars of zero"),
    "gain": (BLUE, "^", ":", "Gain of 1,000 to 10,000 dollars"),
    "gain_mid": (BLUE, "^", "--", "Gain of 10,000 to 100,000 dollars"),
    "gain_big": (BLUE, "^", "-", "Gain of 100,000 dollars or more"),
}
# Elsevier's artwork instructions: a vector file with embedded fonts, lettering in Arial,
# Helvetica or Times at 7 points or more in the printed size, and a width of 90, 140 or
# 190 millimeters. The figure is drawn at 140 millimeters. Liberation Sans has the metrics
# of Arial and is a TrueType font, which matplotlib embeds without loss (the Helvetica
# faces on this system are OpenType fonts that it embeds in a form PDF checkers warn about).
FIGURE_VOLUME_FILE = "Figure_1.pdf"  # the paper: the markout by past volume and sign of the past profit
FIGURE_GROUPS_FILE = "Figure_S1.pdf"  # the online appendix: the markout of all seven groups
VOLUME_TICKS = ["Below\n0.01", "0.01 to\n0.1", "0.1 to\n1", "1 to\n10", "10 or\nmore"]
FIGURE_WIDTH_MM = 140.0
# No creation date in the file, so that the same results give the same file byte for byte.
PDF_METADATA = {"CreationDate": None}
FIGURE_FONTS = ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "TeX Gyre Heros"]


def _figure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "sans-serif",
            "font.sans-serif": FIGURE_FONTS,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )


def _figure_axes(ax, labels: list[str]) -> None:
    ax.set_xticks(list(range(len(labels))))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.3, len(labels) - 1 + 0.45)
    ax.set_xlabel("Time after the fill")
    ax.set_ylabel("Cents per contract")
    ax.tick_params(colors="#4d4d4d")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")


def figure_volume(key: str = "politics") -> None:
    """Figure 1: the markout by past volume of the taker, for takers with past gains and with past losses.

    Two panels, one minute and one day after the fill. Both lines rise with past volume, and
    the line of the takers with gains lies above the line of the takers with losses: the two
    parts of the record that the paper separates. The level of the takers without a record is
    a horizontal line.
    """
    t = _read(f"by_volume_{key}.csv")
    if t is None:
        return
    t = t.set_index("group")
    _figure_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_MM / 25.4, 3.0))
    x = list(range(len(VOLUME_DECADES)))
    series = (("gain", BLUE, "^", "-", "Past gain"), ("loss", RED, "v", "--", "Past loss"))
    for ax, h in zip(axes, ("1m", "1d")):
        ax.yaxis.grid(True, color="#e7e7e7", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color="#c2c2c2", linewidth=0.9)
        none = t.loc["none", f"markout_{h}"]
        ax.axhline(none, color=INK, linewidth=1.1, linestyle=":", label="No record")
        for sgn, color, marker, ls, label in series:
            rows = [t.loc[f"{i}_{sgn}"] for i in x]
            y = [r[f"markout_{h}"] for r in rows]
            lo = [r[f"markout_{h}_lo"] for r in rows]
            hi = [r[f"markout_{h}_hi"] for r in rows]
            ax.fill_between(x, lo, hi, color=color, alpha=0.11, linewidth=0)
            ax.plot(x, y, marker=marker, linestyle=ls, color=color, linewidth=1.4, markersize=5.0, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(VOLUME_TICKS, fontsize=7)
        ax.set_xlim(-0.3, len(x) - 0.7)
        ax.set_title(f"{HORIZON_LABELS[h].capitalize()} after the fill", fontsize=8, loc="left", color=INK)
        ax.set_xlabel("Past volume of the taker (million dollars)")
        ax.tick_params(colors="#4d4d4d")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
    axes[0].set_ylabel("Markout (cents per contract)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in ("Past gain", "Past loss", "No record")]
    fig.legend(
        [handles[i] for i in order],
        ["Takers with past gains", "Takers with past losses", "Takers without a record"],
        frameon=False, fontsize=7.5, ncol=3, loc="lower center", handlelength=3.2,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(PAPER_DIR / FIGURE_VOLUME_FILE, metadata=PDF_METADATA)
    plt.close(fig)


def figure_term_structure(key: str = "politics") -> None:
    """Figure S1 of the online appendix: markout by horizon for all groups formed before the fill."""
    t = _read(f"by_record_{key}_main_event.csv")
    if t is None:
        return
    t = t.set_index("group")
    _figure_style()
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_MM / 25.4, 4.15))
    x = list(range(len(HORIZONS) + 1))
    ax.yaxis.grid(True, color="#e7e7e7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0.0, color="#c2c2c2", linewidth=0.9)
    for code, (color, marker, ls, label) in FIGURE_STYLES.items():
        if code not in t.index:
            continue
        r = t.loc[code]
        y = [r[f"markout_{h}"] for h in HORIZONS] + [r["value"]]
        if code in ("new", "gain_big"):
            lo = [r[f"markout_{h}_lo"] for h in HORIZONS] + [r["value_lo"]]
            hi = [r[f"markout_{h}_hi"] for h in HORIZONS] + [r["value_hi"]]
            ax.fill_between(x, lo, hi, color=color, alpha=0.10, linewidth=0)
        ax.plot(x, y, marker=marker, linestyle=ls, color=color, linewidth=1.4, markersize=5.0, label=label)
    _figure_axes(ax, [HORIZON_LABELS[h] for h in HORIZONS] + ["Resolution"])
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), handlelength=3.2)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / FIGURE_GROUPS_FILE, metadata=PDF_METADATA)
    plt.close(fig)


def _macro_name(s: str) -> str:
    """LaTeX macro names hold letters only."""
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
              "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}  # fmt: skip
    s = "".join(digits.get(ch, ch) for ch in s)
    return "".join(w[:1].upper() + w[1:] for w in re.split(r"[^A-Za-z]+", s) if w)


def numbers(keys: list[str]) -> str:
    """Every number of the text as a macro."""
    out = ["%% Generated by src/letter/exhibits.py. Do not edit by hand."]

    def add(name: str, value: str) -> None:
        out.append(rf"\newcommand{{\{name}}}{{{value}}}")

    def num(x: float, d: int = 2) -> str:
        s = f"{abs(x):,.{d}f}".replace(",", "{,}")
        return f"-{s}" if x < 0 and float(f"{x:.{d}f}") != 0 else s

    def bound(x: float, d: int = 2) -> str:
        """Bound of an interval: keeps its minus sign when it rounds to zero (see ``_bound``)."""
        s = f"{abs(x):,.{d}f}".replace(",", "{,}")
        return f"-{s}" if x < 0 else s

    add("nBoot", num(N_BOOT, 0))  # the number of resampled samples behind every interval
    for key in keys:
        path = OUTPUT_DIR / f"summary_{key}.json"
        if not path.exists():
            continue
        summ = json.loads(path.read_text())
        s = summ["sample"]
        k = _macro_name(key)
        add(f"n{k}FillsM", num(s["fills"] / 1e6, 1))
        add(f"n{k}Fills", num(s["fills"], 0))
        add(f"n{k}Markets", num(s["markets"], 0))
        add(f"n{k}Events", num(s["events"], 0))
        add(f"n{k}Takers", num(s["takers"], 0))
        add(f"n{k}UsdBn", num(s["usd"] / 1e9, 1))
        tk = summ.get("takers", {})
        for g_, n_ in tk.get("by_record", {}).items():
            add(f"{k}Takers{_macro_name(g_)}", num(n_, 0))
        for g_, n_ in tk.get("by_outcome", {}).items():
            add(f"{k}TakersOutcome{_macro_name(g_)}", num(n_, 0))
        if tk:
            add(f"{k}TopAccountsShare", num(100 * tk["top_group_share_largest_accounts"], 0))
        for part, c_ in summ.get("composition", {}).items():
            pp = _macro_name(part)
            add(f"{k}{pp}ShareUsd", num(100 * c_["share_usd"], 0))
            add(f"{k}{pp}ShareFills", num(100 * c_["share_fills"], 0))
            add(f"{k}{pp}ShareValue", num(100 * c_["share_gross_value"], 0))
            add(f"{k}{pp}DeliveredOnedPoints", num(100 * c_["delivered_1d_points"], 1))
            add(f"{k}{pp}DeliveredOnedWithin", num(100 * c_["delivered_1d_within"], 1))
        for name_, x_ in summ.get("volume_shares", {}).items():
            add(f"{k}Volume{_macro_name(name_)}", num(100 * x_, 0))
        for name_ in ("samevol_event", "samesign_event", "samesignloss_event", "topsamevol_event", "size_event"):
            sp_ = summ.get(f"spread_{name_}", {})
            if "covered_hi" in sp_:
                add(f"{k}{_macro_name(name_)}CoveredHi", num(100 * sp_["covered_hi"], 0))
                add(f"{k}{_macro_name(name_)}CoveredLo", num(100 * sp_["covered_lo"], 0))
        bv = _read(f"by_volume_{key}.csv")
        if bv is not None:
            for _, r_ in bv.iterrows():
                gg_ = _macro_name(str(r_["group"]))
                add(f"{k}Vol{gg_}Share", num(100 * r_["share_contracts"], 0))
                for c_ in ("markout_1m", "markout_1h", "markout_1d", "value"):
                    cc_ = _macro_name(c_)
                    add(f"{k}Vol{gg_}{cc_}", num(r_[c_]))
                    add(f"{k}Vol{gg_}{cc_}Lo", bound(r_[f"{c_}_lo"]))
                    add(f"{k}Vol{gg_}{cc_}Hi", bound(r_[f"{c_}_hi"]))
        bs = _read(f"by_size_{key}.csv")
        if bs is not None:
            for i_, r_ in bs.iterrows():
                ii_ = _macro_name(str(i_))
                for c_ in ("markout_1m", "markout_1h", "markout_1d"):
                    cc_ = _macro_name(c_)
                    add(f"{k}Size{ii_}Top{cc_}", num(r_[f"top_{c_}"]))
                    add(f"{k}Size{ii_}First{cc_}", num(r_[f"first_{c_}"]))
                    add(f"{k}Size{ii_}Gap{cc_}", num(r_[f"gap_{c_}"]))
        within = summ.get("spread_within_event", {})
        if within:
            add(f"{k}WithinCoveredTop", num(100 * within["covered_top"], 0))
            add(f"{k}WithinCoveredNew", num(100 * within["covered_new"], 0))
        own = summ.get("spread_ownfree_event", {})
        for h in HORIZONS:
            if f"markout_{h}" in own:
                hh = _macro_name(h)
                add(f"{k}OwnfreeKeptTop{hh}", num(100 * own[f"markout_{h}"]["kept_top"], 0))
                add(f"{k}OwnfreeKeptNew{hh}", num(100 * own[f"markout_{h}"]["kept_new"], 0))
        t = _read(f"term_structure_{key}_main_event.csv")
        r = t.iloc[0]
        add(f"{k}ValueAll", num(r["value"]))
        add(f"{k}ValueAllLo", bound(r["value_lo"]))
        add(f"{k}ValueAllHi", bound(r["value_hi"]))
        add(f"{k}UsdValueAllM", num(r["usd_value"] / 1e6, 1))
        # the loss of all takers at resolution, the part of it that the markout shows after one minute,
        # and how many times narrower the interval of that markout is than the interval of the value
        add(f"{k}LossAll", num(-r["value"]))
        if r["value"]:
            add(f"{k}MarkoutOnemShareOfValue", num(100 * r["markout_1m"] / r["value"], 0))
        if r["markout_1m_hi"] > r["markout_1m_lo"]:
            ratio = (r["value_hi"] - r["value_lo"]) / (r["markout_1m_hi"] - r["markout_1m_lo"])
            add(f"{k}MarkoutOnemNarrower", num(ratio, 0))
        for h in HORIZONS:
            hh = _macro_name(h)
            add(f"{k}Gross{hh}", num(100 * r[f"gross_share_{h}"], 1))
            add(f"{k}Gross{hh}Round", num(100 * r[f"gross_share_{h}"], 0))
            add(f"{k}Delivered{hh}", num(100 * r[f"delivered_share_{h}"], 1))
            add(f"{k}Delivered{hh}Round", num(100 * r[f"delivered_share_{h}"], 0))
            add(f"{k}Delivered{hh}Lo", bound(100 * r[f"delivered_share_{h}_lo"], 1))
            add(f"{k}Delivered{hh}Hi", bound(100 * r[f"delivered_share_{h}_hi"], 1))
            add(f"{k}Ended{hh}", num(100 * r[f"ended_share_{h}"], 1))
            add(f"{k}Ended{hh}Round", num(100 * r[f"ended_share_{h}"], 0))
            add(f"{k}Seen{hh}", num(100 * r[f"seen_{h}"], 0))
            add(f"{k}MarkoutAll{hh}", num(r[f"markout_{h}"]))
            add(f"{k}MarkoutAll{hh}Lo", bound(r[f"markout_{h}_lo"]))
            add(f"{k}MarkoutAll{hh}Hi", bound(r[f"markout_{h}_hi"]))
            add(f"{k}RemainderAll{hh}", num(r[f"remainder_{h}"]))
            add(f"{k}UsdMarkoutAll{hh}M", num(r[f"usd_markout_{h}"] / 1e6, 1))
        for variant in ("main_event", "main_day", "nofollow_event", "exq4_event", "interior_event", "notop_event"):
            g = _read(f"by_record_{key}_{variant}.csv")
            if g is None:
                continue
            v = _macro_name(variant)
            for _, r in g.iterrows():
                gg = _macro_name(r["group"])
                if variant == "main_event":
                    add(f"{k}{gg}Share", num(100 * r["share_usd"], 0))
                    add(f"{k}{gg}UsdValueM", num(r["usd_value"] / 1e6, 1))
                    add(f"{k}{gg}FillsM", num(r["fills"] / 1e6, 1))
                    add(f"{k}{gg}UsdPerFill", num(r["usd"] / r["fills"], 0))
                if r["value"]:
                    add(f"{k}{v}{gg}ShareOned", num(100 * r["markout_1d"] / r["value"], 0))
                add(f"{k}{v}{gg}MarkoutOnedBp", num(1e4 * r["usd_markout_1d"] / r["usd"], 0))
                if variant == "main_event":
                    add(f"{k}Abs{gg}MarkoutOnedBp", num(abs(1e4 * r["usd_markout_1d"] / r["usd"]), 0))
                add(f"{k}{v}{gg}ValueBp", num(1e4 * r["usd_value"] / r["usd"], 0))
                for c in (
                    "value",
                    "markout_1m",
                    "markout_1h",
                    "markout_1d",
                    "markout_1w",
                    "markout_1mo",
                    "remainder_1d",
                    "remainder_1w",
                ):
                    cc = _macro_name(c)
                    add(f"{k}{v}{gg}{cc}", num(r[c]))
                    if variant == "main_event":
                        add(f"{k}Abs{gg}{cc}", num(abs(r[c])))
                    add(f"{k}{v}{gg}{cc}Lo", bound(r[f"{c}_lo"]))
                    add(f"{k}{v}{gg}{cc}Hi", bound(r[f"{c}_hi"]))
                if variant == "main_event":
                    # the share delivered within one day on the fills of the group (no direction)
                    add(f"{k}{gg}DeliveredOned", num(100 * r["delivered_share_1d"], 1))
        for name, sp in summ.items():
            if not name.startswith("spread_"):
                continue
            if not isinstance(sp, dict):
                continue
            v = _macro_name(name.replace("spread_", ""))
            for c, d in sp.items():
                if not isinstance(d, dict) or "diff" not in d:
                    continue
                cc = _macro_name(c)
                add(f"{k}Spread{v}{cc}", num(d["diff"]))
                add(f"{k}Spread{v}{cc}Lo", bound(d["lo"]))
                add(f"{k}Spread{v}{cc}Hi", bound(d["hi"]))
                # the smallest gap that a test at the 5 percent level finds with 80 percent power,
                # 2.8 standard errors, the standard error taken from the width of the 95 percent interval
                add(f"{k}Spread{v}{cc}Mde", num(MDE_SE * (d["hi"] - d["lo"]) / (2 * 1.96), 1))
        cpath = LETTER_DIR / f"sample_counts_{key}.json"
        if cpath.exists():
            c_ = json.loads(cpath.read_text())
            add(f"{k}FillsBeforeCutM", num(c_["fills_before_end_cut"] / 1e6, 1))
            add(f"{k}UsdBeforeCutBn", num(c_["usd_before_end_cut"] / 1e9, 2))
            add(f"{k}CutShareUsd", num(100 * (1 - c_["usd"] / c_["usd_before_end_cut"]), 0))
            add(f"{k}CutShareFills", num(100 * (1 - c_["fills"] / c_["fills_before_end_cut"]), 0))
            add(f"{k}CutShareMarkets", num(100 * (1 - c_["markets"] / c_["markets_before_end_cut"]), 0))
        nf = _read(f"term_structure_{key}_nofollow_event.csv")
        if nf is not None:
            add(f"{k}NofollowFillsShare", num(100 * nf["fills"].iloc[0] / t["fills"].iloc[0], 0))
        ex = _read(f"term_structure_{key}_exq4_event.csv")
        if ex is not None:
            for h in HORIZONS:
                hh = _macro_name(h)
                add(f"{k}ExqGross{hh}", num(100 * ex[f"gross_share_{h}"].iloc[0], 1))
                add(f"{k}ExqDelivered{hh}", num(100 * ex[f"delivered_share_{h}"].iloc[0], 1))
                add(f"{k}ExqDelivered{hh}Lo", bound(100 * ex[f"delivered_share_{h}_lo"].iloc[0], 1))
                add(f"{k}ExqDelivered{hh}Hi", bound(100 * ex[f"delivered_share_{h}_hi"].iloc[0], 1))
        o = _read(f"by_outcome_{key}_main_event.csv")
        if o is not None:
            for _, r in o.iterrows():
                gg = _macro_name(r["group"])
                for c in ("value", "markout_1m", "markout_1d", "markout_1w", "markout_1mo", "remainder_1d"):
                    cc = _macro_name(c)
                    add(f"{k}Outcome{gg}{cc}", num(r[c]))
                    add(f"{k}Outcome{gg}{cc}Lo", bound(r[f"{c}_lo"]))
                    add(f"{k}Outcome{gg}{cc}Hi", bound(r[f"{c}_hi"]))
                add(f"{k}Outcome{gg}ShareOned", num(100 * r["markout_1d"] / r["value"], 0) if r["value"] else "0")
                add(f"{k}Outcome{gg}ShareOnemo", num(100 * r["markout_1mo"] / r["value"], 0) if r["value"] else "0")
                add(f"{k}Outcome{gg}DeliveredOned", num(100 * r["delivered_share_1d"], 1))
                add(f"{k}Outcome{gg}DeliveredOnedRound", num(100 * r["delivered_share_1d"], 0))
                add(f"{k}Outcome{gg}UsdValueM", num(r["usd_value"] / 1e6, 1))
        a = _read(f"agreement_{key}.csv")
        if a is not None:
            for _, r in a.iterrows():
                hh = _macro_name(r["horizon"])
                add(f"{k}Spearman{hh}", num(r["spearman"]))
                add(f"{k}SameSign{hh}", num(100 * r["same_sign"], 0))
            add(f"{k}Investors", num(a["investors"].iloc[0], 0))
    used = set()
    for tex in PAPER_DIR.glob("*.tex"):
        if tex.name != "numbers.tex":
            used |= set(re.findall(r"\\([A-Za-z]+)", tex.read_text()))
    kept = [out[0]] + [ln for ln in out[1:] if re.match(r"\\newcommand\{\\([A-Za-z]+)\}", ln).group(1) in used]
    (OUTPUT_DIR / "numbers_all.tex").write_text("\n".join(out) + "\n")
    return "\n".join(kept) + "\n"


def table_supplement_record(key: str, variant: str, label: str, what: str) -> str:
    """A table like Table 2 for another sample or variant (online appendix)."""
    cols = ["markout_1h", "markout_1d", "markout_1w", "remainder_1d", "remainder_1w", "value"]
    rec = _read(f"by_record_{key}_{variant}.csv")
    if rec is None:
        return ""
    cluster = "days on which markets end" if variant.endswith("_day") else "events"
    n_clusters = f"{int(rec['n_clusters'].iloc[0]):,}"
    body = [
        r" & Volume & \multicolumn{3}{c}{Markout} & \multicolumn{2}{c}{Remainder} & Value \\",
        r"\cmidrule{3-5} \cmidrule{6-7}",
        r" & (\%) & 1 hour & 1 day & 1 week & 1 day & 1 week & \\",
        r"\midrule",
    ]
    body += _group_rows(rec, RECORD_GROUPS, cols)
    body += [r"\addlinespace", *_gap_rows(key, variant, cols)]
    notes = (
        f"The table sorts every fill by the record of its taker before the fill. {TAKER} {RECORD} Takers with "
        f"fewer than five such markets form the first group. {GAP_NOTE} Volume is the group's share of the "
        "dollars traded. "
        f"All other columns are in cents per contract, {CENTS}. {SPLIT} Brackets hold 95 percent intervals from "
        f"resampling {cluster} with replacement ({n_clusters} clusters). {VARDEF_PAPER}"
    )
    title = f"Markout and remainder by the record of the taker before the fill, {what}."
    return _table(label, title, "@{}LRRRRRRR@{}", body, notes, pos="!htbp", size=r"\footnotesize")


GAP_COLS = ["markout_1m", "markout_1h", "markout_1d", "markout_1w", "remainder_1d", "remainder_1w", "value"]
# Variants of the sample and of the inference, with the label of their row. "ownfree" has markouts only.
GAP_VARIANTS = [
    ("main_event", "All fills"),
    ("nofollow_event", "No follow-up within one day"),
    ("ownfree_event", "No follow-up within the horizon"),
    ("notop_event", "Without the ten largest accounts"),
    ("within_event", "Within market and day"),
    ("size_event", "Within event and order size"),
    ("exq4_event", "Without the election months"),
    ("interior_event", "Fill prices of 10 to 90 cents"),
    ("main_day", "Clusters by end day"),
]
GAP_ALL_SAMPLES = ("main_event", "nofollow_event", "ownfree_event", "notop_event", "within_event", "size_event")
# Rows of the tables on past volume and past profit: a sub-heading (a string) or a variant with its label.
VARIANT_ROWS = [
    ("", "All fills"),
    ("nofollow", "No follow-up within one day"),
    ("notop", "Without the ten largest accounts"),
    ("size", "Same order size as well"),
    ("exq", "Without the election months"),
    ("interior", "Fill prices of 10 to 90 cents"),
]
VOLUME_ROWS_MAIN: list = (
    ["Gains minus losses, same event and band of past volume"]
    + [(f"samevol{v}_event", label) for v, label in VARIANT_ROWS]
    + [("samevol_day", "Same end day in place of the event")]
    + ["Heavy minus lighter traders, same event and sign of the record"]
    + [(f"samesign{v}_event", label) for v, label in VARIANT_ROWS]
    + [("samesign_day", "Same end day in place of the event"), ("samesignloss_event", "Takers with past losses only")]
    + ["Other comparisons"]
    + [
        ("topsamevol_event", "Top group minus other takers"),
        ("heavyloss_event", "Heavy with losses minus first group"),
    ]
)
VOLUME_ROWS_OTHER: list = [
    ("samevol_event", "Gains minus losses, same past volume"),
    ("samesign_event", "Heavy minus lighter traders, same sign"),
    ("samesignloss_event", "The same, takers with past losses only"),
    ("topsamevol_event", "Top group minus other takers"),
    ("heavyloss_event", "Heavy with losses minus first group"),
]
GAP_ROW_NOTES = {
    "main_event": "all fills of the sample",
    "nofollow_event": (
        "fills that the taker does not follow up within one day, where a follow-up is a later fill that the same "
        "taker takes in the same market in a later block"
    ),
    "ownfree_event": "fills that the taker does not follow up within the horizon of the column",
    "notop_event": "all fills without those of the ten takers with the largest dollar volume in the top group",
    "within_event": (
        "the difference between the two groups within the same market and the same day of 43,200 blocks, "
        "averaged over all markets and days in which both groups take fills"
    ),
    "size_event": (
        r"the difference between the two groups within the same event and the same band of order size "
        r"(Table~\ref{tab:s_size})"
    ),
    "exq4_event": "all fills without the markets that end between October 2024 and January 2025",
    "interior_event": "fills at prices between 10 and 90 cents",
    "main_day": "all fills, with intervals from resampling the days on which markets end",
}


def _gap_rows_note(
    keys: list[str],
    cols: list[str],
    variants: list[tuple[str, str]] = GAP_VARIANTS,
    all_samples: tuple[str, ...] = GAP_ALL_SAMPLES,
) -> str:
    """The rows of a gap table in words, for the rows that the table prints."""
    printed = []
    for variant, _ in variants:
        for key in keys:
            sp = json.loads((OUTPUT_DIR / f"summary_{key}.json").read_text()).get(f"spread_{variant}", {})
            shown = key == "politics" or variant in all_samples
            if shown and any(c in sp for c in cols) and variant not in printed:
                printed.append(variant)
    parts = [GAP_ROW_NOTES[v] for v in printed]
    return "Rows, in the order of the table: " + ". ".join(p[:1].upper() + p[1:] for p in parts) + "."


def _gap_body(
    keys: list[str],
    cols: list[str],
    n_cols: int,
    variants: list[tuple[str, str]] = GAP_VARIANTS,
    all_samples: tuple[str, ...] = GAP_ALL_SAMPLES,
) -> list[str]:
    body = []
    for key in keys:
        body.append(r"\midrule")
        body.append(rf"\multicolumn{{{n_cols}}}{{@{{}}l}}{{\emph{{{PANEL_NAMES[key]}}}}} \\")
        for variant, label in variants:
            if key != "politics" and variant not in all_samples:
                continue
            body += _gap_rows(key, variant, cols, label=label, lead=1)
    return body


def table_gaps(keys: list[str]) -> str:
    """Online appendix: the gap between the top group and the newcomers, all samples and variants."""
    body = [
        r" & \multicolumn{4}{c}{Markout} & \multicolumn{2}{c}{Remainder} & Value \\",
        r"\cmidrule{2-5} \cmidrule{6-7}",
        r" & 1 minute & 1 hour & 1 day & 1 week & 1 day & 1 week & \\",
    ]
    body += _gap_body(keys, GAP_COLS, len(GAP_COLS) + 1)
    notes = (
        "Every number is the difference between takers with gains of 100,000 dollars or more before the fill and "
        f"takers with fewer than five resolved markets, in cents per contract, {CENTS}. {RECORD} "
        f"{SPLIT_SHORT} {_gap_rows_note(keys, GAP_COLS)} In all other rows the intervals come from resampling events. "
        f"Brackets hold 95 percent intervals. {VARDEF_PAPER}"
    )
    title = "The gap between investors with large past gains and investors without a record."
    colspec = "@{}L" + "R" * len(GAP_COLS) + "@{}"
    return _table("tab:s_gaps", title, colspec, body, notes, pos="!htbp", size=r"\footnotesize")


DRIFT_COLS = [("1m", "1h"), ("1h", "1d"), ("1d", "1w"), ("1w", "1mo")]


def table_drift(keys: list[str]) -> str:
    """Online appendix: the change of the gap in the markout from one horizon to the next."""
    head = " & ".join(f"{HORIZON_LABELS[a]} to {HORIZON_LABELS[b]}" for a, b in DRIFT_COLS)
    body = [f" & {head} \\\\"]
    cols = [f"drift_{a}_{b}" for a, b in DRIFT_COLS]
    body += _gap_body(keys, cols, len(cols) + 1)
    same = _gap_rows("politics", "samesign_event", cols, label=SAMESIGN_LABEL + ", Politics", lead=1)
    same += _gap_rows("politics", "samevol_event", cols, label=SAMEVOL_LABEL + ", Politics", lead=1)
    if same:
        body += [r"\midrule", *same]
    notes = (
        "Every number is the change of the markout between two horizons, as the difference between takers with "
        "gains of 100,000 dollars or more before the fill and takers with fewer than five resolved markets, in "
        f"cents per contract, {CENTS}. The change of the markout between two horizons is $s$ times the change of "
        f"the price between them. {SPLIT_SHORT} The last two rows hold the two comparisons of "
        r"Table~\ref{tab:s_volgaps} in place of the two groups: heavy against lighter traders at the same sign of "
        "the record, and takers with past gains against takers with past losses at the same past volume. "
        f"{_gap_rows_note(keys, cols)} In all other rows the intervals come from resampling events. "
        f"Brackets hold 95 percent intervals. {VARDEF_PAPER}"
    )
    title = "The change of the gap in the markout between horizons."
    colspec = "@{}L" + "R" * len(cols) + "@{}"
    return _table("tab:s_drift", title, colspec, body, notes, pos="!htbp", size=r"\footnotesize")


VOLUME_GAP_HEAD = [
    r" & \multicolumn{4}{c}{Markout} & \multicolumn{2}{c}{Remainder} & Value \\",
    r"\cmidrule{2-5} \cmidrule{6-7}",
    r" & 1 minute & 1 hour & 1 day & 1 week & 1 day & 1 week & \\",
]
VOLUME_GAP_NOTE = (
    f"All numbers are differences between two groups of takers in cents per contract, {CENTS}. In the "
    f"comparison of gains and losses, {SAME_VOLUME}. In the comparison of heavy and lighter traders, {SAME_SIGN}, "
    "with weights of the same kind. Cells that hold one of the two groups only drop out."
)
VOLUME_GAP_OTHER = (
    "The top group, takers with gains of 100,000 dollars or more, is compared with all other takers with five or "
    "more resolved markets within the same event and band of past volume. Heavy traders with past losses are "
    "compared with takers with fewer than five resolved markets within the same event."
)


def _volume_rows(key: str, items: list, cols: list[str]) -> list[str]:
    body = []
    for item in items:
        if isinstance(item, str):
            body += [r"\addlinespace", rf"\multicolumn{{{len(cols) + 1}}}{{@{{}}l}}{{\emph{{{item}}}}} \\"]
        else:
            body += _gap_rows(key, item[0], cols, label=item[1], lead=1)
    return body


def table_volume_gaps(key: str = "politics") -> str:
    """Online appendix: past volume and past profit of the taker, each with the other held fixed, Politics."""
    body = [*VOLUME_GAP_HEAD, r"\midrule", *_volume_rows(key, VOLUME_ROWS_MAIN, GAP_COLS)[1:]]
    notes = (
        f"{VOLUME_GAP_NOTE} Rows of the first two blocks: all fills of these takers. Fills that the taker does not "
        "follow up within one day, where a follow-up is a later fill that the same taker takes in the same market "
        "in a later block. Without the ten takers with the largest dollar volume in the top group. With the band "
        r"of order size added to the cell (Table~\ref{tab:s_size}). Without the markets that end between October "
        "2024 and January 2025. Fills at prices between 10 and 90 cents. The comparison within markets that end "
        "on the same day in place of the same event, with these days resampled. The last row of the second block "
        f"keeps the takers with past losses. {VOLUME_GAP_OTHER} {RECORD} {PAST_VOLUME} {SPLIT_SHORT} Brackets "
        f"hold 95 percent intervals from resampling events, unless a row says otherwise. {VARDEF_PAPER}"
    )
    title = f"Past volume and past profit of the taker: differences between groups, {PANEL_NAMES[key]}."
    colspec = "@{}L" + "R" * len(GAP_COLS) + "@{}"
    return _table("tab:s_volgaps", title, colspec, body, notes, pos="!htbp", size=r"\footnotesize")


def table_volume_gaps_other(keys: list[str]) -> str:
    """Online appendix: the main rows of the table on past volume and past profit for the other samples."""
    body = list(VOLUME_GAP_HEAD)
    for key in keys:
        body += [r"\midrule", rf"\multicolumn{{{len(GAP_COLS) + 1}}}{{@{{}}l}}{{\emph{{{PANEL_NAMES[key]}}}}} \\"]
        body += _volume_rows(key, VOLUME_ROWS_OTHER, GAP_COLS)
    notes = (
        f"{VOLUME_GAP_NOTE} {VOLUME_GAP_OTHER} {RECORD} {PAST_VOLUME} {SPLIT_SHORT} Brackets hold 95 percent "
        f"intervals from resampling events. {VARDEF_PAPER}"
    )
    names = " and ".join(PANEL_NAMES[k] for k in keys)
    title = f"Past volume and past profit of the taker: differences between groups, {names}."
    colspec = "@{}L" + "R" * len(GAP_COLS) + "@{}"
    return _table("tab:s_volgaps_other", title, colspec, body, notes, pos="!htbp", size=r"\footnotesize")


VOLUME_LEVEL_COLS = ["markout_1m", "markout_1d", "value"]


def table_volume_levels(keys: list[str]) -> str:
    """Online appendix: markout by past volume of the taker and sign of the past profit."""
    body = [
        r" & \multicolumn{2}{c}{Contracts (\%)} & \multicolumn{2}{c}{Markout, 1 minute} & "
        r"\multicolumn{2}{c}{Markout, 1 day} & \multicolumn{2}{c}{Value} \\",
        r"\cmidrule{2-3} \cmidrule{4-5} \cmidrule{6-7} \cmidrule{8-9}",
        r"Past volume of the taker & Loss & Gain & Loss & Gain & Loss & Gain & Loss & Gain \\",
    ]
    for key in keys:
        t = _read(f"by_volume_{key}.csv")
        if t is None:
            continue
        t = t.set_index("group")
        body.append(r"\midrule")
        body.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{PANEL_NAMES[key]}}}}} \\")
        for i, (label, _) in enumerate(VOLUME_DECADES):
            cells, cis = [label], [""]
            for sgn in ("loss", "gain"):
                g = f"{i}_{sgn}"
                cells.append(_f(100 * t.loc[g, "share_contracts"], 1) if g in t.index else "")
                cis.append("")
            for c in VOLUME_LEVEL_COLS:
                for sgn in ("loss", "gain"):
                    g = f"{i}_{sgn}"
                    cells.append(_f(t.loc[g, c]) if g in t.index else "")
                    cis.append(_ci(t.loc[g, f"{c}_lo"], t.loc[g, f"{c}_hi"]) if g in t.index else "")
            body += [" & ".join(cells) + r" \\", " & ".join(cis) + r" \\"]
        if "none" in t.index:
            r = t.loc["none"]
            cells = [
                "Fewer than five resolved markets",
                rf"\multicolumn{{2}}{{c}}{{{_f(100 * r['share_contracts'], 1)}}}",
            ]
            cis = ["", r"\multicolumn{2}{c}{}"]
            for c in VOLUME_LEVEL_COLS:
                cells.append(rf"\multicolumn{{2}}{{c}}{{{_f(r[c])}}}")
                cis.append(rf"\multicolumn{{2}}{{c}}{{{_ci(r[f'{c}_lo'], r[f'{c}_hi'])}}}")
            body += [r"\addlinespace", " & ".join(cells) + r" \\", " & ".join(cis) + r" \\"]
    notes = (
        f"The table sorts the fills of takers with five or more resolved markets by the past volume of the taker "
        f"and by the sign of the taker's record. {TAKER} {RECORD} Loss means a record of minus 1,000 dollars or "
        f"less, gain a record of 1,000 dollars or more. Takers in between are left out. {PAST_VOLUME} Contracts "
        f"is the share of the contracts of the sample. Markout and value are in cents per contract, {CENTS}. "
        f"{SPLIT} The last row of each panel holds the takers with fewer than five resolved markets. Brackets "
        f"hold 95 percent intervals from resampling events with replacement. {EVENT} {VARDEF_PAPER}"
    )
    title = "Markout and value by past volume of the taker and sign of the record."
    return _table("tab:s_volume", title, "@{}LRRRRRRRR@{}", body, notes, pos="!htbp", size=r"\footnotesize")


def table_order_size(keys: list[str]) -> str:
    """Online appendix: markout by order size for the top group and the first group."""
    body = [
        r" & \multicolumn{2}{c}{Contracts (\%)} & \multicolumn{3}{c}{Markout, 1 minute} & "
        r"\multicolumn{3}{c}{Markout, 1 day} \\",
        r"\cmidrule{2-3} \cmidrule{4-6} \cmidrule{7-9}",
        r"Size of the order & Top & First & Top & First & Gap & Top & First & Gap \\",
    ]
    for key in keys:
        t = _read(f"by_size_{key}.csv")
        if t is None or t.empty:
            continue
        body.append(r"\midrule")
        body.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{PANEL_NAMES[key]}}}}} \\")
        for _, r in t.iterrows():
            cells = [r["band"], _f(100 * r["share_top"], 1), _f(100 * r["share_first"], 1)]
            cis = ["", "", ""]
            for c in ("markout_1m", "markout_1d"):
                cells += [_f(r[f"top_{c}"]), _f(r[f"first_{c}"]), _f(r[f"gap_{c}"])]
                cis += ["", "", _ci(r[f"gap_{c}_lo"], r[f"gap_{c}_hi"])]
            body += [" & ".join(cells) + r" \\", " & ".join(cis) + r" \\"]
    notes = (
        "The table sorts fills by the dollar size of their order. An order is the set of fills of one taker in "
        f"one contract, block and direction. {TAKER} Top is the group of takers with gains of 100,000 dollars or "
        f"more before the fill, First the group of takers with fewer than five resolved markets. {RECORD} "
        "Contracts is the share of the contracts of each group in the band. Markouts are in cents per contract, "
        f"{CENTS}. {SPLIT} Gap is the difference between the two groups. Brackets hold 95 percent intervals from "
        f"resampling events with replacement. {EVENT} {VARDEF_PAPER}"
    )
    title = "Markout by size of the order, investors with large past gains and investors without a record."
    return _table("tab:s_size", title, "@{}LRRRRRRRR@{}", body, notes, pos="!htbp", size=r"\footnotesize")


def table_samples(keys: list[str]) -> str:
    body = [
        r" & \multicolumn{3}{c}{All fills} & \multicolumn{5}{c}{Sample} & \multicolumn{2}{c}{Last day of trading} \\",
        r"\cmidrule{2-4} \cmidrule{5-9} \cmidrule{10-11}",
        r" & Fills & Dollars & Markets & Fills & Dollars & Markets & Events & Takers & Dollars & Value \\",
        r" & (million) & (billion) & & (million) & (billion) & & & & (\%) & (\%) \\",
        r"\midrule",
    ]
    for key in keys:
        summ_ = json.loads((OUTPUT_DIR / f"summary_{key}.json").read_text())
        s_, last_ = summ_["sample"], summ_["composition"]["last_day"]
        cpath = LETTER_DIR / f"sample_counts_{key}.json"
        before = json.loads(cpath.read_text()) if cpath.exists() else None
        b_fills = _f(before["fills_before_end_cut"] / 1e6, 1) if before else ""
        b_usd = _f(before["usd_before_end_cut"] / 1e9, 2) if before else ""
        b_markets = _f(before["markets_before_end_cut"], 0) if before else ""
        body.append(
            f"{PANEL_NAMES[key]} & {b_fills} & {b_usd} & {b_markets} & {_f(s_['fills'] / 1e6, 1)} & "
            f"{_f(s_['usd'] / 1e9, 2)} & {_f(s_['markets'], 0)} & {_f(s_['events'], 0)} & {_f(s_['takers'], 0)} & "
            f"{_f(100 * last_['share_usd'], 1)} & {_f(100 * last_['share_gross_value'], 1)} \\\\"
        )
    notes = (
        "A fill is one execution of a resting order against an incoming order. The first three columns count all "
        "fills between two different investors in resolved markets with a volume of at least 1,000 dollars. The "
        "next five columns describe the sample, which keeps the fills that occur at least one day before the "
        "end of their market. The end is the scheduled end, or the last trade record where the data hold no "
        "scheduled end. The last two columns give the share of the dollars and of the gross value of the sample "
        "in fills made within one day before the last trade record of their market. The gross value is the sum "
        "of the absolute values of the fills at resolution. "
        f"{EVENT} {TAKER} {VARDEF_PAPER}"
    )
    return _table("tab:samples", "The samples.", "@{}LRRRRRRRRRR@{}", body, notes, pos="!htbp", size=r"\footnotesize")


def table_price_pattern(key: str) -> str:
    """Price one day after the fill against the outcome, by band of the price (online appendix)."""
    t = _read(f"price_pattern_{key}.csv")
    if t is None:
        return ""
    body = [
        r"Price one day after the fill & Contracts & Events & Price & Outcome & \multicolumn{2}{c}{Difference} \\",
        r" & (million) & & (cents) & (\%) & \multicolumn{2}{c}{(outcome minus price)} \\",
    ]
    panels = (("all", "Panel A: All markets"), ("exq4", "Panel B: Without the months of the U.S. election of 2024"))
    for code, title in panels:
        body.append(r"\midrule")
        body.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for _, r in t[t["sample"] == code].iterrows():
            body.append(
                f"{r['band']} & {_f(r['contracts'] / 1e6, 0)} & {_f(r['events'], 0)} & {_f(r['price'])} & "
                f"{_f(r['outcome'])} & {_f(r['diff'])} & {_ci(r['diff_lo'], r['diff_hi'])} \\\\"
            )
    notes = (
        "The table sorts all fills by the price of the contract one day after the fill, the price of the last "
        "fill of the contract within one day or the fill price if no fill follows. Price is the average of that "
        "price. Outcome is the share of "
        "contracts that resolve to one. Both are weighted by the number of contracts. Brackets hold 95 percent "
        f"intervals from resampling events with replacement. {EVENT} Panel B leaves out the markets that end "
        f"between October 2024 and January 2025. {VARDEF_PAPER}"
    )
    title = f"Price one day after the fill and outcome, {PANEL_NAMES[key]}."
    return _table("tab:s_pattern", title, "@{}LRRRR" + PAIR + "@{}", body, notes, pos="!htbp")


def table_agreement(keys: list[str]) -> str:
    head = " & ".join(HORIZON_LABELS[h] for h in HORIZONS)
    body = [f" & {head} \\\\"]
    for key in keys:
        a = _read(f"agreement_{key}.csv")
        if a is None:
            continue
        a = a.set_index("horizon")
        body.append(r"\midrule")
        body.append(
            rf"\multicolumn{{{len(HORIZONS) + 1}}}{{@{{}}l}}{{\emph{{{PANEL_NAMES[key]}}} "
            rf"({_f(a['investors'].iloc[0], 0)} takers)}} \\"
        )
        body.append("Rank correlation & " + " & ".join(_f(a.loc[h, "spearman"]) for h in HORIZONS) + " \\\\")
        body.append("Same sign (\\%) & " + " & ".join(_f(100 * a.loc[h, "same_sign"], 1) for h in HORIZONS) + " \\\\")
    notes = (
        f"{TAKER} For every taker with at least ten fills, markouts and values at resolution are summed over the "
        f"taker's fills. {SPLIT} Rank correlation is the rank correlation between the two sums across takers. "
        f"Same sign is the share of takers for whom the two sums have the same sign. {VARDEF_PAPER}"
    )
    title = "Agreement between the markout and the value at resolution across investors."
    return _table("tab:agreement", title, "@{}L" + "R" * len(HORIZONS) + "@{}", body, notes, pos="!htbp")


HIGHLIGHT_MAX_CHARS = 85


def highlights() -> list[str]:
    """Three to five highlights of at most 85 characters each (with spaces), numbers from the results."""
    t = _read("term_structure_politics_main_event.csv").iloc[0]
    day = round(100 * t["delivered_share_1d"])
    items = [
        "Prices alone show that the record is not yet in the price after one minute",
        "An exact identity splits a trade's value into a markout and a later remainder",
        "The public record of an investor predicts the price move within one minute",
        "Past trading volume predicts the markout, and past profit adds to it",
        f"In political markets the price delivers {day} percent of gross value within a day",
    ]
    if not 3 <= len(items) <= 5:
        raise ValueError("the journal asks for three to five highlights")
    for it in items:
        if len(it) > HIGHLIGHT_MAX_CHARS:
            raise ValueError(f"highlight longer than {HIGHLIGHT_MAX_CHARS} characters: {it}")
    return items


def main() -> None:
    keys = [k for k in CATEGORIES if (OUTPUT_DIR / f"summary_{k}.json").exists()]
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "tab_term.tex").write_text(table_term_structure(["politics"]))
    others = [k for k in keys if k != "politics"]
    if others:
        (PAPER_DIR / "tab_s_term.tex").write_text(table_term_structure(others, label="tab:s_term", paper=False))
    (PAPER_DIR / "tab_record.tex").write_text(table_by_record("politics"))
    (PAPER_DIR / "tab_split.tex").write_text(table_split_gap("politics"))
    figure_volume("politics")
    figure_term_structure("politics")
    items = highlights()
    (PAPER_DIR / "highlights.txt").write_text("\n".join(items) + "\n")
    (PAPER_DIR / "highlights.tex").write_text("".join(f"\\item {it}\n" for it in items))
    (PAPER_DIR / "tab_s_samples.tex").write_text(table_samples(keys))
    (PAPER_DIR / "tab_s_gaps.tex").write_text(table_gaps(keys))
    (PAPER_DIR / "tab_s_drift.tex").write_text(table_drift(keys))
    (PAPER_DIR / "tab_s_volgaps.tex").write_text(table_volume_gaps("politics"))
    if others:
        (PAPER_DIR / "tab_s_volgaps_other.tex").write_text(table_volume_gaps_other(others))
    (PAPER_DIR / "tab_s_volume.tex").write_text(table_volume_levels(keys))
    (PAPER_DIR / "tab_s_size.tex").write_text(table_order_size(keys))
    (PAPER_DIR / "tab_s_accuracy.tex").write_text(table_accuracy("politics"))
    (PAPER_DIR / "tab_s_agreement.tex").write_text(table_agreement(keys))
    (PAPER_DIR / "tab_s_pattern.tex").write_text(table_price_pattern("politics"))
    supp = {
        "tab_s_record_sports.tex": ("sports", "main_event", "tab:s_sports", "Sports"),
        "tab_s_record_crypto.tex": ("crypto", "main_event", "tab:s_crypto", "Crypto"),
        "tab_s_nofollow.tex": ("politics", "nofollow_event", "tab:s_nofollow",
                               "Politics, fills without a later fill of the same taker in the same market within one day"),
        "tab_s_exq4.tex": ("politics", "exq4_event", "tab:s_exq4",
                           "Politics, without markets that end between October 2024 and January 2025"),
        "tab_s_interior.tex": ("politics", "interior_event", "tab:s_interior",
                               "Politics, fill prices between 10 and 90 cents"),
        "tab_s_day.tex": ("politics", "main_day", "tab:s_day", "Politics, clusters by the day on which a market ends"),
    }  # fmt: skip
    for name, (key, variant, label, what) in supp.items():
        (PAPER_DIR / name).write_text(table_supplement_record(key, variant, label, what))
    (PAPER_DIR / "numbers.tex").write_text(numbers(keys))
    print(f"exhibits written for: {', '.join(keys)}")


if __name__ == "__main__":
    main()
