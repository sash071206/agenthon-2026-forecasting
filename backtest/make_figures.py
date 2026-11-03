"""Figures and the summary table for the README, from the CSVs in results/.

    python -m backtest.make_figures
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = pathlib.Path(__file__).resolve().parents[1] / "results"
SUITES = [
    ("classic_2018_2024.csv", "Random weeks 2018–2024\nTreasuries, G10 FX, factors"),
    ("final_style_2010_2024.csv", "Random Mondays 2010–2024\nT-bills, EM FX, G10 FX"),
    ("practice_set.csv", "Organisers' practice set\n22 event weeks"),
]
COL = {"submitted": "#2a78d6", "v2": "#eb6834"}
NAME = {"submitted": "Submitted (scored entry)", "v2": "Version 2 (not scored)"}
INK, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def pct_change(df, col, rng):
    d = (df[col] - df.M0).to_numpy() / df.M0.mean() * 100
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return d.mean(), *np.percentile(bs, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    rows, labels = [], []
    for fn, label in SUITES:
        df = pd.read_csv(RES / fn)
        labels.append(label)
        r = {"suite": label.replace("\n", " — "), "cards": len(df), "M0": df.M0.mean()}
        for p in ("submitted", "v2"):
            m, lo, hi = pct_change(df, p, rng)
            r.update({p: df[p].mean(), f"{p}_pct": m, f"{p}_lo": lo, f"{p}_hi": hi,
                      f"{p}_win": (df[p] < df.M0).mean()})
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(RES / "summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    x = np.arange(len(t))
    w = 0.34
    for i, p in enumerate(("submitted", "v2")):
        xs = x + (i - 0.5) * (w + 0.03)
        vals = t[f"{p}_pct"].to_numpy()
        err = np.vstack([vals - t[f"{p}_lo"], t[f"{p}_hi"] - vals])
        ax.bar(xs, vals, width=w, color=COL[p], label=NAME[p], zorder=3)
        ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor=MUTED, elinewidth=1, capsize=3, zorder=4)
        for xv, v, hi, lo in zip(xs, vals, t[f"{p}_hi"], t[f"{p}_lo"]):
            y = (hi + 0.8) if v >= 0 else (lo - 0.8)
            ax.text(xv, y, f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=8.5, color=INK, zorder=5)
    ax.axhline(0, color=INK, linewidth=1, zorder=2)
    ax.set_xticks(x, labels, fontsize=8.5, color=INK)
    ax.set_ylabel("Score vs organisers' baseline M0 (%)\nbelow zero = better", fontsize=8.5, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    ylo = min(t["submitted_lo"].min(), t["v2_lo"].min()) - 3
    yhi = max(t["submitted_hi"].max(), t["v2_hi"].max()) + 3
    ax.set_ylim(ylo, yhi)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    ax.set_title("Normalised score relative to M0, mean over cards (whiskers: 95% bootstrap CI)",
                 fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    out = RES / "figures" / "score_vs_m0.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURF)
    print(t.round(4).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
