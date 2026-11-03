"""Backtest the forecaster against M0 on pseudo-cards cut from history.

A pseudo-card = a past as-of date, a group of assets and 1-4 business-day horizons, shaped like
the Track 2 Final. History after the as-of date is hidden from both forecasters; the realised
values are the answers. Every card is scored with the official scorer code and normalised by
M0's expected error, exactly as the leaderboard does.

    python -m backtest.run_backtest --history data/history.parquet --suite classic \
        --start 2018-01-01 --n-per-group 100 --seed 2026 --out results/classic_2018_2024.csv

Suites:
  classic      Treasuries, G10 FX and equity factors; any business day; horizons {1,2,3,4},{1},{4},{2}
  final-style  T-bills, EM FX (ECB cross rates) and G10 FX; Monday as-ofs; two-horizon pairs,
               the shape of the ranked Final (data to a Monday, targets Tue-Fri)
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from backtest.history import series  # noqa: E402
from backtest.m0 import card_score, m0_forecast  # noqa: E402
from t2agent import model as M  # noqa: E402

SUITES = {
    "classic": dict(
        mondays=False,
        groups=[("rates_daily", ["UST_2Y"]), ("rates_daily", ["UST_10Y"]), ("rates_daily", ["UST_30Y"]),
                ("rates_daily", ["UST_2Y", "UST_5Y", "UST_10Y", "UST_30Y"]),
                ("g10_fx_daily", ["EUR"]), ("g10_fx_daily", ["JPY"]), ("g10_fx_daily", ["AUD"]),
                ("g10_fx_daily", ["EUR", "GBP", "JPY"]), ("g10_fx_daily", ["NOK", "SEK", "CAD"]),
                ("factors_daily", ["MKT"]), ("factors_daily", ["MOM"]),
                ("factors_daily", ["MKT", "SMB", "HML"])],
        horizons=[[1, 2, 3, 4], [1], [4], [2]]),
    "final-style": dict(
        mondays=True,
        groups=[("rates_daily", ["UST_3M"]), ("rates_daily", ["UST_6M"]), ("rates_daily", ["UST_1Y"]),
                ("rates_daily", ["UST_3M", "UST_6M", "UST_1Y"]),
                ("em_fx_ecb_daily", ["MXN"]), ("em_fx_ecb_daily", ["BRL"]), ("em_fx_ecb_daily", ["ZAR"]),
                ("em_fx_ecb_daily", ["KRW"]), ("em_fx_ecb_daily", ["INR"]),
                ("em_fx_ecb_daily", ["MXN", "BRL", "ZAR"]), ("em_fx_ecb_daily", ["KRW", "INR", "ZAR"]),
                ("g10_fx_daily", ["EUR", "JPY", "CHF"]), ("g10_fx_daily", ["EUR"])],
        horizons=[[1, 4], [2, 3], [3, 4], [1, 2], [3], [4], [2, 4], [1, 3]]),
}


def make_cards(ser, suite, n_per_group, seed, start, end):
    cfg = SUITES[suite]
    rng = np.random.default_rng(seed)
    cards = []
    for gi, (panel, assets) in enumerate(cfg["groups"]):
        if any((panel, a) not in ser for a in assets):
            print(f"  skipping {panel}:{'/'.join(assets)} (not in history)")
            continue
        idx = ser[(panel, assets[0])].index
        d = idx[(idx >= start) & (idx <= end)]
        if cfg["mondays"]:
            d = d[d.dayofweek == 0]
        d = d[:-5]
        pick = np.sort(rng.choice(len(d), size=min(n_per_group, len(d)), replace=False))
        for k, i in enumerate(pick):
            cards.append((panel, tuple(assets), d[i], tuple(cfg["horizons"][(gi + k) % len(cfg["horizons"])])))
    return cards


def realise(ser, panel, assets, asof, hs, ttype):
    hist, y = {}, []
    for a in assets:
        s = ser[(panel, a)]
        pos = s.index.searchsorted(asof, side="right") - 1
        hist[a] = s.iloc[: pos + 1]
        for h in hs:
            if pos + h >= len(s):
                return None, None
            y.append(float(np.log1p(s.iloc[pos + 1: pos + h + 1]).sum()) if ttype == "log_return"
                     else float(s.iloc[pos + h]))
    return hist, np.array(y)


def run(ser, cards, presets, n_draws):
    rows = []
    for ci, (panel, assets, asof, hs) in enumerate(cards):
        ttype = "log_return" if panel == "factors_daily" else "level"
        hist, y = realise(ser, panel, list(assets), asof, hs, ttype)
        if hist is None:
            continue
        steps = np.tile(np.array(hs, dtype=float), (len(assets), 1))
        s0, scale = m0_forecast(hist, list(assets), steps, ttype, f"bt-{ci}")
        row = dict(panel=panel, assets="/".join(assets), asof=asof.date(), horizons=str(list(hs)),
                   M0=card_score(s0, y, scale))
        for name in presets:
            out, _ = M.simulate(hist, list(assets), steps, ttype, str(asof.date()), n_draws, ci, M.PRESETS[name])
            row[name] = card_score(out.reshape(n_draws, -1), y, scale)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df, presets, seed=0):
    rng = np.random.default_rng(seed)
    lines = [f"cards={len(df)}  M0 mean={df.M0.mean():.4f}"]
    for name in presets:
        diff = (df[name] - df.M0).to_numpy()
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        lines.append(f"{name:10s} mean={df[name].mean():.4f}  vs M0 {diff.mean():+.4f} "
                     f"(95% CI {lo:+.4f} .. {hi:+.4f})  beats M0 on {(diff < 0).mean():.0%} of cards")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", type=pathlib.Path, default=pathlib.Path("data/history.parquet"))
    ap.add_argument("--suite", choices=sorted(SUITES), default="classic")
    ap.add_argument("--start", default="2004-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--n-per-group", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--presets", nargs="+", default=["submitted", "v2"], choices=sorted(M.PRESETS))
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    ser = series(pd.read_parquet(a.history))
    cards = make_cards(ser, a.suite, a.n_per_group, a.seed, pd.Timestamp(a.start), pd.Timestamp(a.end))
    print(f"{a.suite}: {len(cards)} pseudo-cards from {a.start} to {a.end}")
    df = run(ser, cards, a.presets, a.draws)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False)
    print(summarise(df, a.presets))
    print(df.groupby("assets")[["M0", *a.presets]].mean().round(3).to_string())
