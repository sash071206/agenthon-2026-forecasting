"""Build one long daily history per (panel, asset) from the organisers' Track 2 practice units.

Each practice unit ships its panels cut at its own as-of date. Taking, for every series, the
copy that runs latest gives a history long enough to cut fresh pseudo-cards from. The data are
the organisers' (see the kit's DATA-LICENSE.md), so this script reads them from your clone of
the kit and the result stays on your machine (`data/` is git-ignored).

    python -m backtest.history --kit ../track2-forecasting-public --out data/history.parquet
"""

from __future__ import annotations

import argparse
import pathlib

import pandas as pd


def build(kit: pathlib.Path) -> pd.DataFrame:
    best: dict[tuple[str, str], pd.DataFrame] = {}
    files = list((kit / "units").glob("*/*.parquet")) + list((kit / "units").glob("*/panels/*.parquet"))
    for p in files:
        df = pd.read_parquet(p)
        col = "asset" if "asset" in df.columns else ("asset_id" if "asset_id" in df.columns else None)
        if col is None:
            continue
        for a, g in df.groupby(col):
            g = g.assign(date=pd.to_datetime(g["date"].astype(str).str[:10])).sort_values("date")
            key = (p.stem, str(a))
            cur = best.get(key)
            if cur is None or (g["date"].max(), len(g)) > (cur["date"].max(), len(cur)):
                best[key] = g[["date", "value"]]
    return pd.concat([g.assign(panel=k[0], asset=k[1]) for k, g in sorted(best.items())],
                     ignore_index=True)


def series(df: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    return {(p, a): g.set_index("date")["value"].astype(float).sort_index()
            for (p, a), g in df.groupby(["panel", "asset"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/history.parquet"))
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df = build(a.kit)
    df.to_parquet(a.out, index=False)
    summary = df.groupby(["panel", "asset"])["date"].agg(["count", "min", "max"])
    print(summary.to_string())
    print(f"wrote {a.out}: {len(df):,} rows, {len(summary)} series")
