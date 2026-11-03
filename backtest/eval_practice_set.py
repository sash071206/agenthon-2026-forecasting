"""Score the forecaster on the organisers' short-horizon practice set (22 `-ps1` cards).

These cards were released on 18 Oct 2026, shaped like the ranked Final (1-4 business days, event
weeks, T-bills / EM FX / G10 FX), with their realised values in `practice-answers/`. Each card is
run through the real `forecast` command, checked with the official admissibility gates, and
scored against M0 on the leaderboard's normalised scale.

    python -m backtest.eval_practice_set --kit ../track2-forecasting-public --out results/practice_set.csv
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import tomllib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backtest.m0 import card_score, m0_forecast  # noqa: E402
from qfbench2_track_forecasting import cli as ref  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=pathlib.Path, required=True)
    ap.add_argument("--presets", nargs="+", default=["submitted", "v2"])
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    rows = []
    for u in sorted((a.kit / "units").glob("*-ps1")):
        card = tomllib.loads((u / "card.toml").read_text())
        uid, asof = card["task"]["id"], card["provenance"]["data_cutoff"]
        assets = [str(x) for x in card["targets"]["asset_ids"]]
        hs = [int(h) for h in card["targets"]["horizons"]]
        ans = pd.read_parquet(a.kit / "practice-answers" / f"{uid}.parquet")
        y = np.array([float(ans[(ans.asset == x) & (ans.horizon == h)].value.iloc[0]) for x in assets for h in hs])
        panels = ref._read_panels(u / "panels")
        hist = {}
        for x in assets:
            s = ref._series(panels, x, asof)
            hist[x] = pd.Series(s.to_numpy(), index=pd.to_datetime(pd.Index(s.index).astype(str).str[:10]))
        steps = np.tile(np.array(hs, dtype=float), (len(assets), 1))
        s0, scale = m0_forecast(hist, assets, steps, "level", uid)
        row = dict(unit=uid, assets="/".join(assets), horizons=str(hs), M0=card_score(s0, y, scale))
        for preset in a.presets:
            with tempfile.TemporaryDirectory() as td:
                out = pathlib.Path(td) / "forecast.parquet"
                subprocess.run([sys.executable, "-m", "t2agent.cli", "forecast", "--panels", str(u / "panels"),
                                "--text", str(u / "text"), "--asof", asof, "--out", str(out), "--preset", preset],
                               check=True, capture_output=True, env=env)
                gate = subprocess.run([sys.executable, str(a.kit / "scoring" / "scoring.py"), "score",
                                       "--card", str(u / "card.toml"), "--forecast", str(out)],
                                      capture_output=True, text=True, env=env)
                admissible = json.loads(gate.stdout).get("admissible", False)
                f = pd.read_parquet(out)
                n = f.draw.nunique()
                draws = np.stack([f[(f.asset == x) & (f.horizon == h)].sort_values("draw").value.to_numpy()
                                  for x in assets for h in hs], axis=1).reshape(n, -1)
            row[preset] = card_score(draws, y, scale) if admissible else 8.0
            row[f"{preset}_admissible"] = admissible
        rows.append(row)
        print(f"{uid:46s} M0 {row['M0']:.3f}  " + "  ".join(f"{p} {row[p]:.3f}" for p in a.presets), flush=True)
    df = pd.DataFrame(rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False)
    print(f"\nMEAN over {len(df)} cards: M0 {df.M0.mean():.4f}  " +
          "  ".join(f"{p} {df[p].mean():.4f} (beats M0 on {(df[p] < df.M0).sum()}/{len(df)})" for p in a.presets))


if __name__ == "__main__":
    main()
