"""Robustness: 13 synthetic cards built to break the forecaster -- new asset names, the
`asset_id` column spelling, mismatched calendars, a publication lag, one row of history, a
missing asset, a constant series, NaNs, datetime columns, no text. A card that crashes scores
the worst value (8.0), so every one must still produce an admissible forecast, checked with the
official admissibility gates (g0-g3).

    python -m backtest.robustness --kit ../track2-forecasting-public --work /tmp/t2-robustness
"""
import argparse, json, os, shutil, subprocess, sys, pathlib, textwrap
import numpy as np, pandas as pd

_ap = argparse.ArgumentParser()
_ap.add_argument("--kit", type=pathlib.Path, required=True)
_ap.add_argument("--work", type=pathlib.Path, default=pathlib.Path("data/robustness"))
_args = _ap.parse_args()
ROOT = _args.work.resolve(); shutil.rmtree(ROOT, ignore_errors=True); ROOT.mkdir(parents=True)
T2 = _args.kit
REPO = pathlib.Path(__file__).resolve().parents[1]
ENV = dict(os.environ, PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
TEMPLATE = (T2 / "units/t2-F4-ust10y-supply-2023/card.toml").read_text()
rng = np.random.default_rng(1)
bdays = pd.bdate_range("2023-01-02", "2026-10-26")


def walk(start, sd, n=len(bdays)):
    return start + np.cumsum(rng.standard_t(5, n) * sd)


def card(uid, assets, horizons, ttype="level", extra_targets="", panel_ids=("p",)):
    t = TEMPLATE
    import re
    t = re.sub(r'(\[task\]\nid\s*=\s*)"[^"]+"', lambda m: m.group(1) + f'"{uid}"', t)
    t = re.sub(r'data_cutoff\s*=\s*"[^"]+"', 'data_cutoff         = "2026-10-26"', t)
    t = re.sub(r'(\[text\][^\[]*?cutoff\s*=\s*)"[^"]+"', lambda m: m.group(1) + '"2026-10-26"', t, flags=re.S)
    tgt = textwrap.dedent(f"""
    [targets]
    asset_ids        = {json.dumps(assets)}
    horizons         = {json.dumps(horizons)}
    target_type      = "{ttype}"
    target_frequency = "daily"
    value_unit       = "native"
    leakage_checked  = true
    {extra_targets}
    """)
    t = re.sub(r"\[targets\].*", tgt, t, flags=re.S)
    return t


def unit(uid, panels: dict[str, pd.DataFrame], assets, horizons, ttype="level", extra="", text=True):
    u = ROOT / uid; (u / "panels").mkdir(parents=True); (u / "text").mkdir()
    for name, df in panels.items():
        df.to_parquet(u / "panels" / f"{name}.parquet", index=False)
    (u / "card.toml").write_text(card(uid, assets, horizons, ttype, extra))
    if text:
        (u / "text" / "fomc_statement_20260916.txt").write_text("The Committee decided to maintain the target range.")
        (u / "text" / "corpus_index.json").write_text(json.dumps({"documents": [
            {"path": "fomc_statement_20260916.txt", "date": "2026-09-16"}]}))
    return u


def long(df_assets: dict[str, np.ndarray], dates=bdays, col="asset", pid="p"):
    rows = []
    for a, v in df_assets.items():
        rows.append(pd.DataFrame({"date": dates[: len(v)].date, col: a, "value": v, "panel_id": pid}))
    return pd.concat(rows, ignore_index=True)


cases = []
# T-bills near zero-ish levels, 4 horizons
cases.append(unit("t2-FZ-tbills", {"tbills": long({"TBILL_3M": walk(4.5, 0.01), "TBILL_6M": walk(4.4, 0.012)})},
                  ["TBILL_3M", "TBILL_6M"], [1, 2, 3, 4]))
# EM FX with asset_id spelling, 5 currencies, single horizon
em = {k: walk(v, v * 0.004) for k, v in {"BRL": 5.4, "MXN": 18.5, "INR": 88.0, "ZAR": 17.5, "TRY": 41.0}.items()}
cases.append(unit("t2-FZ-emfx", {"em": long(em, col="asset_id")}, list(em), [1, 4]))
# ECB reference rates with holidays missing for one asset (different calendars)
d2 = bdays.delete(np.arange(5, len(bdays), 37))
ecb = long({"EURUSD_ECB": walk(1.08, 0.004, len(d2))}, dates=d2)
cases.append(unit("t2-FZ-ecb", {"ecb": ecb, "us": long({"UST_2Y": walk(3.6, 0.04)})}, ["EURUSD_ECB", "UST_2Y"], [1, 2, 3, 4]))
# Publication lag: last obs 3 days before as-of, with target dates on card
lag = long({"SOFR": walk(4.2, 0.01, len(bdays) - 3)})
cases.append(unit("t2-FZ-lag", {"lag": lag}, ["SOFR"], [1, 2, 3, 4],
                  extra='target_dates = ["2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30"]'))
# Very short history (5 rows)
cases.append(unit("t2-FZ-short", {"s": long({"NEW": walk(100, 0.5, 5)}, dates=bdays[-5:])}, ["NEW"], [1, 2]))
# Single row only
cases.append(unit("t2-FZ-onerow", {"s": long({"ONE": np.array([3.0])}, dates=bdays[-1:])}, ["ONE"], [1]))
# Asset missing from all panels
cases.append(unit("t2-FZ-missing", {"s": long({"X": walk(1, 0.01)})}, ["NOT_THERE"], [1, 2]))
# Constant series (zero variance)
cases.append(unit("t2-FZ-const", {"s": long({"PEG": np.full(len(bdays), 7.8)})}, ["PEG"], [1, 2, 3, 4]))
# NaNs sprinkled
v = walk(2.0, 0.02); v[::11] = np.nan
cases.append(unit("t2-FZ-nans", {"s": long({"NANS": v})}, ["NANS"], [1, 3]))
# log_return target on returns panel
cases.append(unit("t2-FZ-ret", {"f": long({"MKT": rng.standard_t(4, len(bdays)) * 0.01})}, ["MKT"], [1, 2, 3, 4], ttype="log_return"))
# Big level (CPI-like index), daily
cases.append(unit("t2-FZ-index", {"s": long({"IDX": walk(320.0, 0.3)})}, ["IDX"], [4]))
# No text dir contents
cases.append(unit("t2-FZ-notext", {"s": long({"Q": walk(1.2, 0.01)})}, ["Q"], [1], text=False))
# Date column as datetime64 instead of string
dd = long({"DT": walk(1.5, 0.01)}); dd["date"] = pd.to_datetime(dd["date"])
cases.append(unit("t2-FZ-datetime", {"s": dd}, ["DT"], [1, 2]))

ok = 0
for u in cases:
    out = u / "out"; out.mkdir()
    r = subprocess.run([sys.executable, "-m", "t2agent.cli", "forecast", "--panels", str(u / "panels"),
                        "--text", str(u / "text"), "--asof", "2026-10-26", "--out", str(out / "forecast.parquet")],
                       capture_output=True, text=True, env=ENV)
    meth = r.stdout.strip().split("method: ")[-1] if "method:" in r.stdout else "ERR " + r.stderr[-400:]
    g = subprocess.run([sys.executable, "scoring/scoring.py", "score", "--card", str(u / "card.toml"),
                        "--forecast", str(out / "forecast.parquet")], capture_output=True, text=True, cwd=T2, env=ENV)
    try:
        res = json.loads(g.stdout); adm = res["admissible"]; det = res.get("detail") or res.get("gates")
    except Exception:
        adm, det = False, g.stderr[-300:]
    ok += bool(adm)
    print(f"{u.name:20s} rc={r.returncode} admissible={adm} method={meth}" + ("" if adm else f"  detail={det}"))
print(f"{ok}/{len(cases)} admissible")
