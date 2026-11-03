"""`forecast` verb for Saee's Track 2 entry.

    forecast --panels /input/panels --text /input/text --asof YYYY-MM-DD --out /output/forecast.parquet

Writes exactly three files beside --out: forecast.parquet, forecast_meta.json and
forecast_rationale.md (the integrity gate refuses any extra file in that directory).

Robustness is the first design goal: a card that errors scores the worst value (8.0), so every
step has a fallback, ending in a crude-but-valid forecast rather than a crash.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tomllib
import traceback
import zlib

import numpy as np
import pandas as pd

from qfbench2_track_forecasting import cli as ref
from qfbench2_track_forecasting.limits import ParseLimits

from . import model as M
from . import text as T

N_DRAWS = 2000
RATIONALE = "forecast_rationale.md"


def _find_card(panels: pathlib.Path, explicit: pathlib.Path | None) -> pathlib.Path:
    if explicit is not None and explicit.exists():
        return explicit
    for cand in (panels / "card.toml", panels.parent / "card.toml", pathlib.Path("/input/card.toml")):
        if cand.exists():
            return cand
    raise SystemExit(f"card.toml not found near {panels}")


def _read_panels_safe(panels_dir: pathlib.Path) -> dict[str, pd.DataFrame]:
    found = sorted(panels_dir.glob("*.parquet"))
    if not found and panels_dir.parent.is_dir():
        found = sorted(panels_dir.parent.glob("*.parquet"))
    out = {}
    for p in found:
        try:
            out[p.stem] = pd.read_parquet(p)
        except Exception:  # noqa: BLE001
            continue
    return out


def _history(panels: dict[str, pd.DataFrame], asset: str, asof: str) -> pd.Series | None:
    try:
        return ref._series(panels, asset, asof)
    except BaseException:  # noqa: BLE001 - ref raises SystemExit for a missing asset
        return None


def _daily_steps(card: dict, assets: list[str], horizons: list[int], hist: dict[str, pd.Series]) -> np.ndarray:
    """Steps from each asset's last observation to each target. Uses target dates when the card
    publishes them (this absorbs any publication lag); otherwise the declared horizon."""
    steps = np.tile(np.array(horizons, dtype=float), (len(assets), 1))
    tdates = card.get("targets", {}).get("target_dates")
    if not isinstance(tdates, list) or len(tdates) != len(horizons):
        return steps
    for ai, a in enumerate(assets):
        try:
            last = pd.Timestamp(str(hist[a].index[-1])[:10]).date()
            for hi, td in enumerate(tdates):
                n = int(np.busday_count(last, pd.Timestamp(str(td)[:10]).date()))
                if n >= 1:
                    h = horizons[hi]
                    # Trust the counted steps unless they disagree wildly with the horizon key.
                    if max(n, h) / max(min(n, h), 1) < 5:
                        steps[ai, hi] = n
        except Exception:  # noqa: BLE001
            continue
    return steps


def _crude(assets, horizons, hist, target_type, n, seed):
    """Last resort: Gaussian walk at 0.5%/day of level (or 1%/day for returns)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(assets), len(horizons)))
    for ai, a in enumerate(assets):
        s = hist.get(a)
        lvl = float(s.iloc[-1]) if s is not None and len(s) else 0.0
        if target_type == "log_return":
            centre, sd = 0.0, 0.01
        else:
            centre, sd = lvl, max(abs(lvl) * 0.005, 1e-3)
        z = np.cumsum(rng.standard_normal((n, max(horizons))), axis=1)
        for hi, h in enumerate(horizons):
            out[:, ai, hi] = centre + sd * z[:, h - 1]
    return out


def build(a: argparse.Namespace) -> tuple[np.ndarray, dict, dict]:
    card_path = _find_card(a.panels, a.card)
    card = tomllib.loads(card_path.read_text())
    tgt = card["targets"]
    assets = [str(x) for x in tgt["asset_ids"]]
    horizons = [int(h) for h in tgt["horizons"]]
    target_type = str(tgt.get("target_type", "level"))
    unit_id = str(card["task"]["id"])
    floor = int(card.get("scoring", {}).get("params", {}).get("n_draws_min", 0) or 0)
    n = min(max(N_DRAWS, floor, ParseLimits().min_draws), ParseLimits().max_draws)
    env_seed = os.environ.get("QFBENCH_SEED")
    seed = int(env_seed) if env_seed and env_seed.isdigit() else (zlib.crc32(unit_id.encode()) & 0x7FFFFFFF)

    panels = _read_panels_safe(a.panels)
    hist = {x: _history(panels, x, a.asof) for x in assets}
    info: dict = {"unit_id": unit_id, "assets": assets, "horizons": horizons,
                  "target_type": target_type, "n_draws": n, "notes": []}

    samples = None
    # 1) Monthly cards: the reference monthly path (calendar-month steps incl. publication lag).
    try:
        monthly_steps = ref._monthly_inputs(panels, card, card_path, a.asof)
    except BaseException as exc:  # noqa: BLE001
        monthly_steps = None
        info["notes"].append(f"monthly metadata not usable ({type(exc).__name__}); daily path used")
    if monthly_steps is not None:
        try:
            samples, st = ref._draw(panels, assets, horizons, a.asof, n, seed,
                                    target_type=target_type, panel_steps=monthly_steps)
            info["method"] = "monthly joint random walk (calendar-month steps)"
            info["monthly"] = st
        except BaseException as exc:  # noqa: BLE001
            info["notes"].append(f"monthly path failed: {type(exc).__name__}")
            samples = None

    # 2) Daily cards (and monthly fallback): the improved model.
    if samples is None and all(h is not None and len(h) >= 2 for h in hist.values()):
        try:
            steps = _daily_steps(card, assets, horizons, hist)
            text_adj = T.adjustment(a.text, card, assets, a.asof, info)
            p = M.PRESETS.get(a.preset, M.DEFAULT)
            if text_adj.get("var_mult", 1.0) != 1.0:
                from dataclasses import replace
                p = replace(p, var_mult=p.var_mult * float(text_adj["var_mult"]))
            samples, st = M.simulate(hist, assets, steps, target_type, a.asof, n, seed, p)
            info["method"] = ("EWMA-vol multivariate-t joint path" if p.ewma_weight > 0
                              else "1-year-vol multivariate-t joint path")
            info["preset"] = a.preset
            info["model"] = st
            info["text"] = text_adj
        except Exception as exc:  # noqa: BLE001
            info["notes"].append(f"main model failed: {type(exc).__name__}: {exc}")
            samples = None

    # 3) Reference daily walk.
    if samples is None:
        try:
            samples, st = ref._draw(panels, assets, horizons, a.asof, n, seed, target_type=target_type)
            info["method"] = "reference Gaussian random walk (fallback)"
        except BaseException as exc:  # noqa: BLE001
            info["notes"].append(f"reference walk failed: {type(exc).__name__}")
            samples = None

    # 4) Crude last resort.
    if samples is None:
        samples = _crude(assets, horizons, hist, target_type, n, seed)
        info["method"] = "crude fallback"

    samples = np.asarray(samples, dtype=float)
    if not np.isfinite(samples).all():
        fill = np.nanmedian(np.where(np.isfinite(samples), samples, np.nan), axis=0)
        fill = np.where(np.isfinite(fill), fill, 0.0)
        samples = np.where(np.isfinite(samples), samples, fill[None])
        info["notes"].append("non-finite draws replaced")
    return samples, card, info


def _rationale(info: dict, text_dir: pathlib.Path, asof: str) -> str:
    docs = sorted(p.name for p in text_dir.glob("*") if p.is_file()) if text_dir.is_dir() else []
    lines = [f"# Forecast rationale — {info['unit_id']}", "",
             f"As of **{asof}**: {', '.join(info['assets'])} at horizon(s) "
             f"{', '.join(map(str, info['horizons']))}; {info['n_draws']} joint draws.", "",
             f"**Method:** {info.get('method', 'unknown')}.", ""]
    model = info.get("model")
    if model:
        lines += ["## Scale per asset", "", "| asset | anchor | daily sd | method |", "|---|---|---|---|"]
        for i, a in enumerate(info["assets"]):
            m = model["assets"].get(a, {})
            lines.append(f"| {a} | {model['anchor'][i]:.6g} | {m.get('sd', float('nan')):.6g} | {m.get('method', '')} |")
        lines += ["", "Daily variance is estimated over roughly the last business year (250 steps). "
                  "Innovations are multivariate Student-t (unit variance), correlated through a "
                  "shrunk correlation of vol-standardised steps, and accumulated along one path "
                  "per draw so that all horizons of a draw are consistent. Level targets carry "
                  "no drift.", ""]
    t = info.get("text") or {}
    lines += ["## Text corpus", "", f"{len(docs)} file(s) available."]
    if t.get("used"):
        lines += [f"The House model read the corpus and judged near-term uncertainty "
                  f"**{t.get('label', '?')}**; variance multiplier {t.get('var_mult', 1.0):.2f}. "
                  f"Reason given: {t.get('reason', '')}"]
    else:
        lines += [f"No text adjustment applied ({t.get('why', 'model path did not use text')})."]
    if info.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {n}" for n in info["notes"]]
    lines += ["", "## What would change this forecast", "",
              "A change in recent realised volatility, or text indicating a scheduled event "
              "(policy decision, data release) inside the horizon."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "forecast":
        argv = argv[1:]
    p = argparse.ArgumentParser(prog="forecast")
    p.add_argument("--panels", type=pathlib.Path, required=True)
    p.add_argument("--text", type=pathlib.Path, required=True)
    p.add_argument("--asof", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--card", type=pathlib.Path, default=None)
    p.add_argument("--preset", choices=sorted(M.PRESETS), default=os.environ.get("T2_PRESET", "submitted"),
                   help="model settings: 'submitted' (the scored entry, default) or 'v2'")
    a = p.parse_args(argv)

    samples, card, info = build(a)
    assets, horizons, n = info["assets"], info["horizons"], samples.shape[0]
    out_dir = a.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    draw = np.repeat(np.arange(n, dtype=np.int32), len(assets) * len(horizons))
    asset_col = np.tile(np.repeat(np.array(assets, dtype=object), len(horizons)), n)
    hz = np.tile(np.array(horizons, dtype=np.int32), n * len(assets))
    pd.DataFrame({"draw": draw, "asset": asset_col, "horizon": hz,
                  "value": samples.reshape(-1).astype(np.float64)}).to_parquet(a.out, index=False)
    (out_dir / "forecast_meta.json").write_text(json.dumps({
        "unit_id": info["unit_id"], "asof": a.asof, "representation": "samples",
        "asset_ids": assets, "horizons": horizons, "n_draws": int(n),
        "target": info["target_type"],
        "rationale": {"file": RATIONALE, "method": info.get("method", "")},
    }, indent=2) + "\n")
    (out_dir / RATIONALE).write_text(_rationale(info, a.text, a.asof))
    print(f"wrote forecast.parquet, forecast_meta.json and {RATIONALE} to {out_dir}")
    print(f"  {len(assets)} asset(s) x {len(horizons)} horizon(s), {n} draws; method: {info.get('method')}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
