"""Joint probabilistic forecaster for Agenthon 2026 Track 2 (Forecasting).

Given a card (assets, horizons in business days, an as-of date) and the history up to that date,
`simulate` returns Monte Carlo draws of shape (n_draws, n_assets, n_horizons): one cumulative
path per draw, so every horizon of a draw is consistent with the others.

How it differs from the organisers' text-blind baseline M0 (a Gaussian random walk on the last
300 steps, with drift):

* **Volatility.** A blend of a recent-weighted (EWMA) variance and a long-window variance.
  `SUBMITTED` (the scored entry) puts 0.8 on EWMA(0.94) and 0.2 on the last 500 steps;
  `V2` uses the last 250 steps only, which did better on event weeks (see README).
* **Fat tails.** Multivariate Student-t innovations (8 degrees of freedom), rescaled to unit
  variance, with one shared mixing variable per draw.
* **Co-movement.** Correlation of vol-standardised steps over 250 rows, shrunk 3% to identity.
* **No drift on levels.** A trailing mean change times a 1-4 day horizon is mostly noise.
* **Paths.** Daily innovations are accumulated, so horizon h of a draw continues horizon h-1.

numpy/pandas only. Every function is total: on bad input it falls back to something simpler
rather than raising, and the CLI adds its own last-resort fallback on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Params:
    ewma_lambda: float = 0.94
    ewma_weight: float = 0.8  # weight on EWMA variance vs. long-window variance (0 = long window only)
    floor_long: bool = False  # never forecast below the long-window variance
    long_window: int = 500  # steps used for the long-window variance
    corr_window: int = 250  # rows used for the correlation
    corr_shrink: float = 0.03  # shrink correlation toward identity
    t_df: float = 8.0  # Student-t degrees of freedom (inf = Gaussian)
    shared_scale: bool = True  # one t mixing variable per draw for the whole path
    var_mult: float = 1.0  # global calibration constant on variance
    drift_weight_logret: float = 0.0  # fraction of historical mean return kept as drift
    drift_weight_level: float = 0.0  # fraction of recent mean change kept as drift (levels)
    drift_window: int = 300  # steps used for the level drift
    stale_days: int = 45  # last usable step older than this -> stale series
    stale_var_mult: float = 1.3  # variance inflation for a stale (gapped) series
    extras: dict = field(default_factory=dict)


#: The configuration of the scored Final entry (CodaBench upload #1000700, 18 Oct 2026).
SUBMITTED = Params()
#: Version 2: one-year (250-step) volatility, no EWMA. Better on the organisers' event-week
#: practice set; built and packed but never scored (see README, "Version 2").
V2 = Params(ewma_weight=0.0, long_window=250)

PRESETS = {"submitted": SUBMITTED, "v2": V2}
DEFAULT = SUBMITTED


def steps_from_series(s: pd.Series, target_type: str) -> pd.Series:
    """Per-step increments, dated by the row they end on; gaps (>10x median spacing) dropped."""
    s = s.astype(float)
    idx = pd.to_datetime(pd.Index(s.index).astype(str).str.slice(0, 10), errors="coerce")
    s = pd.Series(s.to_numpy(), index=idx)
    s = s[~s.index.isna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[np.isfinite(s.to_numpy())]
    if target_type == "log_return":
        v = s.to_numpy()
        # A per-step simple return panel; log(1+r) sums to the cumulative log return.
        st = pd.Series(np.log1p(np.clip(v, -0.95, None)), index=s.index)
        gap_ref = s.index
        days = pd.Series(gap_ref, index=gap_ref).diff().dt.days
    else:
        st = s.diff()
        days = pd.Series(s.index, index=s.index).diff().dt.days
    med = float(days.median()) if days.notna().any() else 1.0
    limit = max(10.0 * med, 5.0)
    ok = days.isna() | (days <= limit)
    if target_type != "log_return":
        ok &= days.notna()
    st = st[ok.to_numpy()]
    return st.dropna()


def _ewma_var(x: np.ndarray, lam: float) -> float:
    n = len(x)
    if n == 0:
        return float("nan")
    init_n = min(60, n)
    v = float(np.mean(x[:init_n] ** 2))
    for xi in x[init_n:]:
        v = lam * v + (1.0 - lam) * xi * xi
    return v


def _ewma_vol_path(x: np.ndarray, lam: float) -> np.ndarray:
    """One-step-ahead EWMA vol for each element (vol used to standardise x[t] uses x[:t])."""
    n = len(x)
    out = np.empty(n)
    init_n = min(60, n)
    v = float(np.mean(x[:init_n] ** 2)) if n else 1.0
    for t in range(n):
        out[t] = np.sqrt(max(v, 1e-300))
        v = lam * v + (1.0 - lam) * x[t] * x[t]
    return out


def asset_variance(st: pd.Series, asof: pd.Timestamp, p: Params) -> tuple[float, dict]:
    """Daily step variance forecast for one asset."""
    x = st.to_numpy(dtype=float)
    info: dict = {"n_steps": int(len(x))}
    if len(x) < 5:
        return float("nan"), info
    longv = float(np.var(x[-p.long_window :], ddof=1)) if len(x) > 2 else float(np.mean(x**2))
    last_step = st.index[-1]
    stale = (asof - last_step).days > p.stale_days if pd.notna(last_step) else True
    info["stale"] = bool(stale)
    if stale or len(x) < 40:
        var = longv * (p.stale_var_mult if stale else 1.0)
        info["method"] = "long-window only" + (" (stale series, inflated)" if stale else "")
    else:
        ew = _ewma_var(x[-max(p.long_window, 250) :], p.ewma_lambda)
        var = p.ewma_weight * ew + (1.0 - p.ewma_weight) * longv
        if p.floor_long:
            var = max(var, longv)
        info["method"] = "EWMA/long blend"
        info["ewma_sd"] = float(np.sqrt(ew))
    info["long_sd"] = float(np.sqrt(longv))
    var *= p.var_mult
    info["sd"] = float(np.sqrt(var))
    return var, info


def correlation(steps: dict[str, pd.Series], assets: list[str], p: Params) -> np.ndarray:
    k = len(assets)
    if k == 1:
        return np.ones((1, 1))
    try:
        z = {}
        for a in assets:
            x = steps[a]
            if len(x) < 40:
                continue
            vol = _ewma_vol_path(x.to_numpy(dtype=float), p.ewma_lambda)
            z[a] = pd.Series(x.to_numpy() / vol, index=x.index)
        frame = pd.DataFrame(z).dropna().iloc[-p.corr_window :]
        corr = np.eye(k)
        if len(frame) >= 30:
            c = frame.corr().reindex(index=assets, columns=assets).to_numpy(dtype=float)
            c = np.nan_to_num(c, nan=0.0)
            np.fill_diagonal(c, 1.0)
            corr = (1.0 - p.corr_shrink) * c + p.corr_shrink * np.eye(k)
        w, v = np.linalg.eigh(corr)
        corr = v @ np.diag(np.clip(w, 1e-6, None)) @ v.T
        d = np.sqrt(np.diag(corr))
        return corr / np.outer(d, d)
    except Exception:  # noqa: BLE001 - total by design
        return np.eye(k)


def _innovations(
    rng: np.random.Generator, n: int, k: int, days: int, chol: np.ndarray, p: Params
) -> np.ndarray:
    """(n, days, k) unit-variance innovations, antithetic, multivariate-t if t_df finite."""
    half = (n + 1) // 2
    g = rng.standard_normal((half, days, k)) @ chol.T
    if np.isfinite(p.t_df) and p.t_df > 2.0:
        nu = p.t_df
        if p.shared_scale:
            w = rng.chisquare(nu, size=(half, 1, 1))
        else:
            w = rng.chisquare(nu, size=(half, days, 1))
        g = g * np.sqrt((nu - 2.0) / w)
    out = np.concatenate([g, -g], axis=0)[:n]
    return out


def simulate(
    hist: dict[str, pd.Series],
    assets: list[str],
    horizon_steps: np.ndarray,
    target_type: str,
    asof: str,
    n_draws: int,
    seed: int,
    p: Params = DEFAULT,
) -> tuple[np.ndarray, dict]:
    """Draws of shape (n_draws, n_assets, n_horizons).

    `horizon_steps[a, h]` is the number of daily steps from asset a's last observation to the
    target of horizon h.
    """
    asof_ts = pd.Timestamp(asof)
    steps = {a: steps_from_series(hist[a], target_type) for a in assets}
    var = np.empty(len(assets))
    info = {}
    for i, a in enumerate(assets):
        v, inf = asset_variance(steps[a], asof_ts, p)
        if not np.isfinite(v) or v <= 0:
            lvl = float(np.nanmedian(np.abs(hist[a].to_numpy(dtype=float)))) if len(hist[a]) else 1.0
            if np.isfinite(v) and v == 0 and inf.get("n_steps", 0) >= 20:
                # A genuinely flat series (a peg, a policy rate between meetings): stay flat.
                v = (1e-6 * max(lvl, 1.0)) ** 2
                inf["method"] = "flat series"
            else:
                # Too little history: scale from the level itself (non-degenerate).
                v = (0.005 * max(lvl, 1e-6)) ** 2
                inf["method"] = "fallback scale"
        var[i] = v
        info[a] = inf
    sd = np.sqrt(var)
    corr = correlation(steps, assets, p)
    try:
        chol = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        chol = np.eye(len(assets))

    if target_type == "log_return":
        anchor = np.zeros(len(assets))
        drift = np.array(
            [p.drift_weight_logret * float(steps[a].iloc[-500:].mean()) if len(steps[a]) else 0.0
             for a in assets]
        )
    else:
        anchor = np.array([float(hist[a].astype(float).iloc[-1]) for a in assets])
        drift = np.array(
            [p.drift_weight_level * float(steps[a].iloc[-p.drift_window:].mean()) if len(steps[a]) else 0.0
             for a in assets]
        )

    steps_int = np.maximum(np.rint(horizon_steps).astype(int), 1)
    max_days = int(steps_int.max())
    rng = np.random.default_rng(seed)
    eps = _innovations(rng, n_draws, len(assets), max_days, chol, p)  # (n, D, k)
    path = np.cumsum(eps, axis=1) * sd[None, None, :]  # (n, D, k)
    out = np.empty((n_draws, len(assets), steps_int.shape[1]))
    for ai in range(len(assets)):
        for hi in range(steps_int.shape[1]):
            s = steps_int[ai, hi]
            out[:, ai, hi] = anchor[ai] + drift[ai] * s + path[:, s - 1, ai]
    meta = {
        "assets": info,
        "corr": corr.round(3).tolist(),
        "anchor": anchor.tolist(),
        "steps": steps_int.tolist(),
        "params": {k: v for k, v in p.__dict__.items() if k != "extras"},
    }
    return out, meta
