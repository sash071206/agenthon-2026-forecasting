"""The organisers' text-blind baseline M0, rebuilt from docs/M0-BASELINE.md of the Track 2 kit,
and the normalised card score used for ranking.

M0 is a joint Gaussian random walk on the last 300 observations of each asset:
mean = anchor + steps * mu, covariance = min(s_i, s_j) * Sigma, 500 draws seeded by crc32(unit_id).
Each score component (marginal CRPS, joint variogram, tail pinball) is divided by the error M0
*expects* to make on that card (exact Gaussian formulas, M0-BASELINE.md section 5), so 1.0 means
"as good as the baseline expects to be" and lower is better.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from scipy.special import gamma, hyp1f1
from scipy.stats import norm

from qfbench2_track_forecasting.scoring import _composite

TAU = (0.01, 0.05, 0.95, 0.99)
PHI_MEAN = float(np.mean(norm.pdf(norm.ppf(TAU))))
CAP = 8.0  # per-card cap and the value of a card that fails


def m0_forecast(hist: dict[str, pd.Series], assets: list[str], steps: np.ndarray,
                target_type: str, unit_id: str) -> tuple[np.ndarray, dict[str, float]]:
    """M0's 500 draws (500, n_cells) and its expected-error scale {marginal, joint, tail}."""
    st = {}
    for a in assets:
        s = hist[a].iloc[-300:]
        days = pd.Series(s.index, index=s.index).diff().dt.days
        lim = max(10 * float(days.median()), 5.0)
        x = s if target_type == "log_return" else s.diff()
        st[a] = x.where(days <= lim)
    fr = pd.DataFrame(st).dropna()
    mu = fr.mean().to_numpy()
    sig = np.atleast_2d(np.cov(fr.to_numpy().T))
    anchor = (np.zeros(len(assets)) if target_type == "log_return"
              else np.array([hist[a].iloc[-1] for a in assets]))
    cells = [(ai, hi) for ai in range(len(assets)) for hi in range(steps.shape[1])]
    d = len(cells)
    mean = np.array([anchor[a] + steps[a, h] * mu[a] for a, h in cells])
    cov = np.array([[min(steps[a, h], steps[b, g]) * sig[a, b] for b, g in cells] for a, h in cells])
    cov += 1e-10 * np.eye(d)
    try:
        chol = np.linalg.cholesky(cov + 1e-9 * np.eye(d))
    except np.linalg.LinAlgError:
        chol = np.diag(np.sqrt(np.diag(cov + 1e-9 * np.eye(d))))
    rng = np.random.default_rng(zlib.crc32(unit_id.encode()) & 0x7FFFFFFF)
    samples = mean + rng.standard_normal((500, d)) @ chol.T
    c = chol @ chol.T
    sd = np.sqrt(np.diag(c))
    k = gamma(0.75) * 2 ** 0.25 / np.sqrt(np.pi)
    joint = 0.0
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            dl = mean[i] - mean[j]
            s = np.sqrt(max(c[i, i] + c[j, j] - 2 * c[i, j], 1e-300))
            r = dl / s
            e_abs = s * np.sqrt(2 / np.pi) * np.exp(-r * r / 2) + dl * (1 - 2 * norm.cdf(-r))
            e_sqrt = np.sqrt(s) * k * hyp1f1(-0.25, 0.5, -r * r / 2)
            joint += e_abs - e_sqrt * e_sqrt
    scale = {"marginal": float(np.mean(sd) / np.sqrt(np.pi)) or 1.0,
             "joint": joint if joint > 0 else 1.0,
             "tail": float(PHI_MEAN * np.mean(sd)) or 1.0}
    return samples, scale


def card_score(samples: np.ndarray, y: np.ndarray, scale: dict[str, float]) -> float:
    """Normalised composite for one card; single-cell cards drop the variogram term."""
    d = len(y)
    w = (0.5, 0.3, 0.2) if d > 1 else (0.5 / 0.7, 0.0, 0.2 / 0.7)
    r = _composite(samples, y, weights=w, tail_levels=TAU, joint="variogram",
                   tail_metric="pinball", ref_scale=scale)
    return min(float(r["composite"]), CAP)
