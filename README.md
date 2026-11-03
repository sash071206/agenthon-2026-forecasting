# Probabilistic market forecasting agent — Agenthon 2026, Track 2

**10th of 87 teams** in the ranked Final of Agenthon 2026 Track 2 (Reasoning-Augmented
Time-Series Forecasting), with a leaderboard score of **−0.9741**. Built and submitted solo
as team *quantsash*.

The forecaster runs in a sealed Docker container with no internet access. It reads market
history (Treasury yields, exchange rates, equity factors) and a set of dated central-bank and
economic documents. From these it produces **2,000 joint Monte Carlo paths** for each asset over
the next 1–4 business days. The organisers scored those paths against what markets actually
did in a week after uploads had closed.

| | |
| --- | --- |
| **Result** | 10th / 87, Track 2 Final (leaderboard −0.9741, i.e. a mean normalised loss of 0.974, below the 1.0 the baseline is expected to score) |
| **Model** | EWMA/long-run volatility blend · vol-standardised shrunk correlation · multivariate Student-t (ν = 8) joint paths · LLM "eventfulness" variance overlay |
| **Engineering** | Never-crash fallback chain · offline Docker image pinned by digest · 13/13 edge cases admissible |
| **Evidence** | 1,980 out-of-sample pseudo-cards plus the organisers' 22-card practice set, scored with the official scorer |
| **Stack** | Python 3.13, NumPy, pandas, PyArrow, Docker, an LLM endpoint (NVIDIA Nemotron 3 Super 120B, the competition's "House model") |

---

## Contents

1. [What Agenthon is](#1-what-agenthon-is)
2. [The Track 2 task](#2-the-track-2-task)
3. [How forecasts are scored](#3-how-forecasts-are-scored)
4. [The approach](#4-the-approach)
5. [Results](#5-results)
6. [Version 2, and what it taught](#6-version-2-and-what-it-taught)
7. [Repository layout](#7-repository-layout)
8. [Running it](#8-running-it)
9. [Reproducing the results](#9-reproducing-the-results)
10. [How the entry was submitted](#10-how-the-entry-was-submitted)
11. [Licences and acknowledgements](#11-licences-and-acknowledgements)

---

## 1. What Agenthon is

Agenthon 2026 was a competition for **AI agents that do quantitative-finance work**. Every
entry was a Docker image. The organisers ran it on their own machines against tasks the
entrants had never seen, with no open internet. The only network route allowed was an
audited proxy to a shared LLM, the *House model*. The competition had four tracks:

| Track | Task |
| --- | --- |
| 1 | Agentic quant-finance tasks (QFBench) |
| **2** | **Forecast financial time series as full probability distributions, using both numbers and text** ← this repository |
| 3 | Market simulation: entries are simulators |
| 4 | Predict labels or values for entities in tabular data, with text |

Track 2 had a Development phase with a practice leaderboard and released practice cards. The
**ranked Final** used cards built from market data *after* the upload deadline, so no entry
could have seen the answers.

## 2. The Track 2 task

Each unit of work is a **card**. A card gives the forecaster:

- **Panels:** Parquet tables of daily (sometimes monthly) history up to an *as-of* date, for
  example Treasury yields, G10 and emerging-market exchange rates, or equity factor returns.
- **A text corpus:** official documents dated on or before the as-of date, such as FOMC
  statements and minutes, Beige Books, ECB and other central-bank decisions, and data releases.
  Some are in their original language.
- **`card.toml`:** which assets to forecast, at which horizons (business days ahead), and
  whether each target is a **level** (a yield, an FX rate) or a cumulative **log return** (a
  factor).

The forecaster must write exactly three files:

| File | Content |
| --- | --- |
| `forecast.parquet` | `draw, asset, horizon, value`: N draws for every (asset, horizon) cell |
| `forecast_meta.json` | unit id, as-of date, assets, horizons, draw count |
| `forecast_rationale.md` | a short human-readable account of what was done |

An **integrity gate** rejects the output if anything is malformed, missing, non-finite, or if
there is any extra file in the folder. A rejected card scores the worst possible value.

The Final's cards looked like this: data up to a Monday, targets Tuesday to Friday (1–4
business days), and assets drawn from T-bills and short Treasuries, emerging-market FX and G10
FX, often in weeks with a scheduled central-bank decision or data release.

## 3. How forecasts are scored

The organisers score the draws against the realised values with a composite of three proper
scoring rules:

```text
S = 0.5 × CRPS  +  0.3 × variogram  +  0.2 × tail pinball
```

- **CRPS** (continuous ranked probability score) rewards a distribution that is both centred
  near the outcome and no wider than it needs to be, for each cell on its own.
- **Variogram score** (order 0.5) checks the **joint** structure: whether the *differences*
  between cells (asset A vs asset B, day 2 vs day 4) are as large as forecast. Getting
  correlations and cross-horizon dependence right pays off here.
- **Tail pinball** at the 1%, 5%, 95% and 99% quantiles punishes tails that are too thin.

Each component is **divided by the error the organisers' baseline M0 is expected to make on
that card**. M0 is a Gaussian random walk fitted to the last 300 observations, with drift and
the right path covariance. A score of 1.0 therefore means "as good as the baseline is expected
to be". Lower is better, and a failed card scores 8.0. The leaderboard shows the negated mean
over cards, so −0.9741 corresponds to a mean normalised loss of 0.9741.

The practical consequence: on 1–4 day horizons nobody predicts *direction* well. Most of the
score comes from getting the **width**, the **tails** and the **co-movement** right.

## 4. The approach

The full maths, step by step, is in **[docs/METHOD.md](docs/METHOD.md)**. In short:

```text
card ─► history per asset ─► daily moves ─► volatility ─► correlation ─► t innovations ─► cumulative paths ─► 3 files
                                              ▲
                     text corpus ─► House model: "calm / normal / elevated / high?" ─► variance × 0.9 … 1.3
```

1. **Daily moves.** Differences for levels, log(1 + r) for returns. Gaps far longer than the
   series' usual spacing are dropped, so a card with years withheld between two rows does
   not look like one enormous day.
2. **Volatility.** A blend of an exponentially weighted variance (λ = 0.94, half-life about 11
   days) and a long-window sample variance. Recent volatility predicts the next few days better
   than a long average. That is the main edge over M0, which uses the last 300 moves equally.
3. **Correlation.** Moves are divided by each asset's own running volatility before being
   correlated (250 days), then shrunk 3% toward the identity. Calm and stressed periods then
   count equally, and the Cholesky factor stays stable for near-collinear assets such as 3- and
   6-month bills.
4. **Fat tails.** Joint innovations are multivariate Student-t with 8 degrees of freedom. The
   mixing variable is shared across a whole path, so some paths are calm and some are
   turbulent, which keeps multi-day tails fat as well. Draws come in antithetic pairs.
5. **Paths, not points.** Every horizon is read off one cumulative path per draw, so
   `cov(X_h, X_g) = min(h, g) σ²` holds by construction. This is the structure the variogram
   term checks. There is no drift on levels: over 1–4 days a trailing mean change is noise.
6. **Text layer.** When the House model is reachable, it reads the newest documents (about 14k
   characters) and labels the coming days *calm / normal / elevated / high*. That label scales
   the variance by 0.9 / 1.0 / 1.15 / 1.3. It never moves the centre. It is capped at 2 requests
   and 75 seconds, and any failure means ×1.0.
7. **Never crash.** A failed card costs 8.0, so `cli.build` falls back in turn to the
   organisers' monthly reference walk for macro cards, this model, the reference Gaussian walk,
   and finally a crude scaled walk. Non-finite values are repaired before writing.

The entry is about 650 lines of Python in [`t2agent/`](t2agent/), with only NumPy and pandas at
run time.

## 5. Results

![Normalised score relative to M0 for both presets on three test suites](results/figures/score_vs_m0.png)

All scores below use the official scorer code and the leaderboard's normalisation (M0 ≈ 1,
lower is better). The pseudo-cards are cut from history the forecaster never saw past each
as-of date. Raw files and per-group tables are in [`results/`](results/README.md).

| Suite | Cards | M0 | Submitted | v2 | Submitted vs M0 (95% CI) | Beats M0 on |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random weeks 2018–2024: Treasuries, G10 FX, factors | 1,200 | 1.071 | **1.036** | 1.065 | −3.2% (−4.7 … −1.8) | 55% of cards |
| Random Mondays 2010–2024: T-bills, EM FX, G10 FX (Final-shaped) | 780 | 1.108 | **1.048** | 1.070 | −5.4% (−7.9 … −3.0) | 60% of cards |
| Organisers' practice set: 22 event weeks | 22 | 1.142 | 1.289 | **1.117** | +12.8% (−1.9 … +29.5) | 9 / 22 |
| **Ranked Final (organisers, live)** | — | — | **0.974** | not scored | **10th of 87** | — |

Robustness ([`backtest/robustness.py`](backtest/robustness.py)): **13 of 13** synthetic edge
cases pass the official admissibility gate. They include T-bills, five EM currencies with an
`asset_id` column, mismatched holiday calendars, a publication lag with target dates, 5-row
and 1-row histories, an asset missing from every panel, a pegged series, NaNs, log-return
targets, an index-level series, an empty text folder, and datetime-typed dates.

## 6. Version 2, and what it taught

The organisers released a **practice set of 22 Final-shaped event weeks** with answers in
mid-October, after the first Final upload. On it, the submitted model did *worse* than M0 (1.289 vs 1.142).
The losses were concentrated in weeks where a large move followed a quieter run-up: the week
of the 2016 US election for BRL, an ECB meeting in October 2015 for EUR, and early 2019 for
1-year Treasuries. An EWMA with an 11-day half-life is at its *lowest* just before such moves,
because the days before a scheduled decision are often calm.

**Version 2** (`--preset v2`) drops the EWMA and uses plain one-year volatility. It beat M0
on that practice set (1.117, 13 of 22 cards). On random weeks, however, it gives back most of
the edge (−0.5% vs −3.2%). Each preset wins on the kind of week it was tuned for. The
replacement window closed before v2 could be uploaded, so the **scored entry is the
`submitted` preset**. It finished 10th, below M0's expected error in the real Final.

The lesson worth keeping: **the sampling of the test set matters as much as the model**. A
forecaster that suits random weeks can be badly calibrated for event weeks. The better design
is to condition volatility on the *calendar*: widen ahead of a known decision instead of
choosing one window for all weeks. That is what the text layer was a first step toward.

Both versions are kept here as presets so the comparison is reproducible:

| Preset | EWMA weight | Long window | Status |
| --- | ---: | ---: | --- |
| `submitted` (default) | 0.8 | 500 | the scored Final entry; bit-for-bit the uploaded code |
| `v2` | 0.0 | 250 | built after the practice set; never scored |

## 7. Repository layout

```text
t2agent/                 the forecaster (what runs inside the image)
  cli.py                 `forecast` entry point: reads the card, fallback chain, writes the 3 files
  model.py               volatility, correlation, Student-t innovations, path simulation, presets
  text.py                House-model "eventfulness" overlay
backtest/                evaluation (not in the image)
  history.py             assemble long daily histories from the organisers' practice units
  m0.py                  re-implementation of the organisers' M0 baseline + official composite score
  run_backtest.py        cut pseudo-cards from history, forecast, realise, score vs M0
  eval_practice_set.py   run the real CLI on the 22 practice cards and score them
  robustness.py          13 synthetic edge-case cards through the CLI and the admissibility gate
  make_figures.py        results/summary.csv and the chart
results/                 CSVs, logs, the figure, and a guide to them
docs/
  METHOD.md              the model, equation by equation
  SUBMISSION.md          image → digest → descriptor → team proof → upload
tools/make_descriptor.py writes the submission descriptor (submission.json)
Dockerfile               the submission image
requirements.txt         pinned versions (same as the image)
```

## 8. Running it

**Locally** (Python 3.13):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # includes the organisers' toolkit and Track 2 kit from GitHub

git clone https://github.com/Agenthon-2026/track2-forecasting-public ../track2-forecasting-public
U=../track2-forecasting-public/units/t2-F2-fx-eur-021-ps1     # a practice card: EUR, week of the Oct 2015 ECB meeting

python -m t2agent.cli forecast --panels $U --text $U/text \
  --asof 2015-10-19 --out output/forecast.parquet            # add --preset v2 for version 2

# check it with the organisers' admissibility gates
python ../track2-forecasting-public/scoring/scoring.py score --card $U/card.toml --forecast output/forecast.parquet
```

`output/` then holds `forecast.parquet`, `forecast_meta.json` and `forecast_rationale.md`.
Use the card's own as-of date (`provenance.data_cutoff` in its `card.toml`).

**In Docker**, exactly as the organisers ran it:

```bash
docker build --platform linux/amd64 -t agenthon-t2 .
docker run --rm --network=none \
  -v "$PWD/$U:/input:ro" -v "$PWD/output:/output" agenthon-t2 \
  forecast --panels /input --text /input/text --asof 2015-10-19 --out /output/forecast.parquet
```

`--network=none` shows that nothing depends on the internet. Without a House model endpoint,
the text layer says so in the rationale and leaves the width unchanged.

## 9. Reproducing the results

The organisers' data are not redistributed here (see [Licences](#11-licences-and-acknowledgements)).
The scripts read them from your clone of the Track 2 kit:

```bash
KIT=../track2-forecasting-public
python -m backtest.history --kit $KIT --out data/history.parquet

python -m backtest.run_backtest --history data/history.parquet --suite classic \
  --start 2018-01-01 --n-per-group 100 --seed 2026 --out results/classic_2018_2024.csv
python -m backtest.run_backtest --history data/history.parquet --suite final-style \
  --start 2010-06-01 --n-per-group 60 --seed 5 --out results/final_style_2010_2024.csv

python -m backtest.eval_practice_set --kit $KIT --out results/practice_set.csv
python -m backtest.robustness --kit $KIT
python -m backtest.make_figures
```

Seeds are fixed, so the numbers reproduce. The two backtests take a few minutes each on a
laptop.

## 10. How the entry was submitted

An upload is not code. It is a small zip that points to a **public Docker image by its
digest** and carries an **HMAC proof of team membership**. The Team Key itself never leaves the
machine. The full pipeline, including a Windows workaround for the hidden key prompt, is in
**[docs/SUBMISSION.md](docs/SUBMISSION.md)**. No key, descriptor, claim or zip is in this
repository.

## 11. Licences and acknowledgements

- **This code:** MIT, see [LICENSE](LICENSE).
- **Organisers' toolkit** (`qfbench2-common`, v2.6.1) is CC BY-NC 4.0. It is *installed* from
  its official GitHub release at build time, not copied here.
- **Track 2 kit** (`qfbench2-track-forecasting`, commit `b9c663d`) is MIT. It provides the card
  and panel readers, the reference walks used as fallbacks, and the scorer.
- **Market data and text corpora** belong to the organisers and their sources, under the kit's
  `DATA-LICENSE.md`. None of it is included; `data/` is git-ignored. `results/` holds only
  scores derived from it.

Thanks to the Agenthon 2026 organisers and the Track 2 team for the kit, the practice cards
and the published answers that made honest evaluation possible.

---

**Author:** Saee Shete · [github.com/sash071206](https://github.com/sash071206)
