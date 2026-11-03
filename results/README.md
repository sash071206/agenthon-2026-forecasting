# Results

Every number in the main README comes from a file in this folder. Re-create them with the
commands under "Reproducing the results" in the [README](../README.md#reproducing-the-results).

| File | What it holds |
| --- | --- |
| `classic_2018_2024.csv` / `.log` | 1,200 pseudo-cards: random business days 2018–2024; Treasuries, G10 FX, equity factors; horizons {1,2,3,4}, {1}, {4}, {2} |
| `final_style_2010_2024.csv` / `.log` | 780 pseudo-cards shaped like the ranked Final: Monday as-of dates 2010–2024; T-bills, EM FX, G10 FX; two-horizon pairs |
| `practice_set.csv` / `.log` | The organisers' 22 short-horizon practice cards (`*-ps1`), scored against their published answers |
| `robustness.log` | 13 synthetic edge-case cards through the real CLI and the official admissibility gate |
| `summary.csv` | One row per suite: mean scores, % change vs M0, 95% bootstrap CI, win rate |
| `figures/score_vs_m0.png` | The chart in the README |

## How to read a score

Each card is scored with the organisers' own composite
(`0.5 × CRPS + 0.3 × variogram + 0.2 × tail pinball`). Each part is divided by the error the
organisers' baseline **M0** is *expected* to make on that card, so the baseline sits near 1.0
on every card. **Lower is better.** A card that fails to produce an admissible forecast scores
8.0. Columns `M0`, `submitted` and `v2` are the realised normalised scores of the three
forecasters on that card.

## Headline numbers

| Suite | Cards | M0 | Submitted | v2 | Submitted vs M0 | v2 vs M0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random weeks 2018–2024 | 1,200 | 1.071 | **1.036** | 1.065 | −3.2% [−4.7, −1.8] | −0.5% [−1.3, +0.2] |
| Random Mondays 2010–2024 | 780 | 1.108 | **1.048** | 1.070 | −5.4% [−7.9, −3.0] | −3.4% [−4.6, −2.4] |
| Organisers' practice set (event weeks) | 22 | 1.142 | 1.289 | **1.117** | +12.8% [−1.9, +29.5] | −2.2% [−11.1, +5.6] |

Brackets are 95% bootstrap intervals over cards. Robustness: **13 / 13** synthetic edge cases
admissible.

## Per-group detail

Random weeks 2018–2024 (mean normalised score per asset group, 100 cards each):

| Assets | M0 | Submitted | v2 |
| --- | ---: | ---: | ---: |
| UST_2Y | 1.280 | 1.201 | 1.285 |
| UST_10Y | 1.194 | 1.162 | 1.200 |
| UST_30Y | 1.051 | 1.026 | 1.053 |
| UST_2Y/5Y/10Y/30Y | 0.901 | 0.887 | 0.904 |
| EUR | 1.017 | 0.980 | 0.998 |
| JPY | 1.098 | 1.038 | 1.073 |
| AUD | 0.942 | 0.930 | 0.942 |
| EUR/GBP/JPY | 1.196 | 1.184 | 1.196 |
| NOK/SEK/CAD | 1.045 | 1.030 | 1.032 |
| MKT | 1.126 | 1.065 | 1.127 |
| MOM | 0.965 | 0.966 | 0.952 |
| MKT/SMB/HML | 1.039 | 0.967 | 1.022 |

Random Mondays 2010–2024 (60 cards each):

| Assets | M0 | Submitted | v2 |
| --- | ---: | ---: | ---: |
| UST_3M | 1.359 | 1.417 | 1.268 |
| UST_6M | 1.475 | 1.406 | 1.434 |
| UST_1Y | 1.249 | 1.136 | 1.201 |
| UST_3M/6M/1Y | 1.146 | 1.090 | 1.093 |
| EUR | 1.218 | 1.164 | 1.178 |
| EUR/JPY/CHF | 0.975 | 0.908 | 0.956 |
| BRL | 0.975 | 0.831 | 0.905 |
| MXN | 1.013 | 0.909 | 0.973 |
| INR | 1.059 | 0.952 | 1.025 |
| KRW | 0.857 | 0.871 | 0.865 |
| ZAR | 0.977 | 0.921 | 0.947 |
| KRW/INR/ZAR | 1.082 | 1.016 | 1.058 |
| MXN/BRL/ZAR | 1.023 | 1.005 | 1.011 |

The practice-set file lists all 22 cards. The cards where the submitted preset lost most
(`t2-F4-fx-brl-019`: the week of the November 2016 US election; `t2-F2-fx-eur-021`: the
October 2015 ECB meeting; `t2-F1-curve-ust1y-001`: early January 2019) are weeks where a large
move followed a quieter run-up, the pattern described under "Version 2" in the main README.

## Caveats

- Pseudo-cards are cut from the history shipped in the organisers' practice units, so they
  cover only those series and dates, and the M0 used here is a faithful re-implementation
  (`backtest/m0.py`), not the organisers' binary.
- The text layer is off in all backtests (no House model endpoint offline), so these numbers
  measure the numeric model alone.
- Twenty-two practice cards are a small sample; the interval on that row is wide.
