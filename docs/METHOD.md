# Method in detail

This page walks through `t2agent/model.py` step by step, with the maths behind each choice.
For the competition and the results, see the [README](../README.md).

## 1. From a card to daily moves

A card names assets `a = 1..k`, horizons `h` in business days, a target type (`level` for
yields and exchange rates, `log_return` for equity factors) and an as-of date `t`.

For each asset, the history `x_1 .. x_T` up to `t` is turned into daily moves:

```text
level:       r_i = x_i - x_(i-1)
log_return:  r_i = log(1 + x_i)        (the panel already holds per-day simple returns)
```

A move whose two observations are more than `max(10 x median spacing, 5 days)` apart is
dropped (`steps_from_series`). Some cards ship an early window plus a single row at the as-of
date with years withheld in between; differenced naively, that gap would look like one day in
which the asset moved a decade's worth.

## 2. Volatility

The daily variance forecast for each asset (`asset_variance`) blends a recent-weighted estimate
with a longer-run one:

```text
EWMA:     v_i = lambda * v_(i-1) + (1 - lambda) * r_i^2,  lambda = 0.94   (started from the mean of the first 60 r^2)
long:     L   = sample variance of the last W moves
sigma^2 = w * v_T + (1 - w) * L
```

| Preset | `w` (EWMA weight) | `W` (long window) | Used for |
| --- | --- | --- | --- |
| `submitted` | 0.8 | 500 | the scored Final entry |
| `v2` | 0.0 | 250 | built after the event-week practice set; never scored |

With `lambda = 0.94` the EWMA's half-life is about 11 business days. A series whose last usable
move is more than 45 days old (a transfer card's withheld window) skips the EWMA and uses
`1.3 x L`, admitting that the forecaster knows little about the current regime.

Why not M0's choice (plain variance of the last 300 moves)? Over 1-4 days, recent volatility is
a better predictor than a long average on random weeks: the backtest in the README measures it.
The exception, found later, is weeks with a scheduled event: calm days before a central-bank
decision drag the EWMA down just before the move. That is what `v2` addresses.

## 3. Co-movement

`correlation` divides each asset's moves by its own one-step-ahead EWMA volatility, takes the
Pearson correlation of those standardised moves over the last 250 dates all assets share, and
shrinks it toward the identity:

```text
R = (1 - 0.03) * corr(z) + 0.03 * I,   then clipped to positive definite and rescaled to unit diagonal
```

Standardising first means a calm stretch and a stressed stretch carry equal weight; otherwise
the correlation is dominated by the most volatile weeks. The shrink keeps the Cholesky factor
stable when assets are nearly collinear (3-month vs 6-month bills).

## 4. Fat-tailed joint innovations

`_innovations` draws, for each of `N = 2000` draws and each day `d = 1..D`:

```text
z_(n,d) = L g_(n,d) * sqrt((nu - 2) / w_n),   g ~ N(0, I_k),  w_n ~ chi^2(nu),  nu = 8,  L L' = R
```

This is a multivariate Student-t with 8 degrees of freedom, scaled to unit variance. The mixing
variable `w_n` is shared across all days of a draw (`shared_scale=True`), so some draws are
calm paths and others are turbulent ones: uncertainty about the volatility itself, which
fattens the tails at multi-day horizons too. Draws come in antithetic pairs (`z` and `-z`),
which makes the forecast symmetric and halves the Monte Carlo noise in the score.

## 5. Paths

```text
X_(n, a, h) = anchor_a + drift_a * s + sigma_a * sum_(d=1..s) z_(n,d,a),   s = steps to horizon h
```

- `anchor` is the last observation for a level target, 0 for a cumulative log return.
- `drift` is 0 for levels: a trailing mean change times 1-4 days is mostly noise and only adds
  error. (M0 includes it.)
- `s` is the declared horizon, or the business days from the asset's last observation to the
  card's target date when the card publishes target dates, which absorbs publication lags.

Because every horizon of a draw is read off one cumulative path, `cov(X_h, X_g) = min(s_h, s_g) sigma^2`:
the same cross-horizon structure the joint variogram term rewards.

## 6. Text layer

`t2agent/text.py` runs only when the harness provides `MODEL_ENDPOINT` (the organisers' House
model, NVIDIA Nemotron 3 Super 120B). It reads the card's documents dated on or before the
as-of date, newest first, up to ~14,000 characters, and asks one question: how eventful are the
next few business days for these assets - calm, normal, elevated or high? The answer scales the
variance:

| Label | calm | normal | elevated | high |
| --- | --- | --- | --- | --- |
| Variance multiplier | 0.9 | 1.0 | 1.15 | 1.3 |

It never moves the centre. Temperature 0, at most 2 requests per card (the budget is 25), a
75-second timeout, and any failure (no endpoint, refusal, unparseable reply) leaves the
multiplier at 1.0. Its worst case is a ~14% wider or ~5% narrower distribution on one card.

## 7. Never crash

A card that errors scores 8.0, the worst value, so `cli.build` falls back in order:

1. monthly macro cards: the organisers' calendar-month random walk (it handles publication lags
   and named observation months);
2. daily cards: `model.simulate`;
3. the organisers' reference Gaussian walk;
4. a crude walk at 0.5% of the level per day;

and finally replaces any non-finite draw. An asset with no usable variance gets a scale from its
level; a genuinely flat series (a peg) stays flat.

## 8. Output

`forecast.parquet` (`draw, asset, horizon, value`, 2,000 draws per cell), `forecast_meta.json`
(unit id, as-of, assets, horizons, draw count) and `forecast_rationale.md` (the per-asset scale,
the method used, what the text layer decided). The integrity gate refuses any other file in the
output folder.
