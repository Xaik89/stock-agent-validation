# Stock Agent · Backtesting and validation

[![Validate and deliver](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml/badge.svg)](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml)

This is the offline backtesting and validation core I extracted from my stock research platform. It takes prices, target weights and execution assumptions as inputs. You can inspect the entire path from a decision to a fill, a cost-adjusted equity curve and a statistical audit.

The demo uses **four synthetic assets, eight randomly generated portfolios and 720 trading days**. The order schedules are generated independently of the prices. All examples run offline. The private strategies, datasets, broker connections and order routing stay outside this repository.

## What survives a fresh test window?

At each of five dates, the selector ranks the eight portfolios using only the training period. It leaves a six-bar gap, freezes the choice and scores it on the next 120 days. In three of the five windows the selected portfolio has a negative held-out Sharpe despite a positive training score. The five selections use two distinct portfolios.

![Training and held-out Sharpe for five chronological folds](docs/selection.svg)

| Seed 17 | Result | Interpretation |
| --- | ---: | --- |
| Median held-out Sharpe | −1.119 | The typical selected portfolio did poorly on fresh data. |
| Probability of backtest overfitting | 30% | On 21 of 70 symmetric splits, the training winner ranked in the lower half on the complementary sample. |
| Fixed portfolio, next-open Sharpe | −0.423 | The first portfolio was fixed before comparing results. |
| 95% block-bootstrap interval for that portfolio | [−1.429, +0.618] | The interval includes zero. Each resample uses 21-day blocks. |

The chronological experiment and symmetric splits answer different questions. Only the chronological run restricts selection to the past. Both illustrate a validation procedure on simulated data. They say nothing about expected market returns.

## Run the full pipeline

Use Python 3.11–3.13. From a fresh checkout on macOS or Linux, run the following.

```sh
git clone https://github.com/Xaik89/stock-agent-validation.git
cd stock-agent-validation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m validation_lab.demo --seed 17 --output dist
```

Open `dist/selection.svg` to inspect the chart. Look in `validation.json` for the full report, including warnings. The CSVs hold the equity curve, target changes, realized P&L and terminal valuations and the aligned candidate return panel. Each candidate is a separate simulated account. The fold comparison does not simulate reallocating capital between accounts.

## Follow a run through the code

| Stage | Implementation | Check |
| --- | --- | --- |
| Decision time | [Input guards](validation_lab/lookahead.py) and [historical revisions](vintages.py) | Do timestamps align, has the lookback window closed and was the feature actually available? |
| Execution | [Weight engine](validation_lab/engine.py) and [intraday fills](validation_lab/execution.py) | Does a new position miss the overnight gap before its first open? How does extra latency change the fill? |
| Accounting | [Fees and slippage](validation_lab/costs.py), [capacity](validation_lab/capacity.py) and [metrics](validation_lab/metrics.py) | Can the net curve be reconciled to gross returns, turnover, market impact and financing? |
| Inference | [Validation](validation_lab/validation.py) and [cost stress](validation_lab/cost_stress.py) | Does the conclusion change with block resampling, repeated permutations or higher costs? |
| Selection | [Outer windows](validation_lab/nested_walkforward.py), [train-only selector](validation_lab/selection.py) and [selection statistics](validation_lab/statistics.py) | Does the training winner generalize? How much does the number of trials affect Sharpe significance? |
| Attribution | [Factors](validation_lab/factor_attribution.py), [benchmarks](validation_lab/benchmarks.py) and [regimes](validation_lab/regimes.py) | Is the result explained by market exposure, a benchmark or a small subset of days? |

[Start at the demo](validation_lab/demo.py) to see the modules connected. [The regression suite](tests/) includes a scalar cross-check of per-asset P&L and impact, a future-data mutation test, missing-open rejection and a test for noncontiguous regime returns.

### Two accounting checks

- Start with $100 and keep half the account invested as a price moves from $100 to $200 and back to $100. With no fees, the account reaches $150 and then $112.50. The ledger must show the same $12.50 gain. A fixed half-share would have earned zero. The engine assumes rebalancing to the target and charges only explicit target changes.
- Start with $100 and take three trade outcomes of −$20, +$5 and +$5. Maximum drawdown is 20%. Omitting the initial cash balance would hide the entire loss.

Open positions at the last close are valued with `marked=True`. Those rows do not represent executed exits. [Regression tests](tests/test_validation.py) also reconcile fees and turnover when positions close every day.

### Modeling boundaries

- The daily engine applies target weights to returns and charges changes in targets. The next-open model adds overnight and intraday contributions using the old and new books. It is a bar-level approximation.
- [Fixed-book diagnostics](validation_lab/walkforward.py) score one existing stream across 28 combinations of blocks. They do not refit. [Chronological selection](validation_lab/selection.py) repeats the candidate choice on each training slice.
- Full-sample regime quantiles describe the past. Using them as decision inputs would leak information. The impact stress grid includes a stress scenario at 100% participation, distinct from the volume-based impact in the engine.
- Shuffling ledger outcomes probes path sensitivity. The demo includes 68 position reductions and 4 terminal marks. Return permutations test timing. Neither establishes whether a feature was available on the decision date.

## Can a model learn a known signal?

Run `python -m validation_lab.experiment --seed 17`. This [synthetic classification task](docs/experiment.md) has six refits and 1,800 held-out decisions. Labels are released two ticks late. The simulation deliberately includes a revision that encodes the answer.

| Model input | Accuracy | Decision |
| --- | ---: | --- |
| Training class frequency | 49.67% | Baseline |
| Independent noise | 49.33% | No gain |
| Planted signal with 20% label noise | 80.56% | Consistent with the known 80% ceiling in expectation |
| Future revision | 100% | Rejected before scoring, measured separately for diagnosis |

This experiment checks feature provenance and fitting. The portfolio simulation above tests execution separately.

## A separate leakage experiment

A historical data vendor corrects an indicator two days after each observation. If you download the latest table today, can you tell which values a model actually saw when it made a prediction?

| Input seen by the model | Correct decisions | Accuracy | Audit |
| --- | ---: | ---: | --- |
| Always predict up | 189 / 357 | 52.9% | Reference |
| Version available at decision time | 189 / 357 | 52.9% | Pass |
| Latest revision, including future updates | 315 / 357 | 88.2% | **Rejected at tick 0** |

The first revised value happens to match the original. Its publication time still fails the audit. Comparing only values would first detect the error at tick 3. The valid model ties the baseline. The apparent gain comes from a future revision that encodes information about the outcome. This is a constructed failure case. No market returns or trading performance are inferred.

Run the separate, standard-library-only example from the same checkout.

```sh
mkdir -p dist
python backtest.py > dist/report.json
diff -u reference.json dist/report.json
```

An empty diff means the [reference report](reference.json) was reproduced. It includes each fold’s boundaries, last available training label and correct prediction count.

### Two independent checks

**1. What was known at prediction time?** [vintages.py](vintages.py) separates the time an event occurs from the time a version is published. At tick *t*, the agent sees the initial observation. The direction label arrives at *t + 1*. A revised observation arrives at *t + 2*. Rebuilding each feature at its original cutoff keeps that revision out of both training and evaluation.

**2. Were all training targets available?** [splits.py](splits.py) builds six expanding windows. The last training index plus the label horizon plus a safety gap must be strictly earlier than the first test index. A chronological split alone can still include a target that is unknown when testing begins.

| Fold | Train rows | Last label available | Buffer | Test rows |
| --- | --- | --- | --- | --- |
| 1 | 0–119 | 120 | 121–122 | 123–182 |
| 2 | 0–179 | 180 | 181–182 | 183–242 |

[backtest.py](backtest.py) refits once per block. It chooses whether to follow or invert a binary signal using the training slice alone. The final partial block contributes 57 cases. Accuracy weights each decision equally. The rejected run is scored separately so that the effect of the bug remains measurable.

The [standalone tests](test_validation.py) also change future revisions and rerun the historical feature computation. If an earlier decision changes, the test fails.

## Continuous integration and delivery

[GitHub Actions](.github/workflows/validate.yml) runs the tests and regenerates the chart and reference report on all three Python versions. A successful push to main also builds the downloadable research bundle with the exact commit ID and SHA-256 checksums. The [workflow runs](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml) retain these artifacts for 14 days.
