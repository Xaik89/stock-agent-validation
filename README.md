# Stock Agent · Quantitative research and backtesting

[![Validate and deliver](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml/badge.svg)](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml)

I built this framework to audit experiments on my stock research platform. Coding agents let me test more ideas. Each additional trial gives me another chance to mistake luck for a useful signal. I want to know how a result changes when I move the fill, reconstruct the data available at the time or repeat the entire selection process on new dates.

The public lab runs offline. It includes the execution engine, statistical tests and synthetic controls. Strategies, market datasets, credentials and order routing stay private.

## Validation framework

![Six groups of checks cover point-in-time data, execution, temporal splits, statistical inference, multiple testing and sensitivity.](docs/framework.svg)

[System architecture](docs/architecture.md) · [Execution and accounting](docs/backtesting.md) · [Statistical methods](docs/methods.md) · [Source code](validation_lab/)

## What happens when the search gets wider?

I generated **eight portfolios independently of prices** and simulated each on the same four assets for 720 days. In each window, the selector chooses the best historical Sharpe ratio, leaves a six-day gap, then scores that portfolio over the next 120 trading days.

![Searching more portfolios lifts median training Sharpe while the held-out result deteriorates in this run.](docs/search.svg)

With all eight candidates, median training Sharpe reached **+0.719**. Median held-out Sharpe was **−1.119**. Three of five selections scored below zero. The [review recorded a rejection](docs/methods.md#selection-review) because the median failed the retrospective screen.

This is one synthetic run in a fixed candidate order. [Inspect all five windows](docs/validation.md) and see why 70 symmetric splits answer a different question.

## Three experiments to reproduce

| Question | Result | Evidence |
| --- | --- | --- |
| Can the trade capture an overnight jump? | A close fill earns +30%. A next-open fill earns +1.5625% on the same prices. | [Execution test](docs/backtesting.md) |
| Can an unchanged value leak information? | A future revision lifts apparent accuracy from 52.9% to 88.2%. Its timestamp fails the audit on the first decision. | [Publication history](docs/leakage.md) |
| Does the best result clear the search penalty? | Full-sample winner Sharpe +0.479. Estimated maximum under the null +0.636 across eight trials. | [Trial dispersion and DSR](docs/methods.md#search-bias) |

## How stable is the result?

For a portfolio fixed before ranking, I shuffled ledger outcomes 1,000 times and separately resampled daily returns in 21-day blocks. The first test changes the path. The second estimates uncertainty in Sharpe.

![The ledger paths end at the same loss. The bootstrap interval for the fixed portfolio spans zero.](docs/uncertainty.svg)

[Cost and volatility sensitivity](docs/methods.md#costs-and-market-exposure) · [Known-signal and noise controls](docs/experiment.md) · [Two-feed reconciliation](docs/methods.md#data-integrity)

## Research foundations

| Method | Reference | Implementation |
| --- | --- | --- |
| Deflated Sharpe Ratio | [Bailey and López de Prado, 2014](https://doi.org/10.3905/jpm.2014.40.5.094) | [Trial-level adjustment](validation_lab/evidence.py) |
| Probability of backtest overfitting | [Bailey et al., 2017](https://doi.org/10.21314/JCF.2016.322) | [Symmetric splits](validation_lab/statistics.py) |
| Circular block resampling | [Politis and Romano](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data) | [Bootstrap](validation_lab/validation.py) |
| Factor attribution | [Newey and West, 1987](https://doi.org/10.2307/1913610) | [HAC covariance](validation_lab/factor_attribution.py) |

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

Start with `dist/validation.json` and the four generated SVG figures. [GitHub Actions](.github/workflows/validate.yml) tests three Python versions and checks the figures and reference report byte for byte. [Download a run](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml) for the CSVs, reports, dependency versions, commit ID and checksums.

[Output guide](docs/architecture.md#output-files) · [Regression suite](tests/) · [Method assumptions and limitations](docs/methods.md)
