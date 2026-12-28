# Stock Agent · Backtesting and validation

[![Validate and deliver](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml/badge.svg)](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml)

I extracted this offline research framework from my stock research platform to answer three questions. **Could the position have earned that return? Was the data available at decision time? Does the result hold up on unseen dates?**

The demo simulates four assets and eight portfolios over 720 trading days. A separate random generator sets the portfolio weights independently of prices. That makes it possible to see how convincing a backtest can look even when the allocations contain no signal.

![The execution engine produces eight account histories. One portfolio tests fill timing, while the return panel tests selection bias.](docs/architecture.svg)

[Architecture and code](docs/architecture.md) · [Backtesting](docs/backtesting.md) · [Statistical validation](docs/validation.md) · [Data leakage](docs/leakage.md)

## Which returns belong to the portfolio?

A stock closes at \$100, opens at \$128 and ends the day at \$130. A backtest that buys at the first close records **+30%**. An order filled at the next open earns **+1.5625%**. This zero-cost test changes only the fill time.

[Follow both fills through the engine](docs/backtesting.md) and reconcile turnover, fees, market impact and terminal valuations.

## What survives a fresh test window?

The selector ranks the eight portfolios by training Sharpe, skips six bars and evaluates the winner on the next 120 bars. **Three of the five winners have negative held-out Sharpe ratios**, despite positive training scores.

![Five expanding training windows and their held-out results. Training uses 114 to 594 bars. Median held-out Sharpe is negative 1.119.](docs/walk-forward.svg)

[Compare the five windows, 70 symmetric splits and a block bootstrap](docs/validation.md). Each test answers a different question. The example uses synthetic returns and makes no claim about future market performance.

## A separate leakage experiment

A vendor updates a historical observation after its outcome becomes known. Using the latest revision lifts apparent accuracy from **52.9% to 88.2%**. The audit rejects the revised input at tick zero, even though its first value matches the original.

[Follow the publication timeline](docs/leakage.md) · [Reproduce the reference report](reference.json)

## Can a model learn a known signal?

In a second classification experiment, a model recovers a planted pattern with 80.56% accuracy on 1,800 held-out decisions. Independent noise scores 49.33%. A deliberately leaked feature scores 100% and fails the audit. [Inspect the six refits and noise control](docs/experiment.md).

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

Open `dist/validation.json` for the results and warnings. The [output guide](docs/architecture.md#output-files) maps the four CSVs and chart to the code that generated them. The classification experiments run separately.

## Follow a run through the code

[Start at the demo](validation_lab/demo.py) · [Engine](validation_lab/engine.py) · [Selection](validation_lab/selection.py) · [Regression tests](tests/)

## Continuous integration and delivery

[GitHub Actions](.github/workflows/validate.yml) runs the tests and reproduces the [selection chart](docs/selection.svg) and reference report on all three Python versions. A successful push to main also builds the downloadable research bundle with the exact commit ID and SHA-256 checksums. The [workflow runs](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml) retain these artifacts for 14 days.

All examples run offline. Private strategies, datasets, broker connections and order routing stay outside this repository.
