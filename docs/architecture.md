# Architecture of the offline research framework

![The portfolio simulation produces account histories for two parallel analyses.](architecture.svg)

## What the demo runs

The [entry point](../validation_lab/demo.py) creates open and close prices, a benchmark and daily dollar volume. It uses independent random streams for market data and allocations. For each of eight portfolios, 36 sets of weights repeat for 20 bars each. Every fourth block, starting with the first, is in cash.

1. **Fix the comparison.** Replay `book_0` twice, first with close fills and then with next-open fills. Use the latter for extended diagnostics.
2. **Build a return panel.** Reuse the next-open result for `book_0` and run the other seven accounts with the same timing. Each column holds one account’s daily net returns.
3. **Measure selection effects.** Run chronological selection and symmetric splits on the panel. Keep both separate from the bootstrap for the fixed portfolio.

## Output files

| File in `dist/` | Contents | Scope |
| --- | --- | --- |
| `equity.csv` | Gross and net returns, costs, exposure, overnight and intraday legs, equity | Next-open `book_0` |
| `fills.csv` | Target changes and estimated trading costs | Next-open `book_0` |
| `round_trips.csv` | Position reductions and terminal marks | Next-open `book_0` |
| `candidates.csv` | Aligned daily net returns | All eight next-open accounts |
| `validation.json` | Execution comparison, portfolio diagnostics, selection results and overfitting estimate | Full run |
| `selection.svg` | Training and test Sharpe by fold | Selected accounts |

## Follow a run through the code

| Stage | Implementation | Check |
| --- | --- | --- |
| Decision time | [Input guards](../validation_lab/lookahead.py) and the separate [revision audit](../vintages.py) | Do timestamps align, has the lookback window closed and was the feature actually available? |
| Execution | [Weight engine](../validation_lab/engine.py) and [intraday fills](../validation_lab/execution.py) | Does a new position miss the overnight gap before its first open? How does extra latency change the fill? |
| Accounting | [Fees and slippage](../validation_lab/costs.py), [capacity](../validation_lab/capacity.py) and [metrics](../validation_lab/metrics.py) | Can the net curve be reconciled to gross returns, turnover, market impact and financing? |
| Inference | [Validation](../validation_lab/validation.py) and [cost stress](../validation_lab/cost_stress.py) | Does the conclusion change with block resampling, repeated permutations or higher costs? |
| Selection | [Outer windows](../validation_lab/nested_walkforward.py), [train-only selector](../validation_lab/selection.py) and [selection statistics](../validation_lab/statistics.py) | Does the training winner generalize? How much does the number of trials affect Sharpe significance? |
| Attribution | [Factors](../validation_lab/factor_attribution.py), [benchmarks](../validation_lab/benchmarks.py) and [regimes](../validation_lab/regimes.py) | Is the result explained by market exposure, a benchmark or a small subset of days? |

[Start at the demo](../validation_lab/demo.py) to see the modules connected. [The regression suite](../tests/) includes a scalar cross-check of per-asset P&L and impact, a future-data mutation test, missing-open rejection and a test for noncontiguous regime returns.

## Separate checks for data leakage

The portfolio engine checks index alignment and the validity of price inputs. These checks alone cannot establish when a feature was published. The [revision experiment](leakage.md) and [known-signal experiment](experiment.md) use explicit publication times and delayed labels. Neither supplies the demo’s portfolio weights.

[Execution and accounting](backtesting.md) · [Statistical validation](validation.md)

[Back to Stock Agent](../README.md)
