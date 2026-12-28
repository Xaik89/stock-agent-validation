# Reading the statistical audit

The [portfolio demo](../validation_lab/demo.py) writes `validation.json`. It keeps three questions separate. How reliable is a fixed portfolio? How unusual is the best score after a search? How well does the selection rule perform on the next dates?

## Data integrity

[Feed reconciliation](../validation_lab/reconciliation.py) requires matching symbol and timestamp coverage. It rejects duplicate keys, nonpositive prices and nonfinite values. Specify the price field and compare either relative levels against the right-hand feed or the absolute difference between successive simple returns. The default tolerance of 0.005 means 0.5% for relative levels or 0.5 percentage points for returns.

The demo runs three deliberate checks in `feed_controls`. Halving every price fails the level test but preserves the returns. Raising one scaled price by 10% then fails the return test. Incomplete coverage fails even if overlapping quotes agree. Two vendors can share a mistake, so agreement alone cannot establish correctness.

The [historical revision audit](leakage.md) separately checks publication times. The [planted signal experiment](experiment.md) adds a known ceiling, independent noise and a deliberately leaked control.

## Execution and accounting

[Next-open accounting](backtesting.md) separates the carried position’s overnight return from the new position’s intraday return. The [tests](../tests/test_validation.py) compare turnover, costs and profit with an independent calculation. A position still open at the end contributes a terminal valuation. It incurs no invented exit fee.

## Temporal validation

[Walk-forward selection](validation.md) refits the choice of portfolio from past dates in each of five folds. The gap covers one label bar and five embargo bars. Independently, `fixed_book` includes 28 combinations of two test blocks out of eight. Those are partitions of an existing return stream. There is no model refit in the fixed-book diagnostic.

![Five expanding windows with independent training choices.](walk-forward.svg)

## Statistical inference

![Shuffled cumulative ledger outcomes and block bootstrap Sharpe estimates.](uncertainty.svg)

| Report field | What changes | What remains fixed |
| --- | --- | --- |
| `validation.monte_carlo` | Order of 68 reductions and four terminal marks | Dollar results and final cumulative P&amp;L |
| `validation.permutation` | Alignment of returns with the daily positions | Exposure schedule, transaction costs and pairing of return legs |
| `diagnostics.permutation_block` | Blocks of 21 rows, repeated over three seeds | Within-block order |
| `diagnostics.block_bootstrap` | Contiguous 21-day blocks sampled with replacement and wraparound | Number of daily returns and the portfolio under test |

The blue band shows pointwise 5th and 95th percentiles. Shuffling ignores overlapping trades and capital constraints. Its path Sharpe uses trade events, whereas the bootstrap uses daily returns. The single-day permutation p-value is 0.600 in this run. The median blocked p-value is 0.642. These estimates use the [plus-one correction](https://doi.org/10.2202/1544-6115.1585). They depend on the assumed exchangeability of rows or blocks.

The 95% bootstrap interval of [−1.429, +0.618] belongs to the preselected account. It does not quantify uncertainty about the winner of the search.

## Search bias

![Training and held-out medians as more candidate accounts enter the search.](search.svg)

The [search curve](../validation_lab/figures.py) includes the first two portfolios, then the first three, through all eight. Each point repeats the full five-fold selection. The prefixes share candidates and dates, so the points are dependent. A different order could produce a different curve.

**Deflated Sharpe Ratio.** In `search_audit`, the [trial audit](../validation_lab/evidence.py) removes identical histories, computes annualized daily Sharpe for each remaining column and estimates their sample standard deviation. Seed 17 yields eight histories, dispersion 0.436 and an in-sample winner of +0.479. The expected maximum under the model is +0.636. The reported one-sided tail estimate is 0.605.

The [implementation](../validation_lab/statistics.py) uses skewness, Pearson kurtosis and a large-sample variance approximation with denominator T. It uses population volatility for daily Sharpe. The chronological selector uses sample volatility. Candidate correlations, repeated runs outside the panel and serial dependence limit the interpretation of the adjustment. The default single-series diagnostic in `validation.deflated_sharpe` uses an estimator-error proxy for dispersion. Use `search_audit.deflation` for the panel-based estimate.

**Probability of backtest overfitting.** The [70 complementary splits](validation.md#symmetric-splits) put the winner in the bottom half 21 times. This rank diagnostic allows nonchronological partitions. Neither it nor the Deflated Sharpe Ratio provides a probability of future profitability.

## Costs and market exposure

![A transaction-cost grid with impact disabled, alongside Sharpe by realized benchmark volatility.](sensitivity.svg)

- **Cost stress.** The figure selects the zero-impact plane of the [stress grid](../validation_lab/cost_stress.py) to isolate linear fees and slippage. Higher costs reduce net Sharpe from −0.401 to −0.486 across the grid. The other planes use a 100% participation stress assumption. The original replay estimates participation from traded value and volume.
- **Regimes.** The [volatility split](../validation_lab/regimes.py) uses a 21-day lookback and full-sample quantiles. Periods between the two cutoffs and dates without enough volatility history are omitted. The separate trend diagnostic puts the initial moving-average warm-up in the residual group labelled bear. Treat these groups as retrospective descriptions.
- **Attribution.** The [factor regression](../validation_lab/factor_attribution.py) uses the synthetic index, six Newey–West lags and 719 aligned observations. Estimated market beta is 0.689. The intercept t-statistic is −0.61. The report also compares simple benchmarks and [estimates trading capacity](../validation_lab/capacity.py).

## Selection review

The [illustrative screen](../validation_lab/evidence.py) was added after seeing seed 17. Its scope is the selection rule. It does not combine every diagnostic into a score.

| Status | Condition |
| --- | --- |
| `insufficient_evidence` | Missing or invalid required fold scores or symmetric split results |
| `reject` | Median held-out Sharpe at most zero, or a bottom-half frequency of at least 50% |
| `needs_fresh_holdout` | Both conditions clear. An independent confirmation is still required. |

In this run, the median of −1.119 triggers rejection. The 30% overfitting estimate alone would have cleared the screen. Before a confirmatory study, freeze the candidate set, experiment budget, thresholds and untouched dates.

[Back to Stock Agent](../README.md)
