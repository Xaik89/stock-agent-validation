# Backtesting and accounting

## The overnight gap

![A close fill earns the full move from 100 to 130. A next-open fill buys at 128 and earns 1.5625 percent.](execution.svg)

The [entry-gap regression test](../tests/test_fill_timing_impact.py#L10-L28) starts flat, switches to a 100% target and sets trading costs to zero. The two final balances differ by \$28,437.50 purely because the assumed entry prices differ. Another test makes the opening price equal to the prior close. The two equity paths then agree.

## One daily update

In [next-open mode](../validation_lab/engine.py), the previous position earns the close-to-open move. The engine then charges for changes in exposure and assigns the open-to-close move to the newly filled weights.

| Step | Calculation | What to inspect in `equity.csv` |
| --- | --- | --- |
| Carry | Previous weights × overnight asset returns, summed across assets | `carried_book_overnight_return` |
| Fill | Sum of absolute changes in weights | `turnover` |
| Hold | New weights × intraday asset returns, summed across assets | `post_fill_intraday_return` |
| Deduct costs | Gross return less trading and financing costs | `net_return` |
| Compound | Previous equity × (1 + net return) | `equity` |

The engine records the overnight move at the new weights in `new_book_signal_to_fill_gap` for diagnosis. Adding it to the new position’s return would credit a move that happened before the fill.

## Costs in the demo

The [demo](../validation_lab/demo.py) starts each account at \$100,000. It sets fees to 1 basis point and slippage to 2 basis points per unit of turnover. The [cost model](../validation_lab/costs.py) also applies an impact rate of 0.001 times the square root of participation. The engine uses absolute weight change times initial capital divided by dollar volume to estimate participation. Financing applies to exposure above one when configured.

## Two accounting checks

- Start with \$100 and keep half the account invested as a price moves from \$100 to \$200 and back to \$100. With no fees, the account reaches \$150 and then \$112.50. The ledger must show the same \$12.50 gain. A fixed half-share would have earned zero. The engine assumes rebalancing to the target and charges only explicit target changes.
- Start with \$100 and take three trade outcomes of −\$20, +\$5 and +\$5. Maximum drawdown is 20%. Omitting the initial cash balance would hide the entire loss.

Open positions at the last close are valued with `marked=True`. Those rows do not represent executed exits. [Regression tests](../tests/test_validation.py) also reconcile fees and turnover when positions close every day.

## Modeling boundaries

- The daily engine applies target weights to returns and charges changes in targets. The next-open model adds overnight and intraday contributions using the old and new books. It is a bar-level approximation. The [intraday simulator](../validation_lab/execution.py) provides a separate way to investigate fill latency.

[Inspect the output files](architecture.md#output-files) · [Audit selection bias](validation.md)

[Back to Stock Agent](../README.md)
