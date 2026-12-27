# Stock Agent · Backtest validation

[![Validate and deliver](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml/badge.svg)](https://github.com/Xaik89/stock-agent-validation/actions/workflows/validate.yml)

A historical data vendor corrects an indicator two days after each observation. If you download the latest table today, can you tell which values a model actually saw when it made a prediction?

This small Python experiment recreates a validation problem from my stock research platform. The data is synthetic, the estimator is deliberately simple and the two runs use exactly the same test windows. **Changing which revision is visible moves accuracy by 35.3 percentage points.**

| Input seen by the model | Correct decisions | Accuracy | Audit |
| --- | ---: | ---: | --- |
| Always predict up | 189 / 357 | 52.9% | Reference |
| Version available at decision time | 189 / 357 | 52.9% | Pass |
| Latest revision, including future updates | 315 / 357 | 88.2% | **Rejected at tick 3** |

The valid model ties the baseline. The apparent gain comes from a future revision that encodes information about the outcome. This is a constructed failure case. No market returns or trading performance are inferred.

## Reproduce it

Python 3.11+ with the standard library. No downloads, API keys or market feeds are needed after cloning.

```sh
git clone https://github.com/Xaik89/stock-agent-validation.git
cd stock-agent-validation
python3 -m unittest discover -v
python3 backtest.py > report.json
diff -u reference.json report.json
```

An empty diff means the [reference report](reference.json) was reproduced. It includes each fold’s boundaries, last available training label and correct prediction count.

## Two independent checks

**1. What was known at prediction time?** [vintages.py](vintages.py) separates the time an event occurs from the time a version is published. At tick *t*, the agent sees the initial observation. The direction label arrives at *t + 1*. A revised observation arrives at *t + 2*. Rebuilding each feature at its original cutoff keeps that revision out of both training and evaluation.

**2. Were all training targets available?** [splits.py](splits.py) builds six expanding windows. The last training index plus the label horizon plus a safety gap must be strictly earlier than the first test index. A chronological split alone can still include a target that is unknown when testing begins.

| Fold | Train rows | Last label available | Buffer | Test rows |
| --- | --- | --- | --- | --- |
| 1 | 0–119 | 120 | 121–122 | 123–182 |
| 2 | 0–179 | 180 | 181–182 | 183–242 |

[backtest.py](backtest.py) refits once per block. It chooses whether to follow or invert a binary signal using the training slice alone. The final partial block contributes 57 cases. Accuracy weights each decision equally. The rejected run is scored separately so that the effect of the bug remains measurable.

## Tests and delivery

[The test suite](test_validation.py) covers boundary equality, missing and duplicate timestamps, truncated histories, edits to future observations, a deliberately leaking fold and a contaminated feature. Seed 17 fixes the example. Its generator makes the initial signal correct with probability 0.54 and the revision correct with probability 0.90.

[GitHub Actions](.github/workflows/validate.yml) checks Python 3.11, 3.12 and 3.13 on pull requests and pushes to main. Only a passing main push delivers a report artifact with the commit ID and a SHA-256 checksum. The report is the deliverable. This project has no brokerage connection or live execution path.
