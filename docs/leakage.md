# Auditing point-in-time data

![At decision time t the original observation is public. The label arrives one tick later and the revision two ticks later. Using that revision fails the audit.](publication-time.svg)

## A separate leakage experiment

A historical data vendor corrects an indicator two ticks after each observation. If you download the latest table today, can you tell which values a model actually saw when it made a prediction?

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

An empty diff means the [reference report](../reference.json) was reproduced. It includes each fold’s boundaries, last available training label and correct prediction count.

### Two independent checks

**1. What was known at prediction time?** [vintages.py](../vintages.py) separates the time an event occurs from the time a version is published. At tick *t*, the agent sees the initial observation. The direction label arrives at *t + 1*. A revised observation arrives at *t + 2*. Rebuilding each feature at its original cutoff keeps that revision out of both training and evaluation.

**2. Were all training targets available?** [splits.py](../splits.py) builds six expanding windows. The last training index plus the label horizon plus a safety gap must be strictly earlier than the first test index. A chronological split alone can still include a target that is unknown when testing begins.

| Fold | Train rows | Last label available | Buffer | Test rows |
| --- | --- | --- | --- | --- |
| 1 | 0–119 | 120 | 121–122 | 123–182 |
| 2 | 0–179 | 180 | 181–182 | 183–242 |

[backtest.py](../backtest.py) refits once per block. It chooses whether to follow or invert a binary signal using the training slice alone. The final partial block contributes 57 cases. Accuracy weights each decision equally. The rejected run is scored separately so that the effect of the bug remains measurable.

The [standalone tests](../test_validation.py) also change future revisions and rerun the historical feature computation. If an earlier decision changes, the test fails.

## Can a model learn a known signal?

Run `python -m validation_lab.experiment --seed 17`. This [synthetic classification task](experiment.md) has six refits and 1,800 held-out decisions. Labels are released two ticks late. The simulation deliberately includes a revision that encodes the answer.

| Model input | Accuracy | Decision |
| --- | ---: | --- |
| Training class frequency | 49.67% | Baseline |
| Independent noise | 49.33% | No gain |
| Planted signal with 20% label noise | 80.56% | Consistent with the known 80% ceiling in expectation |
| Future revision | 100% | Rejected before scoring, measured separately for diagnosis |

This experiment checks feature provenance and fitting. The portfolio [simulation](architecture.md) tests execution separately.

The two tests deliberately use different clocks. The 357-decision example releases labels after one tick and revisions after two. The 1,800-decision experiment releases labels after two ticks and revisions after three.

[Back to Stock Agent](../README.md)
