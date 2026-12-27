# Can a walk-forward model learn a signal without seeing the future?

Run the [experiment](../validation_lab/experiment.py) from the repository root with Python 3.11–3.13. The simulation uses only the standard library. The [tests](../tests/test_experiment.py) use pytest.

```sh
python -m validation_lab.experiment --seed 17
python -m pytest -q tests/test_experiment.py
```

## A known answer

Two independent fair bits arrive at tick `t`. The binary outcome is their XOR, flipped independently with probability 0.2. A second pair of bits is pure noise. The best possible classifier using the original pair has 80% expected accuracy. The learner sees neither this rule nor the flip rate.

The label becomes available at `t + 2`. At `t + 3`, a deliberately bad revision replaces the first bit so the pair's XOR equals the observed label. The latest version can look perfect even with chronological splits. Checking the publication timestamp catches the error even when the two versions happen to carry identical bits.

## Six forecasts of 300 decisions each

The [expanding split](../splits.py) first trains on ticks 0–599. The last training label arrives at 601. The model freezes before tick 602 and predicts through tick 901. Each refit adds 300 training examples. Every feature, including each training feature, is reconstructed as of its original decision tick. All training labels must arrive strictly before the block begins.

The learner groups rows by their observed bit pair. A group with `k` positives among `n` training rows receives probability `(k + 1) / (n + 2)`. The prior pools all rows into one group. A probability of at least 0.5 predicts class one. The Brier score averages squared probability error over decisions. Lower is better.

| Input, seed 17 | Correct / 1,800 | Accuracy | Brier | Audit |
| --- | ---: | ---: | ---: | --- |
| Training prior | 894 | 49.67% | 0.250680 | Pass |
| Independent noise | 888 | 49.33% | 0.252912 | Pass |
| Original pair | 1,450 | 80.56% | 0.156831 | Pass |
| Latest revision | 1,800 | 100% | 0.000015 | Rejected at tick 0 |

The JSON keeps the rejected score under `diagnostic_only`. Smoothing explains its small nonzero Brier score. The noise control stays close to chance and the original pair recovers the planted interaction. These are synthetic classification results for one seed. They give no estimate of trading performance.
