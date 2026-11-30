# Transaction Risk Review Benchmark

This offline ML project tests how two classifiers rank suspicious synthetic transactions when a human-review queue can only accept 5% of daily volume. It uses 32,000 scripted transactions across 100 days, point-in-time SQL features, and delayed labels. No real transactions, account identities, reimbursement decisions or payment systems are involved.

## Reproduce

Use Python 3.11+ and SQLite 3.28+ (included with recent Python builds).

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --out reproduced
```

`data.py` constructs repeatable synthetic transactions, computes per-account rolling features with SQLite window functions, and splits the results. `experiment.py` fits the models, replays a local review queue, checks an in-memory serialized model round trip, and reports data-quality and monitoring results. The outputs under `validation/` contain the run configuration, per-transaction holdout scores and test log. To reproduce the retained artifacts, use the software versions in `validation/benchmark.json`.

## Design

- **Data and leakage controls.** Each transaction has a unique event time. History windows end before that time. The label and the day it becomes available are excluded from model inputs. Training uses days 0–55, validation days 63–77, and holdout days 85–99. A label becomes available after two to seven days. Training labels mature before validation begins and validation labels mature before holdout begins. The simulation reflects future transactions for a population that can recur. It does not measure new-account generalization.
- **Models.** Standardized logistic regression provides a linear baseline. A histogram gradient-boosted classifier can learn interactions. Choose its leaf budget using validation average precision. Holdout data are used only to report results.
- **Review policy.** Rank the same day's transactions by risk. Break equal scores by transaction ID. Review the highest-scored 16 transactions per day, 5% of 320 arrivals. This is an end-of-day queue replay. It does not model intraday routing or a live human review process.
- **Evaluation.** Report average precision and precision and recall at the same review budget. The 95% percentile interval uses 2,000 paired resamples of holdout days to retain same-day pairing between policies. The 15-day holdout and possible dependence across days limit the statistical interpretation. The interval is descriptive and does not establish causal impact.
- **Monitoring.** Compare shifted-subset scores against validation bins using PSI. Measure reviewed precision from labels available as of the report day. On day 99, 793 of 2,240 shifted-subset labels had matured, including 41 reviewed items. The PSI was 0.139, below the demonstration threshold of 0.2. Delayed labels can bias interim precision, and the threshold is not calibrated for a production system.

## Held-out results

| Metric | Logistic regression | Gradient boosting |
| --- | ---: | ---: |
| Average precision | 0.0650 | 0.0706 |
| Review queue | 240 | 240 |
| Synthetic positives captured | 18 of 128 | 24 of 128 |
| Recall at the 5% review budget | 14.06% | 18.75% |
| Precision at the 5% review budget | 7.50% | 10.00% |

The paired 95% interval for the recall difference runs from −2.24 to +10.37 percentage points and includes zero. The synthetic generator encodes nonlinear relationships and an altered holdout mix. These values establish the behavior of the example under that workload only. An actual rollout would need independent outcome data, a review cost model, and a prospective evaluation.

Average precision and model behavior reference the [scikit-learn metrics documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) and its [histogram gradient boosting guide](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
