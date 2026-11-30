"""Generate synthetic transactions and construct point-in-time SQL features."""
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd


DAY = 86_400
FEATURES = ["log_amount", "recent_count", "recent_amount", "amount_to_history",
            "remote", "merchant_age_days", "international"]
FEATURE_SQL = """
WITH history AS (
  SELECT txn_id, day, account, time_s, amount, remote, merchant_age_days,
         international, label, label_day,
         COUNT(*) OVER velocity AS recent_count,
         COALESCE(SUM(amount) OVER velocity,0) AS recent_amount,
         AVG(amount) OVER account_history AS prior_mean
  FROM transactions
  WINDOW velocity AS (
      PARTITION BY account ORDER BY time_s RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
  ), account_history AS (
      PARTITION BY account ORDER BY time_s ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
  )
)
SELECT *, CASE WHEN prior_mean > 0 THEN amount / prior_mean ELSE 1.0 END AS amount_to_history
FROM history ORDER BY time_s;
"""


def dataset(seed: int = 712, days: int = 100, per_day: int = 320) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    profiles = rng.lognormal(4.5, .58, 800)
    user_weights = rng.lognormal(0, .7, len(profiles))
    user_weights /= user_weights.sum()
    rows = []
    for day in range(days):
        accounts = rng.choice(len(profiles), size=per_day, p=user_weights)
        times = np.sort(rng.choice(DAY, size=per_day, replace=False)) + day * DAY
        # The shifted regime changes the share of remote traffic and amount scale.
        shifted = day >= 93
        remote = rng.binomial(1, .55 if shifted else .29, size=per_day)
        international = rng.binomial(1, .08 + .14 * remote)
        ages = np.clip(rng.exponential(120, size=per_day).astype(int), 0, 800)
        ratios = rng.lognormal(.28 if shifted else -.05, .83, size=per_day)
        latent = rng.normal(0, .56, size=per_day)
        logit = (-4.7 + .8 * remote + .42 * international + .7 * (ages < 14)
                 + 1.25 * ((ratios > 2.2) & (remote == 1))
                 + .65 * ((ages < 18) & (international == 1)) + latent)
        labels = rng.binomial(1, 1 / (1 + np.exp(-logit)))
        label_days = day + rng.integers(2, 8, size=per_day)
        amounts = np.maximum(.01, np.round(profiles[accounts] * ratios, 2))
        rows.extend((day * per_day + i, day, int(a), int(t), float(amounts[i]),
                     int(remote[i]), int(ages[i]), int(international[i]), int(labels[i]),
                     int(label_days[i])) for i, (a, t) in enumerate(zip(accounts, times, strict=True)))
    return pd.DataFrame(rows, columns=["txn_id", "day", "account", "time_s", "amount", "remote",
                                      "merchant_age_days", "international", "label", "label_day"])


def compute_features(raw: pd.DataFrame) -> pd.DataFrame:
    with closing(sqlite3.connect(":memory:")) as db:
        raw.to_sql("transactions", db, index=False)
        db.execute("CREATE UNIQUE INDEX transaction_time ON transactions (time_s)")
        db.execute("CREATE INDEX account_time ON transactions (account,time_s)")
        result = pd.read_sql_query(FEATURE_SQL, db)
    result["log_amount"] = np.log1p(result["amount"])
    return result


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = frame[(frame.day < 56) & (frame.label_day < 63)]
    validation = frame[frame.day.between(63, 77) & (frame.label_day < 85)]
    holdout = frame[frame.day.between(85, 99)]
    assert train.label_day.max() < validation.day.min()
    assert validation.label_day.max() < holdout.day.min()
    return train, validation, holdout
