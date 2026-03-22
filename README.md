# Predictive alerting for cloud metrics

## The problem setup

I turned this into a sliding window classification problem. For every position in the time series, I take the last W=60 steps as features and ask: will there be an incident in the next H=20 steps? If yes, label is 1. If not, label is 0.

W needs to be long enough to capture the ramp-up signal that happens before incidents, and H needs to be long enough that an alert is actually useful but not so long that everything looks like a potential incident.

---

## Features

The obvious thing to do is just flatten the window into a vector and hand it to a model. I did that, but I also added 7 extra features per metric: mean, std, max, overall trend (last value minus first), recent deviation (how much the last value differs from the recent average), fraction of steps that went up, and volatility (std of the step-by-step differences).

The most useful one is probably recent deviation. A metric sitting at 3.0 for a long time is fine. A metric that was at 0.5 an hour ago and is now at 3.0 is not fine. The raw window values contain this information but the model has to work hard to find it — giving it explicitly as a feature makes things easier.

I tried adding features like "time since last spike" but it didn't help much, probably because the synthetic data doesn't have the kind of temporal clustering that would make it useful.

---

## Why these three models

If the features are good, a linear model should do reasonably well, and if the fancy models don't beat it by much it means the features are doing most of the work — which is actually a good sign.

Random Forest and Gradient Boosting are there to capture non-linear interactions between features. In theory GBT should be the best because it builds trees sequentially and corrects its own mistakes. In practice, once I added the engineered features, LR ended up winning.
---

## Asymmetric cost

By default sklearn treats a missed incident and a false alarm as equally bad. That's not realistic. Missing an incident means something actually breaks. A false alarm means an engineer checks something that didn't need checking.

So I set class_weight={0: 1, 1: 5} — missing an incident costs 5x more. This pushes all the models to be more aggressive about catching incidents, which moves their optimal thresholds around quite a bit (LR ended up at 0.65, GBT at 0.20). The 5x is a starting point; in a real system you'd tune this based on how bad downtime actually is for your team.

---

## Train / val / test split

I split 60/20/20 in time order — no shuffling, ever. Shuffling would leak future windows into training which would make the results look great but mean nothing.

There's also a gap of W=60 steps between each split. Without the gap, the last training window and the first validation window would share 59 out of 60 steps, which is almost the same thing as leakage.

Windows use stride=5 instead of stride=1 for similar reasons — stride=1 means consecutive windows are nearly identical, which inflates the effective dataset size without actually adding information.

The threshold is tuned on the validation set by trying values from 0.1 to 0.9. 

---

## Calibration

 A model can have decent precision and recall at its chosen threshold but still give meaningless probabilities everywhere else. Calibration checks whether "when the model says 0.8, does an incident actually happen ~80% of the time?"

If the probabilities are calibrated you can use them to set different alert levels — page someone immediately at 0.9, just log it at 0.5. If they're not, the only thing you can trust is the threshold, and everything else is noise.

---

## Results

| model | precision | recall | f1 | false alarm rate | avg lead time | threshold |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.928 | 0.857 | 0.891 | 0.072 | 11.0 steps | 0.65 |
| RandomForest | 0.863 | 0.838 | 0.850 | 0.137 | 19.9 steps | 0.35 |
| GradientBoosting | 0.858 | 0.867 | 0.863 | 0.142 | 12.9 steps | 0.20 |

LogisticRegression wins on F1 and by a big margin on false alarm rate (7.2% vs ~14% for the others). Its overfitting gap is also 0.028 vs ~0.13 for RF and GBT, which means it actually generalises instead of memorising the training windows.

The interesting tradeoff is with RandomForest: it gives almost 20 steps of lead time on average, nearly double LR's 11 steps, but fires twice as many false alarms. Whether that tradeoff is worth it depends entirely on you.

GBT has the best recall (0.867) which makes sense — the asymmetric cost pushes it to catch more incidents, and it responds to that more aggressively than LR does. But it also has the most false alarms as a result.

---

## What doesn't work well and why

The synthetic data is too clean. Every incident has the same shape, the same ramp-up, the same duration. Real metrics are messier.

The model is also static. It's trained once and that's it. In production, traffic patterns change, new services get added, infrastructure gets upgraded. At some point the model just goes stale and you wouldn't know unless you re watching for it.

The 5x cost ratio is honestly a guess. It would need to be set based on actual numbers.
