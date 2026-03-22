import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from data_gen import make_timeseries, make_windows
from models import get_models
from evaluation import evaluate_model, find_best_threshold
from plotting import (plot_series, plot_class_balance, plot_pr_curves,
                      plot_model_comparison, plot_timeline, plot_feature_importance,
                      plot_calibration)

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

W = 60
H = 20
GAP = W  

X, incident_mask = make_timeseries()
print(f"  {len(X)} steps, {X.shape[1]} metrics, {incident_mask.sum()} incident steps")

plot_series(X, incident_mask, OUTPUT_DIR)

features, labels = make_windows(X, incident_mask, W=W, H=H, stride=5)
print(f"  {len(labels)} windows, {labels.mean()*100:.1f}% positive")

n = len(labels)
train_end = int(n * 0.60)
val_start = train_end + GAP
val_end = int(n * 0.80)
test_start = val_end + GAP

X_train, y_train = features[:train_end], labels[:train_end]
X_val, y_val = features[val_start:val_end], labels[val_start:val_end]
X_test, y_test = features[test_start:], labels[test_start:]
X_metrics_test = X[test_start * 5 + W:]  

print(f"  train={len(y_train)}  val={len(y_val)}  test={len(y_test)}")
print(f"  positive rate — train={y_train.mean()*100:.1f}%  val={y_val.mean()*100:.1f}%  test={y_test.mean()*100:.1f}%")

plot_class_balance(y_train, y_test, OUTPUT_DIR)

models = get_models()
trained = {}
for name, pipeline in models.items():
    print(f"  fitting {name}...")
    pipeline.fit(X_train, y_train)
    trained[name] = pipeline

thresholds = {}
for name, pipeline in trained.items():
    y_prob_val = pipeline.predict_proba(X_val)[:, 1]
    t = find_best_threshold(y_val, y_prob_val)
    thresholds[name] = t
    print(f"  {name}: best threshold = {t:.2f}")

results = []
for name, pipeline in trained.items():
    y_prob_train = pipeline.predict_proba(X_train)[:, 1]
    r_train = evaluate_model(y_train, y_prob_train, name, threshold=thresholds[name])
    y_prob_test = pipeline.predict_proba(X_test)[:, 1]
    r_test = evaluate_model(y_test, y_prob_test, name, threshold=thresholds[name])
    results.append(r_test)
    overfit_gap = r_train["f1"] - r_test["f1"]
    print(f"  {name}: train_f1={r_train['f1']:.3f}  test_f1={r_test['f1']:.3f}  gap={overfit_gap:.3f}  precision={r_test['precision']:.3f}  recall={r_test['recall']:.3f}  false_alarm_rate={r_test['false_alarm_rate']:.3f}  avg_lead_time={r_test['avg_lead_time']:.1f} steps")

rows = [{k: r[k] for k in ["name", "precision", "recall", "f1", "false_alarm_rate", "avg_lead_time", "threshold"]} for r in results]
df = pd.DataFrame(rows).set_index("name").round(4)
print("\n", df.to_string())
df.to_csv(OUTPUT_DIR / "results.csv")

plot_pr_curves(results, OUTPUT_DIR)
plot_model_comparison(results, OUTPUT_DIR)
plot_calibration(results, OUTPUT_DIR)

best = max(results, key=lambda r: r["f1"])

plot_timeline(best, X_metrics_test, OUTPUT_DIR)
plot_feature_importance(trained[best["name"]], W=W, n_metrics=X.shape[1], out_dir=OUTPUT_DIR)

