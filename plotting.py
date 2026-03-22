import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

colors = {
    "LogisticRegression": "#4C72B0",
    "RandomForest": "#55A868",
    "GradientBoosting": "#C44E52",
}

def plot_series(X, incident_mask, out_dir):
    fig, axes = plt.subplots(X.shape[1], 1, figsize=(14, 7), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(X[:800, i], lw=0.8, color="#333")
        ax.fill_between(range(800), -6, 6, where=incident_mask[:800], alpha=0.25, color="red", label="incident")
        ax.set_ylabel(f"metric {i}")
        if i == 0:
            ax.legend(loc="upper right")
    axes[-1].set_xlabel("time step")
    fig.suptitle("synthetic series – first 800 steps")
    plt.tight_layout()
    fig.savefig(out_dir / "1_series.png", dpi=130, bbox_inches="tight")
    plt.close()

def plot_class_balance(y_train, y_test, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, y, title in zip(axes, [y_train, y_test], ["train", "test"]):
        counts = np.bincount(y)
        bars = ax.bar(["no incident", "incident"], counts, color=["#4C72B0", "#C44E52"])
        for bar, c in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                    f"{c} ({c/len(y)*100:.0f}%)", ha="center", fontsize=9)
        ax.set_title(title)
    fig.suptitle("class balance")
    plt.tight_layout()
    fig.savefig(out_dir / "2_balance.png", dpi=130, bbox_inches="tight")
    plt.close()

def plot_pr_curves(results, out_dir):
    from sklearn.metrics import precision_recall_curve
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in results:
        prec, rec, _ = precision_recall_curve(r["y_true"], r["y_prob"])
        ax.plot(rec, prec, label=r["name"], color=colors.get(r["name"]), lw=2)
        ax.scatter(r["recall"], r["precision"], s=80, color=colors.get(r["name"]), zorder=5)
    prevalence = results[0]["y_true"].mean()
    ax.axhline(prevalence, ls="--", color="grey", label="random baseline")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("precision-recall curves (dot = chosen threshold)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / "3_pr_curves.png", dpi=130, bbox_inches="tight")
    plt.close()

def plot_model_comparison(results, out_dir):
    metrics = ["precision", "recall", "f1", "false_alarm_rate"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4))
    for ax, m in zip(axes, metrics):
        vals = [r[m] for r in results]
        names = [r["name"] for r in results]
        bars = ax.bar(names, vals, color=[colors.get(n) for n in names])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", fontsize=8)
        ax.set_title(m)
        ax.set_ylim(0, 1.1)
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    fig.suptitle("model comparison")
    plt.tight_layout()
    fig.savefig(out_dir / "4_comparison.png", dpi=130, bbox_inches="tight")
    plt.close()

def plot_timeline(best_result, X_test, out_dir, n_show=600):
    y_prob = best_result["y_prob"]
    tau = best_result["threshold"]
    y_pred = best_result["y_pred"]
    y_true = best_result["y_true"]
    n = min(n_show, len(y_prob))
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    ax0.plot(X_test[:n, 0], lw=0.7, color="#333", label="metric 0")
    ax0.fill_between(range(n), -6, 6, where=y_true[:n].astype(bool), alpha=0.2, color="red", label="incident")
    ax0.set_ylabel("value")
    ax0.legend(fontsize=9)
    ax1.plot(y_prob[:n], lw=1.2, color="#4C72B0", label="P(incident in next H steps)")
    ax1.axhline(tau, ls="--", color="#C44E52", label=f"threshold = {tau:.2f}")
    ax1.fill_between(range(n), 0, 1, where=y_pred[:n].astype(bool), alpha=0.2, color="#C44E52", label="alert fired")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_xlabel("time step (test set)")
    ax1.set_ylabel("probability")
    ax1.legend(fontsize=9)
    fig.suptitle(f"alert timeline – {best_result['name']}")
    plt.tight_layout()
    fig.savefig(out_dir / "5_timeline.png", dpi=130, bbox_inches="tight")
    plt.close()

def plot_calibration(results, out_dir):
    # for each model, bucket the predicted probabilities and check if the
    # actual incident rate in each bucket matches the predicted probability
    # a perfect model follows the diagonal — "when i say 0.8, it happens 80% of the time"
    n_bins = 10
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", label="perfect calibration")
    for r in results:
        y_prob = r["y_prob"]
        y_true = r["y_true"]
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centres = []
        actual_freqs = []
        for i in range(n_bins):
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
            if mask.sum() < 5:
                continue
            bin_centres.append(y_prob[mask].mean())
            actual_freqs.append(y_true[mask].mean())
        ax.plot(bin_centres, actual_freqs, marker="o", label=r["name"],
                color=colors.get(r["name"]), lw=2)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("actual incident rate")
    ax.set_title("calibration plot — does predicted probability match reality?")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(out_dir / "7_calibration.png", dpi=130, bbox_inches="tight")
    plt.close()

def plot_feature_importance(pipeline, W, n_metrics, out_dir):
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return
    # feature vector is: raw(W*n_metrics) + 7 engineered features per metric
    n_raw = W * n_metrics
    n_eng = 7 * n_metrics
    imp = pipeline.named_steps["clf"].feature_importances_
    raw_imp = imp[:n_raw].reshape(W, n_metrics)
    eng_imp = imp[n_raw:].reshape(n_metrics, 7)
    eng_names = ["mean", "std", "max", "trend", "recent_dev", "pct_up", "volatility"]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 4))
    for m in range(n_metrics):
        ax0.plot(raw_imp[:, m], label=f"metric {m}", lw=1.5)
    ax0.set_xlabel("lag (0 = oldest step)")
    ax0.set_ylabel("importance")
    ax0.set_title("raw lag importance")
    ax0.legend()
    x = np.arange(7)
    width = 0.25
    for m in range(n_metrics):
        ax1.bar(x + m * width, eng_imp[m], width, label=f"metric {m}")
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(eng_names, rotation=20, ha="right")
    ax1.set_title("engineered feature importance")
    ax1.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "6_importance.png", dpi=130, bbox_inches="tight")
    plt.close()
