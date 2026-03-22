import numpy as np

def find_best_threshold(y_true, y_prob):
    best_t, best_f1 = 0.5, 0
    for t in np.arange(0.1, 0.9, 0.05):
        y_pred = (y_prob >= t).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        p = tp / (tp + fp + 1e-9)
        r = tp / (tp + fn + 1e-9)
        f1 = 2 * p * r / (p + r + 1e-9)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t

def evaluate_model(y_true, y_prob, name, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    false_alarm_rate = fp / (tp + fp + 1e-9)
    lead_times = compute_lead_times(y_true, y_pred)
    avg_lead_time = np.mean(lead_times) if lead_times else 0
    return {
        "name": name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarm_rate": false_alarm_rate,
        "avg_lead_time": avg_lead_time,
        "threshold": threshold,
        "lead_times": lead_times,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "y_true": y_true,
    }

def compute_lead_times(y_true, y_pred):
    lead_times = []
    i = 0
    while i < len(y_true):
        if y_true[i] == 1:
            incident_start = i
            j = incident_start - 1
            while j >= 0 and y_true[j] == 0:
                if y_pred[j] == 1:
                    lead_times.append(incident_start - j)
                    break
                j -= 1
            while i < len(y_true) and y_true[i] == 1:
                i += 1
        else:
            i += 1
    return lead_times
