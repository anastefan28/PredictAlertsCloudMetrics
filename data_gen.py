import numpy as np

def make_timeseries(n_steps=12000, n_metrics=3, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float32)
    seasonality = np.sin(2 * np.pi * t / 200).astype(np.float32)
    X = np.stack([
        seasonality + rng.normal(0, 0.15, n_steps).astype(np.float32)
        for _ in range(n_metrics)
    ], axis=1)
    incident_mask = np.zeros(n_steps, dtype=bool)
    n_incidents = int(n_steps * 0.008)
    centres = rng.choice(np.arange(30, n_steps - 30), size=n_incidents, replace=False)
    for c in centres:
        ramp_start = max(0, c - 20)
        ramp = np.linspace(0, 1.5, c - ramp_start).astype(np.float32)
        X[ramp_start:c, 0] += ramp
        spike_end = min(n_steps, c + 15)
        amplitude = rng.uniform(2.0, 4.0)
        for m in range(n_metrics):
            X[c:spike_end, m] += amplitude * rng.uniform(0.6, 1.0)
        incident_mask[c:spike_end] = True
    return X, incident_mask

def make_features(window):
    raw = window.flatten()
    features = [raw]
    for m in range(window.shape[1]):
        col = window[:, m]
        features.append([
            col.mean(),
            col.std(),
            col.max(),
            col[-1] - col[0],          
            col[-1] - col[-10:].mean(), 
            (np.diff(col) > 0).mean(),   
            np.diff(col).std(),         
        ])
    return np.concatenate(features).astype(np.float32)

def make_windows(X, incident_mask, W=60, H=20, stride=5):
    features = []
    labels = []
    n_steps = len(X)
    for i in range(0, n_steps - W - H + 1, stride):
        window = X[i : i + W]
        feat = make_features(window)
        label = int(incident_mask[i + W : i + W + H].any())
        features.append(feat)
        labels.append(label)
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int32)
