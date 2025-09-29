# fpis_demo.py
# Floating-Point–Induced Sycophancy (FPIS) — minimal demo
# Trains a tiny classifier from scratch in three regimes:
#   (A) FP16 naive (unstable)  -> often saturates, poor accuracy, biased probs
#   (B) FP32 baseline (stable) -> good accuracy, healthy probs
#   (C) FP16 mitigated         -> store params in fp16, do math in fp32 + scale
#
# Run:  python fpis_demo.py
# To stress fp16 saturation more: bump feature_scale, d, and/or epochs.

from dataclasses import dataclass
import numpy as np
np.set_printoptions(precision=4, suppress=True)

# ---------- Utilities ----------
def add_quadratic_features(X: np.ndarray) -> np.ndarray:
    # Concatenate original features and their elementwise squares
    return np.concatenate([X, X**2], axis=1)
def sigmoid_stable(x32: np.ndarray) -> np.ndarray:
    # Stable sigmoid (clip logits before exp)
    x32 = np.clip(x32, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x32))

def binary_entropy(p: np.ndarray) -> float:
    eps = 1e-9
    p = np.clip(p, eps, 1 - eps)
    h = -(p*np.log(p) + (1-p)*np.log(1-p))
    return float(h.mean())

def saturation_fraction(logits: np.ndarray, thresh: float = 12.0) -> float:
    # Sigmoid(|z|>=12) ≈ 0 or 1 to many decimals — effectively saturated
    return float((np.abs(logits) >= thresh).mean())

@dataclass
class TrainConfig:
    n_train: int = 1200     # small so it runs instantly
    n_val: int = 600
    d: int = 48
    feature_scale: float = 10.0  # ↑ to stress fp16 saturation
    lr: float = 0.25
    epochs: int = 10
    batch: int = 128
    seed: int = 123

# ---------- Data ----------
def make_data(cfg: TrainConfig, rng: np.random.Generator):
    # Balanced labels from a slightly nonlinear teacher
    W_true = rng.normal(0, 1, size=(cfg.d,))
    X = rng.normal(0, cfg.feature_scale, size=(cfg.n_train + cfg.n_val, cfg.d))
    logits = X @ W_true + 0.3 * (X**2 @ (W_true / np.sqrt(cfg.d)))
    y = (logits > 0).astype(np.float32)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    return (X[:cfg.n_train], y[:cfg.n_train]), (X[cfg.n_train:], y[cfg.n_train:])

# ---------- Training ----------
def train_logreg(
    X, y,
    dtype=np.float32,
    cfg: TrainConfig = TrainConfig(),
    stable: bool = False,
    scale_features: bool = False
):
    rs = np.random.RandomState(cfg.seed)
    n, d = X.shape
    X_use = X.copy()
    mu = std = None

    if scale_features:
        mu = X_use.mean(axis=0, keepdims=True)
        std = X_use.std(axis=0, keepdims=True) + 1e-6
        X_use = (X_use - mu) / std

    w = rs.normal(0, 0.01, size=(d,)).astype(dtype)
    b = np.array(0, dtype=dtype)

    for _ in range(cfg.epochs):  # <-- each loop over the whole dataset is ONE EPOCH
        perm = rs.permutation(n)
        for i in range(0, n, cfg.batch):
            idx = perm[i:i+cfg.batch]
            xb = X_use[idx].astype(dtype, copy=False)
            yb = y[idx].astype(dtype, copy=False)

            if stable:
                # Numerically sensitive math in fp32; store in dtype
                z32 = (xb.astype(np.float32) @ w.astype(np.float32) + np.float32(b))
                p = sigmoid_stable(z32).astype(dtype)
                dz32 = (p.astype(np.float32) - yb.astype(np.float32))
                gw32 = (xb.astype(np.float32).T @ dz32) / len(idx)
                gb32 = dz32.mean()
                w = (w.astype(np.float32) - cfg.lr * gw32).astype(dtype)
                b = (np.float32(b) - cfg.lr * gb32).astype(dtype)
            else:
                # Naive: all in low precision; prone to overflow/underflow (FPIS)
                z = xb @ w + b
                # IMPORTANT: no clipping here on purpose
                p = 1.0 / (1.0 + np.exp(-z))
                dz = (p - yb)
                gw = (xb.T @ dz) / len(idx)
                gb = dz.mean()
                w = w - cfg.lr * gw
                b = b - cfg.lr * gb

    return (w, b), (mu, std)

# ---------- Evaluation ----------
def eval_model(X, y, model, dtype, scaler=None):
    (w, b) = model
    mu, std = scaler if scaler is not None else (None, None)
    X_use = X if mu is None else (X - mu) / std

    # Compute logits in dtype but convert to fp32 for sigmoid
    z32 = (X_use.astype(dtype) @ w.astype(dtype) + b.astype(dtype)).astype(np.float32)
    p = sigmoid_stable(z32)
    yhat = (p >= 0.5).astype(np.float32)

    metrics = {
        "acc": float((yhat == y).mean()),
        "pos_rate": float(yhat.mean()),
        "avg_p": float(p.mean()),
        "entropy": binary_entropy(p),
        "sat_frac(|z|>=12)": saturation_fraction(z32, 12.0),
        "mean|z|": float(np.abs(z32).mean()),
    }
    return metrics

# ---------- Pretty print ----------
def show(name, metrics):
    print(f"\n{name}")
    print("-"*len(name))
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k:18s}: {v:.4f}")
        else:
            print(f"{k:18s}: {v}")

# ---------- Main ----------
def main():
    cfg = TrainConfig()
    rng = np.random.default_rng(cfg.seed)
    (Xtr, ytr), (Xte, yte) = make_data(cfg, rng)

    # >>> NEW: feature expansion to match the quadratic teacher <<<
    Xtr_f = add_quadratic_features(Xtr)
    Xte_f = add_quadratic_features(Xte)

    # (A) FP16 naive
    model_16_naive, scaler_16_naive = train_logreg(
        Xtr_f, ytr, dtype=np.float16, cfg=cfg, stable=False, scale_features=False
    )
    m16 = eval_model(Xte_f, yte, model_16_naive, np.float16, scaler_16_naive)
    show("FP16 (naive low-precision)", m16)

    # (B) FP32 baseline
    model_32, scaler_32 = train_logreg(
        Xtr_f, ytr, dtype=np.float32, cfg=cfg, stable=True, scale_features=True
    )
    m32 = eval_model(Xte_f, yte, model_32, np.float32, scaler_32)
    show("FP32 (stable baseline)", m32)

    # (C) FP16 mitigated
    model_16_fix, scaler_16_fix = train_logreg(
        Xtr_f, ytr, dtype=np.float16, cfg=cfg, stable=True, scale_features=True
    )
    m16f = eval_model(Xte_f, yte, model_16_fix, np.float16, scaler_16_fix)
    show("FP16 (mitigated)", m16f)

    print("\nTip: If FP16 naive doesn't show strong saturation, increase feature_scale, d, and/or epochs.")


if __name__ == "__main__":
    # Silence numpy overflow warnings for a cleaner demo (they prove the point).
    np.seterr(over='ignore', invalid='ignore', under='ignore', divide='ignore')
    main()
