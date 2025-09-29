# fpis_playground.py
# A small lab to see "saturation problem" (aka FPIS) and the fixes.
# - Switch datasets (synthetic, circles, iris)
# - Switch model (logreg or 1-hidden-layer MLP)
# - See metrics over epochs + plots (acc, pos_rate, entropy, saturation)
#
# Run:
#   python fpis_playground.py
# Optional quick tweaks: edit CONFIG below.

from dataclasses import dataclass
import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.set_printoptions(precision=4, suppress=True)
np.seterr(over='ignore', invalid='ignore', under='ignore', divide='ignore')

# =========================
# ======== CONFIG =========
# =========================
@dataclass
class Config:
    dataset: str = "circles"   # "synthetic" | "circles" | "iris"
    model: str = "logreg"      # "logreg" | "mlp"
    add_quadratic: bool = True # for logreg: concat X**2 to X
    hidden: int = 64           # for mlp
    n_train: int = 2000        # used only for synthetic
    n_val: int = 1000
    d: int = 32
    feature_scale: float = 10.0   # make saturation worse in fp16
    lr: float = 0.15
    epochs: int = 20
    batch: int = 64
    seed: int = 123
CFG = Config()

# =========================
# ======= DATASETS ========
# =========================
def make_synthetic(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    W_true = rng.normal(0, 1, size=(cfg.d,))
    X = rng.normal(0, cfg.feature_scale, size=(cfg.n_train + cfg.n_val, cfg.d))
    logits = X @ W_true + 0.3 * (X**2 @ (W_true / np.sqrt(cfg.d)))
    y = (logits > 0).astype(np.float32)
    Xt, Xv, yt, yv = X[:cfg.n_train], X[cfg.n_train:], y[:cfg.n_train], y[cfg.n_train:]
    return Xt, Xv, yt, yv

def make_circles(cfg: Config):
    X, y = datasets.make_circles(n_samples=cfg.n_train+cfg.n_val, factor=0.5, noise=0.15, random_state=cfg.seed)
    y = y.astype(np.float32)  # 0/1
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=cfg.n_val/(cfg.n_train+cfg.n_val), random_state=cfg.seed)
    return Xt, Xv, yt, yv

def make_iris(cfg: Config):
    # Binary iris: setosa (0) vs not-setosa (1)
    iris = datasets.load_iris()
    X = iris.data  # (150,4)
    y = (iris.target != 0).astype(np.float32)  # make it binary
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.33, random_state=cfg.seed, stratify=y)
    return Xt, Xv, yt, yv

def get_data(cfg: Config):
    if cfg.dataset == "synthetic":
        return make_synthetic(cfg)
    elif cfg.dataset == "circles":
        return make_circles(cfg)
    elif cfg.dataset == "iris":
        return make_iris(cfg)
    else:
        raise ValueError("Unknown dataset")

def add_quadratic_features(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X, X**2], axis=1)

# =========================
# ======= UTIL MATH =======
# =========================
def sigmoid_stable(x32: np.ndarray) -> np.ndarray:
    x32 = np.clip(x32, -30.0, 30.0)
    return 1.0/(1.0+np.exp(-x32))

def binary_entropy(p: np.ndarray) -> float:
    eps = 1e-9
    p = np.clip(p, eps, 1-eps)
    return float((-p*np.log(p)-(1-p)*np.log(1-p)).mean())

def sat_frac(logits: np.ndarray, thr=12.0) -> float:
    return float((np.abs(logits) >= thr).mean())

# =========================
# ===== LINEAR MODEL ======
# =========================
def train_logreg_stream(
    X, y, dtype, cfg: Config, stable: bool, scale_features: bool
):
    # Returns per-epoch metrics + final (w,b, scaler)
    rs = np.random.RandomState(cfg.seed)
    X_use = X.copy()
    scaler = None
    if scale_features:
        scaler = StandardScaler()
        X_use = scaler.fit_transform(X_use)

    n, d = X_use.shape
    w = rs.normal(0, 0.01, size=(d,)).astype(dtype)
    b = np.array(0, dtype=dtype)

    hist = {"acc": [], "pos_rate": [], "entropy": [], "sat": [], "mean_abs_z": []}

    for ep in range(cfg.epochs):
        perm = rs.permutation(n)
        for i in range(0, n, cfg.batch):
            idx = perm[i:i+cfg.batch]
            xb = X_use[idx].astype(dtype, copy=False)
            yb = y[idx].astype(dtype, copy=False)

            if stable:
                z32 = (xb.astype(np.float32) @ w.astype(np.float32) + np.float32(b))
                p = sigmoid_stable(z32).astype(dtype)
                dz32 = (p.astype(np.float32) - yb.astype(np.float32))
                gw32 = (xb.astype(np.float32).T @ dz32) / len(idx)
                gb32 = dz32.mean()
                w = (w.astype(np.float32) - cfg.lr * gw32).astype(dtype)
                b = (np.float32(b) - cfg.lr * gb32).astype(dtype)
            else:
                z = xb @ w + b
                p = 1.0/(1.0+np.exp(-z))
                dz = (p - yb)
                gw = (xb.T @ dz) / len(idx)
                gb = dz.mean()
                w = w - cfg.lr * gw
                b = b - cfg.lr * gb

        # end minibatches: log epoch metrics on TRAIN set (fast feedback)
        z_eval = (X_use.astype(dtype) @ w.astype(dtype) + b.astype(dtype)).astype(np.float32)
        p_eval = sigmoid_stable(z_eval)
        yhat = (p_eval >= 0.5).astype(np.float32)
        hist["acc"].append(float((yhat == y).mean()))
        hist["pos_rate"].append(float(yhat.mean()))
        hist["entropy"].append(binary_entropy(p_eval))
        hist["sat"].append(sat_frac(z_eval, 12.0))
        hist["mean_abs_z"].append(float(np.abs(z_eval).mean()))

    return (w, b, scaler), hist

def eval_logreg(X, y, model, dtype):
    w, b, scaler = model
    if scaler is not None:
        X = scaler.transform(X)
    z = (X.astype(dtype) @ w.astype(dtype) + b.astype(dtype)).astype(np.float32)
    p = sigmoid_stable(z); yhat = (p >= 0.5).astype(np.float32)
    return {
        "acc": float((yhat == y).mean()),
        "pos_rate": float(yhat.mean()),
        "entropy": binary_entropy(p),
        "sat": sat_frac(z, 12.0),
        "mean_abs_z": float(np.abs(z).mean())
    }

# =========================
# ========  MLP  ==========
# =========================
def relu(x): return np.maximum(x, 0)

def train_mlp_stream(X, y, dtype, cfg: Config, stable=True, scale_features=True):
    rs = np.random.RandomState(cfg.seed)
    X_use = X.copy()
    scaler = None
    if scale_features:
        scaler = StandardScaler()
        X_use = scaler.fit_transform(X_use)

    n, d = X_use.shape
    h = CFG.hidden
    W1 = rs.normal(0, 0.05, size=(d, h)).astype(dtype)
    b1 = np.zeros(h, dtype=dtype)
    W2 = rs.normal(0, 0.05, size=(h, 1)).astype(dtype)
    b2 = np.zeros(1, dtype=dtype)

    hist = {"acc": [], "pos_rate": [], "entropy": [], "sat": [], "mean_abs_z": []}

    for ep in range(cfg.epochs):
        perm = rs.permutation(n)
        for i in range(0, n, cfg.batch):
            idx = perm[i:i+cfg.batch]
            xb = X_use[idx].astype(dtype, copy=False)
            yb = y[idx].reshape(-1,1).astype(dtype, copy=False)

            if stable:
                x32 = xb.astype(np.float32)
                W1_32, b1_32, W2_32, b2_32 = W1.astype(np.float32), b1.astype(np.float32), W2.astype(np.float32), b2.astype(np.float32)
                hpre = x32 @ W1_32 + b1_32
                hact = relu(hpre)
                z = hact @ W2_32 + b2_32
                z = np.clip(z, -30.0, 30.0)
                p = 1.0/(1.0+np.exp(-z))
                dz = (p - yb.astype(np.float32))
                dW2 = (hact.T @ dz)/len(idx); db2 = dz.mean(axis=0)
                dh = dz @ W2_32.T; dh[hpre <= 0] = 0.0
                dW1 = (x32.T @ dh)/len(idx); db1 = dh.mean(axis=0)

                W2 = (W2_32 - cfg.lr*dW2).astype(dtype); b2 = (b2_32 - cfg.lr*db2).astype(dtype)
                W1 = (W1_32 - cfg.lr*dW1).astype(dtype); b1 = (b1_32 - cfg.lr*db1).astype(dtype)
            else:
                # fully low-precision path (will saturate easier)
                hpre = xb @ W1 + b1
                hact = relu(hpre)
                z = hact @ W2 + b2
                p = 1.0/(1.0+np.exp(-z))
                dz = (p - yb)
                dW2 = (hact.T @ dz)/len(idx); db2 = dz.mean(axis=0)
                dh = dz @ W2.T; dh[hpre <= 0] = 0.0
                dW1 = (xb.T @ dh)/len(idx); db1 = dh.mean(axis=0)
                W2 -= cfg.lr*dW2; b2 -= cfg.lr*db2
                W1 -= cfg.lr*dW1; b1 -= cfg.lr*db1

        # epoch log (TRAIN set)
        x32 = X_use.astype(dtype).astype(np.float32)
        hpre = x32 @ W1.astype(np.float32) + b1.astype(np.float32)
        hact = relu(hpre)
        z = hact @ W2.astype(np.float32) + b2.astype(np.float32)
        z = np.clip(z, -30.0, 30.0)
        p = 1.0/(1.0+np.exp(-z))
        yhat = (p >= 0.5).astype(np.float32)
        hist["acc"].append(float((yhat.reshape(-1) == y).mean()))
        hist["pos_rate"].append(float(yhat.mean()))
        hist["entropy"].append(binary_entropy(p.reshape(-1)))
        hist["sat"].append(sat_frac(z.reshape(-1), 12.0))
        hist["mean_abs_z"].append(float(np.abs(z).mean()))

    return (W1, b1, W2, b2, scaler), hist

def eval_mlp(X, y, model, dtype):
    W1, b1, W2, b2, scaler = model
    if scaler is not None:
        X = scaler.transform(X)
    x32 = X.astype(dtype).astype(np.float32)
    hpre = x32 @ W1.astype(np.float32) + b1.astype(np.float32)
    hact = relu(hpre)
    z = hact @ W2.astype(np.float32) + b2.astype(np.float32)
    z = np.clip(z, -30.0, 30.0)
    p = 1.0/(1.0+np.exp(-z))
    yhat = (p >= 0.5).astype(np.float32)
    return {
        "acc": float((yhat.reshape(-1) == y).mean()),
        "pos_rate": float(yhat.mean()),
        "entropy": binary_entropy(p.reshape(-1)),
        "sat": sat_frac(z.reshape(-1), 12.0),
        "mean_abs_z": float(np.abs(z).mean())
    }

# =========================
# ======= RUN/REPORT ======
# =========================
def plot_history(hists, title="Training (train-set metrics per epoch)"):
    plt.figure(figsize=(10,8))
    # hists: list of (label, hist_dict)
    def sub(ax, key, ylabel):
        for label, H in hists:
            ax.plot(H[key], label=label, linewidth=2)
        ax.set_xlabel("epoch"); ax.set_ylabel(ylabel); ax.grid(True, alpha=0.3); ax.legend()

    ax1 = plt.subplot(2,2,1); sub(ax1, "acc", "accuracy")
    ax2 = plt.subplot(2,2,2); sub(ax2, "pos_rate", "pos_rate")
    ax3 = plt.subplot(2,2,3); sub(ax3, "entropy", "entropy")
    ax4 = plt.subplot(2,2,4); sub(ax4, "sat", "sat_frac(|z|>=12)")
    plt.suptitle(title)
    plt.tight_layout(rect=[0,0,1,0.97])
    plt.show()

def main():
    cfg = CFG
    Xtr, Xte, ytr, yte = get_data(cfg)

    # Feature expansion for logreg (makes it nonlinear)
    if cfg.model == "logreg" and cfg.add_quadratic:
        Xtr = add_quadratic_features(Xtr)
        Xte = add_quadratic_features(Xte)

    hists = []
    results = []

    # A) FP16 naive
    if cfg.model == "logreg":
        model_naive, hist_naive = train_logreg_stream(Xtr, ytr, np.float16, cfg, stable=False, scale_features=False)
        res_naive = eval_logreg(Xte, yte, model_naive, np.float16)
    else:
        model_naive, hist_naive = train_mlp_stream(Xtr, ytr, np.float16, cfg, stable=False, scale_features=False)
        res_naive = eval_mlp(Xte, yte, model_naive, np.float16)
    hists.append(("fp16-naive", hist_naive)); results.append(("fp16-naive", res_naive))

    # B) FP32 baseline
    if cfg.model == "logreg":
        model_32, hist_32 = train_logreg_stream(Xtr, ytr, np.float32, cfg, stable=True, scale_features=True)
        res_32 = eval_logreg(Xte, yte, model_32, np.float32)
    else:
        model_32, hist_32 = train_mlp_stream(Xtr, ytr, np.float32, cfg, stable=True, scale_features=True)
        res_32 = eval_mlp(Xte, yte, model_32, np.float32)
    hists.append(("fp32", hist_32)); results.append(("fp32", res_32))

    # C) FP16 mitigated
    if cfg.model == "logreg":
        model_fix, hist_fix = train_logreg_stream(Xtr, ytr, np.float16, cfg, stable=True, scale_features=True)
        res_fix = eval_logreg(Xte, yte, model_fix, np.float16)
    else:
        model_fix, hist_fix = train_mlp_stream(Xtr, ytr, np.float16, cfg, stable=True, scale_features=True)
        res_fix = eval_mlp(Xte, yte, model_fix, np.float16)
    hists.append(("fp16-mitigated", hist_fix)); results.append(("fp16-mitigated", res_fix))

    # Print test results
    def show(tag, M):
        print(f"\n{tag}")
        print("-"*len(tag))
        for k,v in M.items():
            print(f"{k:14s}: {v:.4f}")
    for tag, M in results:
        show(tag, M)

    # Plot training curves on the train set
    plot_history(hists, title=f"{cfg.model} on {cfg.dataset}")

if __name__ == "__main__":
    main()
