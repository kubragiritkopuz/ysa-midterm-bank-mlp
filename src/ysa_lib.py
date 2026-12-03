"""YSA Midterm – ortak ön işleme, MLP ve eğitim kodu (02 ve 03 notebook'larında kullanılır)."""
import copy, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score, precision_score,
                             recall_score, f1_score, balanced_accuracy_score, confusion_matrix)

NUM_COLS  = ["age", "campaign", "pdays", "previous", "emp.var.rate",
             "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
CAT_COLS  = ["job", "marital", "education", "default", "housing", "loan",
             "contact", "month", "day_of_week", "poutcome"]
FEATURES  = NUM_COLS + CAT_COLS
CLIP_COLS = ["age", "campaign"]
OTHER_NUM = [c for c in NUM_COLS if c not in CLIP_COLS]
MAX_EPOCHS, ES_PATIENCE, ES_FRAC = 150, 15, 0.15

def add_pdays_features(X):
    X = X.copy()
    X["pdays_known"] = (X["pdays"] != 999).astype(int)
    X["pdays"] = X["pdays"].replace(999, -1)
    return X

class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0); self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

def build_preprocessor(scaler="standard", clip=False):
    clip_steps = [("imp", SimpleImputer(strategy="median"))]
    if clip:
        clip_steps.append(("clip", QuantileClipper(0.01, 0.99)))
    clip_steps.append(("scale", SCALERS[scaler]()))
    ct = ColumnTransformer([
        ("num_clip", Pipeline(clip_steps), CLIP_COLS),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", SCALERS[scaler]())]), OTHER_NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
        ("flag", "passthrough", ["pdays_known"]),
    ])
    return Pipeline([("pdays", FunctionTransformer(add_pdays_features)), ("ct", ct)])

class MLP(nn.Module):
    def __init__(self, n_in, hidden=(32,), activation="relu", dropout=0.0):
        super().__init__()
        act = {"relu": nn.ReLU, "tanh": nn.Tanh}[activation]
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), act()]
            if dropout > 0: layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(-1)

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def make_optimizer(name, params, lr, wd):
    if name == "adamw": return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adam":  return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "sgd":   return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(name)

def train_mlp(X_raw, y, cfg, seed, es_seed=None):
    """seed: ağırlık başlangıcı + batch sırası; es_seed: %85/%15 early-stop bölünmesi (None → seed)."""
    es_seed = seed if es_seed is None else es_seed
    t0 = time.time()
    X_fit, X_es, y_fit, y_es = train_test_split(X_raw, y, test_size=ES_FRAC, stratify=y, random_state=es_seed)
    pre = build_preprocessor(cfg["scaler"], cfg["clip"]).fit(X_fit)
    Xf = torch.tensor(pre.transform(X_fit), dtype=torch.float32)
    Xe = torch.tensor(pre.transform(X_es),  dtype=torch.float32)
    yf = torch.tensor(y_fit, dtype=torch.float32); ye = torch.tensor(y_es, dtype=torch.float32)
    torch.manual_seed(seed)
    model = MLP(Xf.shape[1], tuple(cfg["hidden"]), cfg["activation"], cfg["dropout"])
    opt = make_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"], cfg["weight_decay"])
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5, min_lr=1e-5) if cfg["scheduler"] else None
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(Xf, yf), batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best_loss, best_state, best_ep, wait, hist, warn = np.inf, None, 0, 0, [], ""
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); total = 0.0
        for xb, yb in loader:
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xe), ye).item()
        if not np.isfinite(val_loss):
            warn = f"NaN/inf kayıp (epoch {ep})"; break
        hist.append({"epoch": ep, "train_loss": total / len(Xf), "val_loss": val_loss, "lr": opt.param_groups[0]["lr"]})
        if sched: sched.step(val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss, best_ep, wait = val_loss, ep, 0; best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= ES_PATIENCE: break
    model.load_state_dict(best_state)
    if ep == MAX_EPOCHS and wait < ES_PATIENCE:
        warn = warn or "150 epoch sınırına ulaşıldı (early stop tetiklenmedi)"
    info = {"best_epoch": best_ep, "stopped_epoch": ep, "best_val_loss": best_loss,
            "train_time_s": round(time.time() - t0, 2), "n_params": count_params(model),
            "n_inputs": Xf.shape[1], "warning": warn}
    return model, pre, pd.DataFrame(hist), info

def predict_proba(model, pre, X_raw):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(pre.transform(X_raw), dtype=torch.float32))).numpy()

def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"AP": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p),
            "Accuracy": accuracy_score(y, yhat), "Precision": precision_score(y, yhat, zero_division=0),
            "Sensitivity": recall_score(y, yhat, zero_division=0), "Specificity": tn / (tn + fp),
            "F1": f1_score(y, yhat, zero_division=0), "Balanced_Accuracy": balanced_accuracy_score(y, yhat),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}
