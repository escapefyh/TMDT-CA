"""CatBoost/XGBoost training, logit fusion and prior-adjusted RNA scoring."""
import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

SEEDS = {"circ": 20261210, "mi": 20261232, "lnc": 20261255}
ROUNDS = tuple(range(10, 401, 10))


def sigmoid(x):
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))

def fit_temperature(y_va, z_va):
    y_va = np.asarray(y_va, dtype=float)
    z_va = np.asarray(z_va, dtype=float)
    def nll(T):
        p = np.clip(sigmoid(z_va / T), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(y_va * np.log(p) + (1.0 - y_va) * np.log(1.0 - p)))
    res = minimize_scalar(nll, bounds=(0.15, 6.0), method="bounded")
    return float(res.x)

def find_val_balanced_f1_threshold(y_va, s_va):
    y_va = np.asarray(y_va, dtype=int)
    s_va = np.asarray(s_va, dtype=float)
    pos = s_va[y_va == 1]
    neg = s_va[y_va == 0]
    grid = np.linspace(0.05, 0.95, 181)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        tpr = float(np.mean(pos >= t))
        fpr = float(np.mean(neg >= t))
        denom = 1.0 + tpr + fpr
        f1_bal = (2.0 * tpr / denom) if denom > 0 else 0.0
        if f1_bal > best_f1 + 1e-12:
            best_f1 = f1_bal
            best_t = float(t)
    return best_t

def logit_clip(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def make_tree(family, seed, rounds, threads):
    if family == "cb":
        return CatBoostClassifier(
            iterations=rounds, depth=5, learning_rate=0.05, l2_leaf_reg=5,
            rsm=0.85, loss_function="Logloss", random_seed=seed,
            thread_count=threads, verbose=False, allow_writing_files=False,
        )
    return XGBClassifier(
        n_estimators=rounds, max_depth=5, learning_rate=0.04, reg_lambda=8,
        reg_alpha=0.5, min_child_weight=5, colsample_bytree=0.7, subsample=0.8,
        eval_metric="logloss", tree_method="hist", random_state=seed,
        verbosity=0, n_jobs=threads,
    )


class DualTree:
    """Fit a separate instance for each RNA type and outer training split."""

    def fit(self, x, y, seed, threads=4):
        x, y = np.asarray(x), np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("training labels must contain both 0 and 1")
        split = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=seed+777)
        fit, select = next(split.split(x, y))
        self.prior_ = float(y.mean())
        self.models_, self.rounds_ = {}, {}
        for family, offset, stride in (("cb",0,10007), ("xgb",5000,10009)):
            family_seed = seed + offset
            pilot = make_tree(family, family_seed, ROUNDS[-1], threads).fit(x[fit], y[fit])
            end_argument = (lambda n: {"ntree_end": n}) if family == "cb" else (
                lambda n: {"iteration_range": (0, n)})
            predictions = (pilot.predict_proba(x[select], **end_argument(n))[:, 1] for n in ROUNDS)
            best = ROUNDS[int(np.argmax([average_precision_score(y[select], p) for p in predictions]))]
            self.rounds_[family] = best
            self.models_[family] = [
                make_tree(family, family_seed + i*stride, best, threads).fit(x, y)
                for i in range(5)
            ]
        return self

    def fused_logit(self, x):
        logits = [logit_clip(np.mean([m.predict_proba(x)[:, 1] for m in members], axis=0))
                  for members in self.models_.values()]
        return 0.5 * (logits[0] + logits[1])

    def score(self, x):
        shift = np.log(self.prior_ / (1 - self.prior_))
        return sigmoid(self.fused_logit(x) - shift)

    def calibrate(self, x_validation, y_validation):
        if set(np.unique(y_validation)) != {0, 1}:
            raise ValueError("validation labels must contain both 0 and 1")
        self.temperature_ = fit_temperature(y_validation, self.fused_logit(x_validation))
        self.threshold_ = find_val_balanced_f1_threshold(y_validation, self.score(x_validation))
        return self

    def calibrated_probability(self, x):
        return sigmoid(self.fused_logit(x) / self.temperature_)

    def classify(self, x):
        return (self.score(x) >= self.threshold_).astype(int)
