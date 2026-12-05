"""SimulacraBench class project:

pipeline steps:
  1. transform data      schema + frame  -> integer codes for GIVEN features and PREDICT targets
  2. split          complete respondents -> 80% train / 20% validation
  3. tune_lgb()     using optuna to search LightGBM settings on a few items
  4. fit models     LightGBM, CatBoost, MLP, TabICL each give a probability vector per cell
  5. choose_blend() pick model weights + crowd shrinkage on the validation rows
  6. refit + output refit on all labelled rows, predict blanks, return vectors in grader order
"""
import time
import itertools
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ settings
SEED = 0
VAL_FRAC = 0.2
MAX_CAT = 30                 # GIVEN columns with more options are treated as ordered numbers
TOTAL_BUDGET = 600.0         # seconds; every stage checks the clock
OPTUNA_SECONDS = 60.0
OPTUNA_TRIALS = 15
OPTUNA_ITEMS = 8             # tune on this many PREDICT items, not all of them
MODELS = ["lgb", "cat", "mlp", "tabicl"]   # models that are tried; missing libraries are skipped
EPS = 0.002                  # final floor: mix 0.2% crowd into every vector
DEBUG = False

LGB_DEFAULT = dict(learning_rate=0.05, num_leaves=16, min_child_samples=40, reg_lambda=5.0)


def log(*a):
    if DEBUG:
        print(*a, flush=True)

class Prep:
    """Everything derived from (frame, schema)"""

    def __init__(self, frame, schema):
        items = schema["items"]
        gated = schema["gated_value"]

        #need to seperate data to masked questions and non masked
        def options(name):
            vals = list(items[name]["values"])
            if items[name].get("gate"):
                vals.append(gated)          # "never asked" is a real, scored answer
            return vals
        
        self.given = [k for k, v in items.items() if v["class"] == "GIVEN"]
        self.targets = [k for k, v in items.items() if v["class"] == "PREDICT"]
        self.n = len(frame)
        self.opts = {t: options(t) for t in self.targets}
        self.K = {t: len(self.opts[t]) for t in self.targets}

        # features: category dtype for small columns, numeric codes for big ones (LightGBM)
        self.X = pd.DataFrame(index=range(self.n))
        # strings for CatBoost, float array with NaN for TabICL, one-hot for the MLP
        self.Xcb = pd.DataFrame(index=range(self.n))
        num_cols, oh_parts = [], []
        for c in self.given:
            o = options(c)
            cat = pd.Categorical(frame[c].to_numpy(), categories=o)
            codes = cat.codes.astype(int)                       # -1 = missing
            num = np.where(codes >= 0, codes, np.nan)
            self.X[c] = cat if len(o) <= MAX_CAT else num
            self.Xcb[c] = np.where(codes >= 0, codes, len(o)).astype(str)
            num_cols.append(num)
            oh = np.zeros((self.n, len(o) + 1), np.float32)
            oh[np.arange(self.n), np.where(codes >= 0, codes, len(o))] = 1.0
            oh_parts.append(oh)
        self.Xnum = np.column_stack(num_cols).astype(np.float32)
        self.Xoh = np.hstack(oh_parts)

        # targets: option index, or -1 where blank
        self.Y = {t: pd.Categorical(frame[t].to_numpy(), categories=self.opts[t]).codes.astype(int)
                  for t in self.targets}
        self.Ymat = np.column_stack([self.Y[t] for t in self.targets])

        complete = (self.Ymat >= 0).all(axis=1)
        self.comp_pos = np.flatnonzero(complete)
        rng = np.random.default_rng(SEED)
        rng.shuffle(self.comp_pos)
        n_val = int(len(self.comp_pos) * VAL_FRAC)
        self.va_pos, self.tr_pos = self.comp_pos[:n_val], self.comp_pos[n_val:]

    def marginal(self, t, rows):
        y = self.Y[t][rows]
        c = np.bincount(y[y >= 0], minlength=self.K[t]) + 1.0   # +1 = Laplace smoothing
        return c / c.sum()


# 2. per-item models
def place(p, classes, K):
    """Models only know classes seen in training; put their columns into a K-wide array."""
    out = np.zeros((p.shape[0], K))
    out[:, np.asarray(classes, dtype=int)] = p
    return out


def fit_lgb(P, fit_pos, y, pred_pos, K, params, ev=None, n_est=300):
    import lightgbm as lgb
    kw = {}
    if ev is not None:
        kw = dict(eval_set=[(P.X.iloc[ev[0]], ev[1])],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
    m = lgb.LGBMClassifier(n_estimators=n_est, verbose=-1, random_state=SEED, **params)
    m.fit(P.X.iloc[fit_pos], y, **kw)
    return place(m.predict_proba(P.X.iloc[pred_pos]), m.classes_, K), (m.best_iteration_ or n_est)



def fit_cat(P, fit_pos, y, pred_pos, K, n_est=200):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(loss_function="MultiClass", iterations=n_est, depth=4,
                           learning_rate=0.1, l2_leaf_reg=5.0, random_seed=SEED,
                           verbose=0, allow_writing_files=False)
    m.fit(P.Xcb.iloc[fit_pos], y, cat_features=list(P.Xcb.columns))
    return place(m.predict_proba(P.Xcb.iloc[pred_pos]), m.classes_, K)




_TABICL = {}


def fit_tabicl(P, fit_pos, y, pred_pos, K, max_context=4000):
    """TabICL is pretrained: .fit() just stores the context rows, .predict_proba() reads them.
    NOTE: untested here; the constructor arguments depend on the installed tabicl version."""
    from tabicl import TabICLClassifier
    if "clf" not in _TABICL:
        _TABICL["clf"] = TabICLClassifier(random_state=SEED)
    clf = _TABICL["clf"]
    fit_pos = fit_pos[:max_context]
    y = y[:max_context]
    clf.fit(P.Xnum[fit_pos], y)
    return place(clf.predict_proba(P.Xnum[pred_pos]), clf.classes_, K)
