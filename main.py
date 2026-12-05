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



# 3. multi-task MLP
def fit_mlp(P, tr_rows, pred_rows, epochs=25):
    """One network, one shared hidden trunk, one output head per PREDICT item."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ts = P.targets
    Kmax = max(P.K.values())
    valid = torch.tensor([[k < P.K[t] for k in range(Kmax)] for t in ts], device=dev)
    X = torch.tensor(P.Xoh, device=dev)
    Y = torch.tensor(P.Ymat, device=dev)

    trunk = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.25),
                          nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.25)).to(dev)
    head = nn.Linear(256, len(ts) * Kmax).to(dev)
    opt = torch.optim.AdamW(list(trunk.parameters()) + list(head.parameters()),
                            lr=1e-3, weight_decay=1e-2)

    def logits(x):
        z = head(trunk(x)).view(len(x), len(ts), Kmax)
        return z.masked_fill(~valid, -1e9)           # options that do not exist get ~0 prob

    tr = torch.tensor(tr_rows, device=dev)
    for _ in range(epochs):
        trunk.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            loss = F.cross_entropy(logits(X[b]).reshape(-1, Kmax), Y[b].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    trunk.eval()
    with torch.no_grad():
        out = F.softmax(logits(X[torch.tensor(pred_rows, device=dev)]), dim=-1).cpu().numpy()
    return out                                        # (rows, items, Kmax)


#  4. Optuna
def tune_lgb(P, deadline):
    """Search LightGBM settings by validation log loss on a handful of items."""
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except Exception:
        return dict(LGB_DEFAULT)
    rng = np.random.default_rng(SEED)
    pool = [t for t in P.targets if len(np.unique(P.Y[t][P.tr_pos])) > 1]
    items = list(rng.choice(pool, size=min(OPTUNA_ITEMS, len(pool)), replace=False)) if pool else []
    if not items:
        return dict(LGB_DEFAULT)

    def objective(trial):
        params = dict(
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            num_leaves=trial.suggest_int("num_leaves", 4, 48, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 150, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 30.0, log=True),
        )
        total = 0.0
        for t in items:
            y_tr, y_va = P.Y[t][P.tr_pos], P.Y[t][P.va_pos]
            keep = np.isin(y_va, np.unique(y_tr))
            p, _ = fit_lgb(P, P.tr_pos, y_tr, P.va_pos, P.K[t], params,
                           ev=(P.va_pos[keep], y_va[keep]) if keep.any() else None)
            total += -np.log(np.clip(p[np.arange(len(y_va)), y_va], 1e-6, 1)).mean()
        return total / len(items)

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=OPTUNA_TRIALS, timeout=max(1.0, deadline - time.time()))
    log("optuna best:", study.best_params, "loss", study.best_value)
    return {**LGB_DEFAULT, **study.best_params}



# 5. blending
def choose_blend(P, val):
    """val[model][t] = validation probabilities. Pick one weight per model and one crowd
    shrink W for the whole instrument, by log score on the 20% validation respondents."""
    names = list(val)
    marg = {t: P.marginal(t, P.tr_pos) for t in P.targets}
    yv = {t: P.Y[t][P.va_pos] for t in P.targets}

    def score(w, W):
        total, cells = 0.0, 0
        for t in P.targets:
            mix = sum(w[i] * val[m][t] for i, m in enumerate(names))
            q = W * mix + (1 - W) * marg[t]
            total += np.log(np.clip(q[np.arange(len(yv[t])), yv[t]], 1e-9, 1)).sum()
            cells += len(yv[t])
        return total / max(cells, 1)

    steps = np.arange(0, 1.01, 0.25)
    best = (-np.inf, None, 0.0)
    for w in itertools.product(steps, repeat=len(names)):
        if abs(sum(w) - 1.0) > 1e-9:
            continue
        for W in np.arange(0.0, 1.0, 0.05):
            s = score(w, W)
            if s > best[0]:
                best = (s, dict(zip(names, w)), W)
    base = score([1.0 / len(names)] * len(names), 0.0)       # W=0 -> pure crowd
    log("blend:", best[1], "W =", round(best[2], 2), "val score", round(best[0], 4),
        "| crowd-only", round(base, 4))
    return best[1], best[2]


# 6. scoring format
def predict(frame, schema, models=None, fitters=None):
    t0 = time.time()
    deadline = t0 + TOTAL_BUDGET
    P = Prep(frame, schema)
    want = models or MODELS
    fit = {"lgb": None, "cat": fit_cat, "tabicl": fit_tabicl}
    if fitters:
        fit.update(fitters)

    if len(P.va_pos) < 50:                       # too little data to validate anything
        out = {t: np.tile(P.marginal(t, P.comp_pos), (P.n, 1)) for t in P.targets}
        return assemble(P, frame, {t: out[t] for t in P.targets})

    lgb_params = tune_lgb(P, t0 + OPTUNA_SECONDS) if "lgb" in want else None

    # fiting on 80%, predict the 20% ----
    val, best_iter, active = {}, {}, []
    mlp_val = None
    for m in want:
        try:
            if m == "mlp":
                mlp_val = fit_mlp(P, P.tr_pos, P.va_pos)
                val[m] = {t: mlp_val[:, j, :P.K[t]] for j, t in enumerate(P.targets)}
            else:
                val[m] = {}
                for t in P.targets:
                    K = P.K[t]
                    y_tr, y_va = P.Y[t][P.tr_pos], P.Y[t][P.va_pos]
                    if len(np.unique(y_tr)) < 2 or time.time() > t0 + 0.55 * TOTAL_BUDGET:
                        val[m][t] = np.tile(P.marginal(t, P.tr_pos), (len(y_va), 1))
                        continue
                    if m == "lgb":
                        keep = np.isin(y_va, np.unique(y_tr))
                        p, bi = fit_lgb(P, P.tr_pos, y_tr, P.va_pos, K, lgb_params,
                                        ev=(P.va_pos[keep], y_va[keep]) if keep.any() else None)
                        best_iter[t] = bi
                    elif m == "tabicl" and "tabicl" not in (fitters or {}):
                        p = fit["tabicl"](P, P.tr_pos, y_tr, P.va_pos, K)
                    else:
                        p = fit[m](P, P.tr_pos, y_tr, P.va_pos, K)
                    val[m][t] = p
            active.append(m)
            log(m, "validation done at", round(time.time() - t0), "s")
        except Exception as e:              # a missing library or a crash only drops that model
            log("SKIPPED", m, "->", repr(e)[:150])
            val.pop(m, None)

    weights, W = choose_blend(P, {m: val[m] for m in active}) if active else ({}, 0.0)

    # ---- final fit on all labelled rows, predict every blank ----
    mlp_all = None
    if weights.get("mlp", 0) > 0:
        mlp_all = fit_mlp(P, P.comp_pos, np.arange(P.n))
    probs = {}
    for j, t in enumerate(P.targets):
        K = P.K[t]
        held = np.flatnonzero(P.Y[t] < 0)
        fit_pos = np.flatnonzero(P.Y[t] >= 0)
        y = P.Y[t][fit_pos]
        marg = P.marginal(t, fit_pos)
        mix = np.zeros((len(held), K))
        if len(held) and len(np.unique(y)) > 1 and time.time() < deadline:
            for m, w in weights.items():
                if w == 0:
                    continue
                if m == "mlp":
                    p = mlp_all[held, j, :K]
                elif m == "lgb":
                    p, _ = fit_lgb(P, fit_pos, y, held, K, lgb_params,
                                   n_est=max(20, int(best_iter.get(t, 150) * 1.2)))
                elif m == "tabicl" and "tabicl" not in (fitters or {}):
                    p = fit["tabicl"](P, fit_pos, y, held, K)
                else:
                    p = fit[m](P, fit_pos, y, held, K)
                mix += w * p
            q = W * mix + (1 - W) * marg
        else:
            q = np.tile(marg, (len(held), 1))
        q = (1 - EPS) * q + EPS * marg
        probs[t] = dict(zip(held.tolist(), q / q.sum(axis=1, keepdims=True)))
    return assemble(P, frame, probs)


def assemble(P, probs):
    """Grader order: rows top to bottom, within a row the PREDICT items in schema order."""
    out = []
    for r in range(P.n):
        for t in P.targets:
            if P.Y[t][r] < 0:
                out.append([float(x) for x in probs[t][r]])
    return out
