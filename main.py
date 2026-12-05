import json
import numpy as np
import pandas as pd
import lightgbm as lgb

d = "_sandbox/unicef"
schema = json.load(open(f"{d}/schema.json", encoding="utf-8"))
frame = pd.read_parquet(f"{d}/respondents.parquet")
items = schema["items"]
given   = [k for k, v in items.items() if v["class"] == "GIVEN"]
targets = [k for k, v in items.items() if v["class"] == "PREDICT"]

def options(name):
    vals = list(items[name]["values"])
    if items[name].get("gate"):
        vals.append(schema["gated_value"])
    return vals

rng = np.random.default_rng(0)
idx = rng.permutation(len(frame))
cut = int(0.8 * len(frame))
tr, va = idx[:cut], idx[cut:]

# features: each GIVEN column as an unordered category
X = pd.DataFrame(index=frame.index)
for c in given:
    X[c] = pd.Categorical(frame[c], categories=options(c))

t = targets[0]                       # try the first item; change the index to try others
o = options(t)
K = len(o)
y = pd.Categorical(frame[t], categories=o).codes.astype(int)
y_tr, y_va = y[tr], y[va]

# the crowd's score on this item
counts = np.bincount(y_tr, minlength=K) + 1.0
crowd = counts / counts.sum()
crowd_ll = np.log(crowd[y_va]).mean()

# LightGBM
model = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=16,
                           min_child_samples=40, reg_lambda=5.0,
                           verbose=-1, random_state=0)
keep = np.isin(y_va, np.unique(y_tr))     # early stopping can only use classes seen in training
model.fit(X.iloc[tr], y_tr,
          eval_set=[(X.iloc[va][keep], y_va[keep])],
          callbacks=[lgb.early_stopping(30, verbose=False)])

p = np.zeros((len(va), K))
p[:, model.classes_] = model.predict_proba(X.iloc[va])   # put columns in the right option slots
lgb_ll = np.log(np.clip(p[np.arange(len(va)), y_va], 1e-9, 1)).mean()

print("item:", t)
print("crowd    mean log score:", round(crowd_ll, 4))
print("lightgbm mean log score:", round(lgb_ll, 4))
print("trees used:", model.best_iteration_)