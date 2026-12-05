import numpy as np
import pandas as pd


def predict(frame, schema):
    items = schema["items"]
    targets = [k for k, v in items.items() if v["class"] == "PREDICT"]

    def options(name):
        vals = list(items[name]["values"])
        if items[name].get("gate"):
            vals.append(schema["gated_value"])
        return vals

    marg = {}
    for t in targets:
        codes = pd.Categorical(frame[t].to_numpy(), categories=options(t)).codes
        counts = np.bincount(codes[codes >= 0], minlength=len(options(t))) + 1.0
        marg[t] = (counts / counts.sum()).tolist()

    blank = {t: frame[t].isna().to_numpy() for t in targets}
    out = []
    for r in range(len(frame)):
        for t in targets:
            if blank[t][r]:
                out.append(marg[t])
    return out