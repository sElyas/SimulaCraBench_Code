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

