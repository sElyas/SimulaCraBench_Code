# SimulaCraBench_Code

Predicts hidden survey answers as probability vectors using LightGBM, CatBoost, an MLP and TabICL v2, blended by validation log score
# [Project name]: survey completion for SimulacraBench

[Two sentences: what the task is, what your model does, e.g. "Predicts hidden survey
answers as probability vectors using LightGBM, CatBoost, an MLP and TabICL v2, blended by
validation log score."]

# 1. How to run

Tested with Python 3.12 on windows. 

# Step 1: get the competition starter kit (it contains the schemas, sandbox generator and scorer).
```
git clone https://github.com/SituatedEvals/public simulacrabench
git clone https://github.com/sElyas/SimulaCraBench_Code.git my-project
cd simulacrabench
```

# Step 2: create an environment and install the scorer's requirements.
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

# Step 3: generate practice data (synthetic, no real survey answers).
```
python make_sandbox.py --schema data/unicef.json --out _sandbox/unicef
python make_sandbox.py --schema data/world_bank.json --out _sandbox/world_bank
python make_sandbox.py --schema data/unhcr.json --out _sandbox/unhcr
```

# Step 4: score the model.
```
python score.py --submission ../my-project --data _sandbox/unicef --schema data/unicef.json --phase 2
```
`score.py` builds a fresh virtual environment from `SimulaCraBench_Code/requirements.txt` (this needs internet), runs `predict()` with the network cut, and prints `PASS` and a skill score.
Skill 0 means "as good as predicting the crowd's answer shares"; higher is better.


## 2. Dependencies

- Scorer (`simulacrabench/requirements.txt`): installed in Step 2.
- Model (`SimulaCraBench_Code/requirements.txt`): installed automatically by `score.py`.
- Main libraries: numpy, pandas, scikit-learn, lightgbm, catboost, torch, optuna, tabicl,
  huggingface_hub.

# 3. Where the code is

- `main.py`: everything the grader runs. `predict(frame, schema)` is the entry point.
  

# Notes

- Scores come from synthetic sandbox data, so they check that the pipeline works, not how
  well it would do on the real surveys.
- Starter-kit files are not copied here; see the SimulacraBench repository (MIT license).