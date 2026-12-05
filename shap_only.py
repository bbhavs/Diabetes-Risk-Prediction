# =============================================================================
# SHAP ONLY  (takes about 2-5 minutes; does NOT rerun the six-model comparison)
# Needs:  pip install shap
# Reads the best XGBoost settings from table_hyperparameters.csv written by
# master_analysis.py, rebuilds the SAME split, fits XGBoost, writes SHAP outputs.
# =============================================================================
import os, ast
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
import shap

DATA = os.environ.get("DATA", r"D:\updated_dataset_v2.csv")
OUT  = os.environ.get("OUT",  r"D:\Diabetes project\results")      # same folder as the master run
MIN_AGE = int(os.environ.get("MIN_AGE", "0"))   # 0 = all ages (matches the run already finished); use 45 only if you rerun master with 45
SEED = 42
FEATURES = ["dm005", "dm003", "residence", "fm304s1", "fm304s2", "hb211", "hb213",
            "bm076", "IDRS", "crp", "hb", "bm017", "bm018", "hb101"]
LABELS = {"dm005": "Age", "dm003": "Sex", "residence": "Residence", "fm304s1": "Father diabetes",
          "fm304s2": "Mother diabetes", "hb211": "Vigorous activity", "hb213": "Moderate activity",
          "bm076": "Waist circumference", "IDRS": "IDRS", "crp": "C-reactive protein",
          "hb": "Haemoglobin", "bm017": "Systolic BP", "bm018": "Diastolic BP", "hb101": "Alcohol"}

# best XGBoost settings from the finished run
hp = pd.read_csv(os.path.join(OUT, "table_hyperparameters.csv"))
best = ast.literal_eval(hp.loc[hp["Model"] == "XGBoost", "Best parameters"].iloc[0])
best = {k.replace("m__", ""): v for k, v in best.items()}
print("XGBoost settings:", best)

df = pd.read_csv(DATA)
df = df[df["dm005"] >= MIN_AGE].reset_index(drop=True)
y = (df["hba1c"] >= 6.5).astype(int)
X = df[FEATURES]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print("N = %d | train %d | test %d" % (len(df), len(X_train), len(X_test)))

pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), FEATURES)])
xgb = XGBClassifier(objective="binary:logistic", eval_metric="auc", verbosity=0, random_state=SEED,
                    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(), **best)
pipe = Pipeline([("pre", pre), ("m", xgb)]).fit(X_train, y_train)

Xs = X_test.sample(min(5000, len(X_test)), random_state=SEED)
Xt = pd.DataFrame(pipe.named_steps["pre"].transform(Xs), columns=[LABELS[c] for c in FEATURES])
sv = shap.TreeExplainer(pipe.named_steps["m"]).shap_values(Xt)

plt.figure()
shap.summary_plot(sv, Xt, show=False, max_display=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_shap.png"), dpi=300, bbox_inches="tight")
plt.close()

imp = pd.DataFrame({"Predictor": Xt.columns, "Mean |SHAP|": np.abs(sv).mean(axis=0)}).sort_values("Mean |SHAP|", ascending=False)
imp.round(4).to_csv(os.path.join(OUT, "table_shap_importance.csv"), index=False)
dr = pd.DataFrame([{"Predictor": c, "Correlation of value with SHAP": float(np.corrcoef(Xt[c], sv[:, j])[0, 1])}
                   for j, c in enumerate(Xt.columns)])
dr.round(3).to_csv(os.path.join(OUT, "table_shap_direction.csv"), index=False)

print("\nPredictors ranked by mean |SHAP|:")
print(imp.round(3).to_string(index=False))
print("\nDirection (positive = higher value raises predicted risk; note hb211/hb213/hb101 are coded 1 = most/yes ... 5 or 2 = least/no):")
print(dr.round(3).to_string(index=False))
print("\nSaved fig_shap.png, table_shap_importance.csv, table_shap_direction.csv in", OUT)
