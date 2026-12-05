# =============================================================================
# NHANES EXTERNAL CHECK USING ONLY VARIABLES MEASURED IDENTICALLY IN BOTH SURVEYS
# age, waist circumference, systolic BP, diastolic BP, haemoglobin, CRP
# (family history, alcohol and physical activity are NOT used: their definitions differ
#  between LASI and NHANES, e.g. "father has diabetes" is 4.7% in LASI but 52% in the
#  NHANES file, "drinks alcohol" is 17% vs 89%, "physically active" is 63% vs 14%)
# Model: XGBoost trained on the LASI training split only, then applied to NHANES
# without any retraining.  Runs in about 1-2 minutes.
# =============================================================================
import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, brier_score_loss
from xgboost import XGBClassifier

LASI   = os.environ.get("LASI",   r"D:\updated_dataset_v2.csv")
NHANES = os.environ.get("NHANES", r"D:\Diabetes project\NHANES_Final_Validation.csv")
OUT    = os.environ.get("OUT",    r"D:\Diabetes project\results")
SEED, N_BOOT = 42, 1000
os.makedirs(OUT, exist_ok=True)

# LASI column -> NHANES column
MAP = {"dm005": "age", "bm076": "waist_circumference", "bm017": "systolic_bp",
       "bm018": "diastolic_bp", "hb": "hemoglobin", "crp": "crp"}
LF = list(MAP)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)

# ---------------- LASI: same split as the main analysis ----------------
la = pd.read_csv(LASI)
yl = (la["hba1c"] >= 6.5).astype(int)
Xtr, Xte, ytr, yte = train_test_split(la[LF], yl, test_size=0.2, stratify=yl, random_state=SEED)
spw = (ytr == 0).sum() / (ytr == 1).sum()
pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), LF)])
def pipe():
    return Pipeline([("pre", pre), ("m", XGBClassifier(
        objective="binary:logistic", eval_metric="auc", n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, random_state=SEED, verbosity=0))])
model = pipe().fit(Xtr, ytr)

# out-of-fold predictions on the LASI training data only
oof = cross_val_predict(pipe(), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
fpr, tpr, thr = roc_curve(ytr, oof); t = float(thr[np.argmax(tpr - fpr)])      # threshold from LASI training data only
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
platt = LogisticRegression(C=1e9, max_iter=1000).fit(logit(oof), ytr)            # Platt scaling fitted on LASI only
say("LASI (6 shared variables): test AUC %.3f | threshold from LASI training data %.3f" %
    (roc_auc_score(yte, model.predict_proba(Xte)[:, 1]), t))

# ---------------- NHANES ----------------
nh = pd.read_csv(NHANES)
n0 = len(nh)
nh = nh[nh["hba1c"].notna()]
say("NHANES file: %d participants aged >=45 | HbA1c missing: %d" % (n0, n0 - len(nh)))
d = nh[list(MAP.values()) + ["hba1c"]].dropna()
say("Complete cases on the 6 variables + HbA1c: n = %d (excluded %d)" % (len(d), len(nh) - len(d)))
yv = (d["hba1c"] >= 6.5).astype(int).values
Xv = d[list(MAP.values())].rename(columns={v: k for k, v in MAP.items()})
say("Diabetes (HbA1c >= 6.5%%): %d (%.1f%%)" % (yv.sum(), 100 * yv.mean()))

p_raw = model.predict_proba(Xv)[:, 1]; p_cal = platt.predict_proba(logit(p_raw))[:, 1]
auc = roc_auc_score(yv, p_raw)
rng = np.random.RandomState(SEED); bs = []
for _ in range(N_BOOT):
    i = rng.randint(0, len(yv), len(yv))
    if yv[i].min() != yv[i].max(): bs.append(roc_auc_score(yv[i], p_raw[i]))
lo, hi = np.percentile(bs, [2.5, 97.5])
say("NHANES AUC %.3f (95%% CI %.3f-%.3f)" % (auc, lo, hi))

def cm(p, th):
    tn, fp, fn, tp = confusion_matrix(yv, (p >= th).astype(int), labels=[0, 1]).ravel()
    return tp / (tp + fn), tn / (tn + fp), tp / (tp + fp) if tp + fp else np.nan, (tp + fp) / len(yv)
s, sp, pv, fl = cm(p_raw, t)
say("At the LASI-derived threshold %.3f: sensitivity %.3f, specificity %.3f, PPV %.3f, flagged %.1f%%" % (t, s, sp, pv, 100 * fl))

def slope(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); z = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=1e9, max_iter=1000).fit(z, yv); return m.intercept_[0], m.coef_[0][0]
for lab, p in [("uncalibrated", p_raw), ("Platt-calibrated on LASI", p_cal)]:
    a, b = slope(p)
    say("Calibration (%s): Brier %.3f | mean predicted %.3f vs observed %.3f | intercept %.2f slope %.2f" %
        (lab, brier_score_loss(yv, p), p.mean(), yv.mean(), a, b))

say("Medians LASI vs NHANES: waist %.1f vs %.1f cm | CRP %.2f vs %.2f mg/L | age %.0f vs %.0f" % (
    la["bm076"].median(), d["waist_circumference"].median(), la["crp"].median(), d["crp"].median(),
    la["dm005"].median(), d["age"].median()))

pd.DataFrame([{"n": len(yv), "diabetic": int(yv.sum()), "AUC": auc, "AUC_CI_low": lo, "AUC_CI_high": hi,
               "threshold_from_LASI": t, "Sensitivity": s, "Specificity": sp, "PPV": pv, "Flagged": fl,
               "Brier_uncalibrated": brier_score_loss(yv, p_raw), "Brier_Platt": brier_score_loss(yv, p_cal)}]
             ).round(4).to_csv(os.path.join(OUT, "nhanes_six_variable_results.csv"), index=False)
plt.figure(figsize=(5.5, 5.5))
f, tr, _ = roc_curve(yv, p_raw); plt.plot(f, tr, "k-", lw=2)
plt.plot([0, 1], [0, 1], color="grey", lw=0.8); plt.xlabel("1 - Specificity"); plt.ylabel("Sensitivity"); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_nhanes_roc.png"), dpi=300, bbox_inches="tight")
open(os.path.join(OUT, "nhanes_six_variable_summary.txt"), "w", encoding="utf-8").write("\n".join(log))
say("saved nhanes_six_variable_results.csv, fig_nhanes_roc.png, nhanes_six_variable_summary.txt in", OUT)
