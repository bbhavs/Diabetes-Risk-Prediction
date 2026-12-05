# =============================================================================
# MASTER ANALYSIS - run ONCE; every number/figure in the paper comes from here
# 14 predictors | IDRS recomputed with dm003 (sex) | thresholds from TRAIN only
# Run:  python master_analysis.py        (use python.exe, not pythonw.exe)
# =============================================================================
import os, time, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from sklearn.base import clone
from sklearn.model_selection import (train_test_split, StratifiedKFold, GroupKFold,
                                     GridSearchCV, cross_val_predict)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, brier_score_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib

# ----------------------------- CONFIG ---------------------------------------
DATA  = os.environ.get("DATA", r"D:\updated_dataset_v2.csv")
OUT   = os.environ.get("OUT",  r"D:\Diabetes project\results")
QUICK = os.environ.get("QUICK") == "1"          # only for a fast test run
SEED  = 42
MIN_AGE = int(os.environ.get("MIN_AGE", "0"))   # 0 = all LASI participants (includes spouses under 45), as used for the paper
N_BOOT = 100 if QUICK else 1000
FEATURES = ["dm005", "dm003", "residence", "fm304s1", "fm304s2", "hb211", "hb213",
            "bm076", "IDRS", "crp", "hb", "bm017", "bm018", "hb101"]
LABFREE   = [f for f in FEATURES if f not in ("crp", "hb")]
NO_SEXRES = [f for f in FEATURES if f not in ("dm003", "residence")]
LABELS = {"dm005": "Age", "dm003": "Sex", "residence": "Residence", "fm304s1": "Father diabetes",
          "fm304s2": "Mother diabetes", "hb211": "Vigorous activity", "hb213": "Moderate activity",
          "bm076": "Waist circumference", "IDRS": "IDRS", "crp": "C-reactive protein",
          "hb": "Haemoglobin", "bm017": "Systolic BP", "bm018": "Diastolic BP", "hb101": "Alcohol"}
os.makedirs(OUT, exist_ok=True)
LOG = []
T0 = time.time()
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def stage(name): say(f"\n=== {name}  [{(time.time()-T0)/60:.1f} min elapsed] ===")
def save(df, name): df.to_csv(os.path.join(OUT, name), index=False); say(f"  saved {name}")
def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight"); plt.close()
    say(f"  saved {name}")

# ----------------------------- DATA -----------------------------------------
stage("1. Data and split")
df = pd.read_csv(DATA, dtype={"prim_key": str})
n_all = len(df)
df = df[df["dm005"] >= MIN_AGE].reset_index(drop=True)
say("Age restriction >= %d: kept %d of %d (excluded %d aged <%d)" % (MIN_AGE, len(df), n_all, n_all - len(df), MIN_AGE))
if QUICK: df = df.sample(8000, random_state=SEED).reset_index(drop=True)
miss = [c for c in FEATURES + ["hba1c"] if c not in df.columns]
assert not miss, f"Missing columns in data file: {miss}"
df["diabetes"] = (df["hba1c"] >= 6.5).astype(int)
X, y = df[FEATURES].copy(), df["diabetes"]
say("Predictors used (%d): %s" % (len(FEATURES), FEATURES))
say("N = %d | diabetes prevalence = %.2f%%" % (len(df), 100 * y.mean()))
for c in ["dm003", "residence", "hb211", "hb213", "hb101", "fm304s1", "fm304s2"]:
    say(f"  coding {c}: {df[c].value_counts(dropna=False).sort_index().to_dict()}")
say("  missing %% per predictor: %s" % (X.isna().mean().mul(100).round(2)[lambda s: s > 0].to_dict() or "none"))

idx = np.arange(len(df))
X_train, X_test, y_train, y_test, i_train, i_test = train_test_split(
    X, y, idx, test_size=0.2, stratify=y, random_state=SEED)
yt = y_test.values
say("Train n = %d | Test n = %d | test diabetic = %d" % (len(y_train), len(y_test), yt.sum()))
spw = (y_train == 0).sum() / (y_train == 1).sum()
skf5 = StratifiedKFold(5, shuffle=True, random_state=SEED)

# ----------------------------- HELPERS --------------------------------------
def pre(scale=False, cols=FEATURES):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale: steps.append(("sc", StandardScaler()))
    return ColumnTransformer([("num", Pipeline(steps), cols)])

def make_xgb(**kw):
    return XGBClassifier(objective="binary:logistic", eval_metric="auc", scale_pos_weight=spw,
                         random_state=SEED, verbosity=0, **kw)

def metrics_at(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) > 0 else np.nan
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, Sensitivity=sens, Specificity=spec, PPV=ppv,
                NPV=npv, F1=f1, Accuracy=(tp + tn) / len(y), Flagged=(tp + fp) / len(y))

def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(thr[np.argmax(tpr - fpr)])

def boot(fn, y, *arrs, n=None):
    n = n or N_BOOT; rng = np.random.RandomState(SEED); out = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        out.append(np.atleast_1d(fn(y[i], *[a[i] for a in arrs])))
    out = np.array(out)
    return out[:, 0] if out.shape[1] == 1 else out
def ci(v): return np.percentile(v, [2.5, 97.5], axis=0)
def fmt(est, lo, hi): return f"{est:.3f} ({lo:.3f}-{hi:.3f})"

def oof(est, folds, Xd=None):
    Xd = X_train if Xd is None else Xd
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    return cross_val_predict(clone(est), Xd, y_train, cv=cv, method="predict_proba")[:, 1]

def grid(pipe, params):
    return GridSearchCV(pipe, params, scoring="roc_auc", cv=skf5, n_jobs=1)

# ----------------------------- MODELS ---------------------------------------
stage("2. Training six models (this is the slow part: SVM and stacking take a while)")
Q = QUICK
models, best_info = {}, []

g = grid(Pipeline([("pre", pre(True)), ("m", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"))]),
         {"m__C": [1] if Q else [0.01, 0.1, 1, 10]}); g.fit(X_train, y_train)
models["Logistic Regression"] = g.best_estimator_; best_info.append(("Logistic Regression", g.best_params_, g.best_score_)); say("  LR done")

g = grid(Pipeline([("pre", pre(False)), ("m", RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1))]),
         {"m__n_estimators": [100] if Q else [200, 300], "m__max_depth": [5] if Q else [None, 5, 10],
          "m__min_samples_leaf": [2] if Q else [1, 2]}); g.fit(X_train, y_train)
models["Random Forest"] = g.best_estimator_; best_info.append(("Random Forest", g.best_params_, g.best_score_)); say("  RF done")

svm = Pipeline([("pre", pre(True)), ("sel", SelectKBest(f_classif, k=12)),
                ("m", SVC(kernel="rbf", probability=True, class_weight="balanced", C=5, gamma="scale",
                          random_state=SEED, cache_size=1000))])
svm.fit(X_train, y_train); models["SVM (RBF)"] = svm
best_info.append(("SVM (RBF)", {"C": 5, "gamma": "scale", "k_best": 12, "note": "fixed, no grid"}, np.nan)); say("  SVM done")

gx = grid(Pipeline([("pre", pre(False)), ("m", make_xgb())]),
          {"m__n_estimators": [100] if Q else [200, 300], "m__max_depth": [3] if Q else [3, 5],
           "m__learning_rate": [0.1] if Q else [0.05, 0.1], "m__subsample": [0.8], "m__colsample_bytree": [0.8]})
gx.fit(X_train, y_train)
models["XGBoost"] = gx.best_estimator_; best_info.append(("XGBoost", gx.best_params_, gx.best_score_)); say("  XGBoost done")
BEST_XGB = {k.replace("m__", ""): v for k, v in gx.best_params_.items()}

g = grid(Pipeline([("pre", pre(False)), ("m", LGBMClassifier(objective="binary", class_weight="balanced", random_state=SEED, verbose=-1))]),
         {"m__n_estimators": [100] if Q else [200, 300], "m__max_depth": [5] if Q else [-1, 5],
          "m__learning_rate": [0.1] if Q else [0.05, 0.1], "m__num_leaves": [31] if Q else [31, 50],
          "m__subsample": [0.8], "m__colsample_bytree": [0.8]}); g.fit(X_train, y_train)
models["LightGBM"] = g.best_estimator_; best_info.append(("LightGBM", g.best_params_, g.best_score_)); say("  LightGBM done")

stack = Pipeline([("pre", pre(False)), ("m", StackingClassifier(
    estimators=[("xgb", make_xgb(**BEST_XGB)),
                ("rf", RandomForestClassifier(n_estimators=100 if Q else 300, max_depth=6, class_weight="balanced", random_state=SEED, n_jobs=-1)),
                ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))],
    final_estimator=LogisticRegression(), cv=StratifiedKFold(5, shuffle=True, random_state=SEED)))])
stack.fit(X_train, y_train); models["Stacking Ensemble"] = stack
best_info.append(("Stacking Ensemble", {"base": "XGBoost+RF+LR", "meta": "LR"}, np.nan)); say("  Stacking done")

save(pd.DataFrame([{"Model": m, "Best parameters": str(p), "Best CV ROC-AUC": s} for m, p, s in best_info]),
     "table_hyperparameters.csv")

# ------------------- THRESHOLDS (TRAIN ONLY) + TEST PERFORMANCE -------------
stage("3. Thresholds from training-set out-of-fold predictions (Youden), test performance, bootstrap CIs")
rows, p_test, thr = [], {}, {}
for name, est in models.items():
    p_test[name] = est.predict_proba(X_test)[:, 1]
    folds = 3 if (name in ("SVM (RBF)", "Stacking Ensemble") or Q) else 5
    thr[name] = youden(y_train.values, oof(est, folds))
    m = metrics_at(yt, p_test[name], thr[name])
    auc = roc_auc_score(yt, p_test[name]); lo, hi = ci(boot(roc_auc_score, yt, p_test[name]))
    rows.append({"Model": name, "Threshold (train Youden)": round(thr[name], 3), "AUC": auc,
                 "AUC 95% CI": f"{lo:.3f}-{hi:.3f}", "Sensitivity": m["Sensitivity"],
                 "Specificity": m["Specificity"], "PPV": m["PPV"], "F1": m["F1"]})
    say(f"  {name:<20} AUC {auc:.3f} ({lo:.3f}-{hi:.3f})  thr {thr[name]:.3f}  sens {m['Sensitivity']:.3f}  spec {m['Specificity']:.3f}")
t1 = pd.DataFrame(rows); save(t1.round(4), "table1_model_performance.csv")

px, tx = p_test["XGBoost"], thr["XGBoost"]
def xgb_vec(yb, pb):
    m = metrics_at(yb, pb, tx)
    return [roc_auc_score(yb, pb), m["Sensitivity"], m["Specificity"], m["PPV"], m["F1"], m["Accuracy"]]
bx = boot(xgb_vec, yt, px); cix = ci(bx); ptx = xgb_vec(yt, px)
xrows = [{"Metric": n, "Estimate": ptx[i], "CI low": cix[0][i], "CI high": cix[1][i], "Formatted": fmt(ptx[i], cix[0][i], cix[1][i])}
         for i, n in enumerate(["AUC", "Sensitivity", "Specificity", "PPV", "F1", "Accuracy"])]
save(pd.DataFrame(xrows).round(4), "table_xgboost_bootstrap_ci.csv")
say("  XGBoost at train-Youden threshold %.3f: %s" % (tx, {r['Metric']: r['Formatted'] for r in xrows}))
m50 = metrics_at(yt, px, 0.50)
say("  XGBoost at 0.50: sens %.3f spec %.3f PPV %.3f | confusion TP %d FP %d FN %d TN %d" %
    (m50["Sensitivity"], m50["Specificity"], m50["PPV"], m50["TP"], m50["FP"], m50["FN"], m50["TN"]))
mx = metrics_at(yt, px, tx)
say("  XGBoost confusion at train-Youden: TP %d FP %d FN %d TN %d" % (mx["TP"], mx["FP"], mx["FN"], mx["TN"]))

# ROC figure (all models)
plt.figure(figsize=(6, 5.5))
styles = ["-", "--", ":", "-", "--", "-."]; lw = [1.4, 1.4, 1.4, 2.4, 1.4, 1.4]
for (n, p), ls, w in zip(p_test.items(), styles, lw):
    fpr, tpr, _ = roc_curve(yt, p); plt.plot(fpr, tpr, ls, lw=w, label=f"{n} ({roc_auc_score(yt, p):.2f})")
plt.plot([0, 1], [0, 1], color="grey", lw=0.8); plt.xlabel("1 - Specificity"); plt.ylabel("Sensitivity")
plt.legend(loc="lower right", fontsize=8); plt.grid(alpha=0.3); savefig("fig_roc_all_models.png")

# ----------------------------- CALIBRATION ----------------------------------
stage("4. Platt calibration (fitted inside the TRAINING set only; test set untouched)")
def xgb_best_pipe(cols=FEATURES): return Pipeline([("pre", pre(False, cols)), ("m", make_xgb(**BEST_XGB))])
cal_x = CalibratedClassifierCV(xgb_best_pipe(), method="sigmoid", cv=skf5).fit(X_train, y_train)
cal_l = CalibratedClassifierCV(clone(models["Logistic Regression"]), method="sigmoid", cv=skf5).fit(X_train, y_train)
pxc, plc = cal_x.predict_proba(X_test)[:, 1], cal_l.predict_proba(X_test)[:, 1]
idrs_lr = LogisticRegression().fit(X_train[["IDRS"]], y_train)
pid = idrs_lr.predict_proba(X_test[["IDRS"]])[:, 1]

def cal_slope(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); z = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, max_iter=1000).fit(z, yt); return float(lr.intercept_[0]), float(lr.coef_[0][0])
cal_rows = []
for lab, p in [("XGBoost (uncalibrated)", px), ("XGBoost (Platt-calibrated)", pxc)]:
    a, b = cal_slope(p)
    cal_rows.append({"Model": lab, "Brier": brier_score_loss(yt, p), "AUC": roc_auc_score(yt, p),
                     "Mean predicted": p.mean(), "Observed prevalence": yt.mean(), "Calib. intercept": a, "Calib. slope": b})
    say(f"  {lab}: Brier {cal_rows[-1]['Brier']:.4f}  AUC {cal_rows[-1]['AUC']:.3f}  mean pred {p.mean():.3f} vs observed {yt.mean():.3f}  intercept {a:.2f} slope {b:.2f}")
save(pd.DataFrame(cal_rows).round(4), "table_calibration.csv")
plt.figure(figsize=(5.5, 5.5))
for lab, p, mk in [("Uncalibrated", px, "s--"), ("Platt-calibrated", pxc, "o-")]:
    fo, mp = calibration_curve(yt, p, n_bins=10, strategy="quantile"); plt.plot(mp, fo, mk, label=lab)
plt.plot([0, 1], [0, 1], color="grey", lw=0.8, label="Perfect"); plt.xlabel("Mean predicted probability")
plt.ylabel("Observed proportion with diabetes"); plt.legend(); plt.grid(alpha=0.3); savefig("fig_calibration.png")
bins = [0, .1, .2, .3, .4, .5, .6, 1.0001]
rb = pd.cut(pxc, bins, right=False)
risk = pd.DataFrame({"band": rb, "y": yt, "p": pxc}).groupby("band", observed=True).agg(
    N=("y", "size"), Observed_prevalence=("y", "mean"), Mean_predicted=("p", "mean")).reset_index()
risk["band"] = risk["band"].astype(str); save(risk.round(4), "table_risk_bands_calibrated.csv")

# ----------------------------- IDRS COMPARISON ------------------------------
stage("5. IDRS comparison, screening impact per 1,000, NRI/IDI, decision curves")
idrs_t = X_test["IDRS"].values
ia = roc_auc_score(yt, idrs_t); ilo, ihi = ci(boot(roc_auc_score, yt, idrs_t))
say(f"  IDRS alone AUC {ia:.3f} ({ilo:.3f}-{ihi:.3f})")
cut = []
for c in sorted(np.unique(idrs_t)):
    m = metrics_at(yt, idrs_t, c); cut.append({"IDRS cutoff (>=)": c, **{k: m[k] for k in ["Flagged", "Sensitivity", "Specificity", "PPV"]}})
cut = pd.DataFrame(cut); save(cut.round(4), "table_idrs_cutoffs.csv")
c30 = metrics_at(yt, idrs_t, 30)
c_sens = cut.iloc[(cut["Sensitivity"] - mx["Sensitivity"]).abs().argmin()]["IDRS cutoff (>=)"]
c_ref = cut.iloc[(cut["Flagged"] - mx["Flagged"]).abs().argmin()]["IDRS cutoff (>=)"]
say(f"  IDRS >=30: sens {c30['Sensitivity']:.3f} spec {c30['Specificity']:.3f} flagged {c30['Flagged']:.3f}")
say(f"  Model flags {mx['Flagged']:.3f}; matched-sensitivity IDRS cutoff {c_sens}; matched-referral IDRS cutoff {c_ref}")
prev = yt.mean(); imp = []
for lab, m in [("XGBoost (train-Youden threshold)", mx), ("IDRS >= 30", c30),
               (f"IDRS >= {c_sens:.0f} (matched sensitivity)", metrics_at(yt, idrs_t, c_sens)),
               (f"IDRS >= {c_ref:.0f} (matched referral)", metrics_at(yt, idrs_t, c_ref))]:
    fl = 1000 * m["Flagged"]; tp = 1000 * prev * m["Sensitivity"]
    imp.append({"Strategy": lab, "Flagged per 1000": fl, "True cases found": tp,
                "Cases missed": 1000 * prev - tp, "False alarms": fl - tp,
                "Referred per case found": fl / tp if tp else np.nan,
                "Sensitivity": m["Sensitivity"], "Specificity": m["Specificity"]})
imp = pd.DataFrame(imp); save(imp.round(3), "table_screening_impact_per_1000.csv"); say(imp.round(2).to_string(index=False))

def nri_idi(yb, p0, p1):
    e = yb == 1; ne = ~e
    nri = ((p1[e] > p0[e]).mean() - (p1[e] < p0[e]).mean()) + ((p1[ne] < p0[ne]).mean() - (p1[ne] > p0[ne]).mean())
    idi = (p1[e].mean() - p1[ne].mean()) - (p0[e].mean() - p0[ne].mean())
    return np.array([nri, idi])
nr = []
for lab, p0 in [("XGBoost vs IDRS alone", pid), ("XGBoost vs Logistic Regression", plc)]:
    v = boot(nri_idi, yt, p0, pxc); pt = nri_idi(yt, p0, pxc); c = ci(v)
    pv = lambda k: min(1.0, 2 * min((v[:, k] >= 0).mean(), (v[:, k] <= 0).mean()))
    nr.append({"Comparison": lab, "Continuous NRI": pt[0], "NRI 95% CI": f"{c[0][0]:.3f} to {c[1][0]:.3f}", "NRI p": pv(0),
               "IDI": pt[1], "IDI 95% CI": f"{c[0][1]:.3f} to {c[1][1]:.3f}", "IDI p": pv(1)})
    say(f"  {lab}: NRI {pt[0]:.3f} ({c[0][0]:.3f} to {c[1][0]:.3f}), IDI {pt[1]:.3f} ({c[0][1]:.3f} to {c[1][1]:.3f})")
save(pd.DataFrame(nr).round(4), "table_nri_idi.csv")

pts = np.linspace(0.05, 0.50, 46)
def nb(p, t): return (((p >= t) & (yt == 1)).sum() - ((p >= t) & (yt == 0)).sum() * t / (1 - t)) / len(yt)
dca = pd.DataFrame({"threshold": pts, "XGBoost": [nb(pxc, t) for t in pts],
                    "Logistic Regression": [nb(plc, t) for t in pts], "IDRS alone": [nb(pid, t) for t in pts],
                    "Treat all": [prev - (1 - prev) * t / (1 - t) for t in pts], "Treat none": 0.0})
save(dca.round(5), "table_decision_curve.csv")
plt.figure(figsize=(6, 5))
for col, ls in [("XGBoost", "-"), ("Logistic Regression", "--"), ("IDRS alone", ":"), ("Treat all", "-."), ("Treat none", "-")]:
    plt.plot(dca["threshold"], dca[col], ls, lw=2 if col == "XGBoost" else 1.3, color="black" if col in ("Treat none",) else None, label=col)
plt.ylim(-0.02, 0.18); plt.xlabel("Threshold probability"); plt.ylabel("Net benefit"); plt.legend(); plt.grid(alpha=0.3)
savefig("fig_decision_curve.png")

# ----------------------- VARIANTS: lab-free and without sex/residence --------
stage("6. Lab-free model (no CRP/haemoglobin) and model without sex/residence")
vrows = [{"Model": "Full model (14 predictors)", "AUC": roc_auc_score(yt, px), "AUC 95% CI": f"{ci(boot(roc_auc_score, yt, px))[0]:.3f}-{ci(boot(roc_auc_score, yt, px))[1]:.3f}",
          "Delta AUC vs full (95% CI)": "-", "Sensitivity": mx["Sensitivity"], "Specificity": mx["Specificity"]}]
for lab, cols in [("Lab-free (no CRP or haemoglobin)", LABFREE), ("Without sex and residence (12 predictors)", NO_SEXRES)]:
    pipe = xgb_best_pipe(cols).fit(X_train[cols], y_train)
    pv_ = pipe.predict_proba(X_test[cols])[:, 1]
    tv = youden(y_train.values, oof(xgb_best_pipe(cols), 3 if Q else 5, X_train[cols])); m = metrics_at(yt, pv_, tv)
    c = ci(boot(roc_auc_score, yt, pv_)); d = boot(lambda yb, a, b: roc_auc_score(yb, b) - roc_auc_score(yb, a), yt, px, pv_); dc = ci(d)
    vrows.append({"Model": lab, "AUC": roc_auc_score(yt, pv_), "AUC 95% CI": f"{c[0]:.3f}-{c[1]:.3f}",
                  "Delta AUC vs full (95% CI)": f"{np.mean(d):+.3f} ({dc[0]:+.3f} to {dc[1]:+.3f})",
                  "Sensitivity": m["Sensitivity"], "Specificity": m["Specificity"]})
    say(f"  {lab}: AUC {roc_auc_score(yt, pv_):.3f}  delta {vrows[-1]['Delta AUC vs full (95% CI)']}  sens {m['Sensitivity']:.3f} spec {m['Specificity']:.3f}")
save(pd.DataFrame(vrows).round(4), "table_variants_labfree_ablation.csv")

# ----------------------------- CROSS-VALIDATION -----------------------------
stage("7. Cross-validation on the training set and clustered (PSU) cross-validation")
plt.figure(figsize=(6, 5.5)); mfpr = np.linspace(0, 1, 100); tprs, aucs = [], []
for k, (a, b) in enumerate(skf5.split(X_train, y_train)):
    pipe = xgb_best_pipe().fit(X_train.iloc[a], y_train.iloc[a]); p = pipe.predict_proba(X_train.iloc[b])[:, 1]
    fpr, tpr, _ = roc_curve(y_train.iloc[b], p); aucs.append(roc_auc_score(y_train.iloc[b], p))
    tprs.append(np.interp(mfpr, fpr, tpr)); plt.plot(fpr, tpr, lw=0.8, alpha=0.5, label=f"Fold {k+1} ({aucs[-1]:.2f})")
mt = np.mean(tprs, axis=0); mt[0], mt[-1] = 0, 1
plt.plot(mfpr, mt, "k-", lw=2.2, label=f"Mean ({np.mean(aucs):.2f})"); plt.plot([0, 1], [0, 1], color="grey", lw=0.8)
plt.xlabel("1 - Specificity"); plt.ylabel("Sensitivity"); plt.legend(loc="lower right", fontsize=8); plt.grid(alpha=0.3); savefig("fig_cv_roc.png")
say(f"  5-fold CV (training set) AUC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")

pk = df["prim_key"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(15)
psu = pk.str[:7].values; gk = []
say(f"  PSUs (first 7 digits of prim_key): {len(set(psu))}")
sk_auc = []
for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
    sk_auc.append(roc_auc_score(y.iloc[b], xgb_best_pipe().fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]))
for k, (a, b) in enumerate(GroupKFold(5).split(X, y, groups=psu)):
    p = xgb_best_pipe().fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]
    gk.append({"Fold": k + 1, "PSUs in validation fold": len(set(psu[b])), "N": len(b),
               "Prevalence": y.iloc[b].mean(), "AUC": roc_auc_score(y.iloc[b], p)})
gk = pd.DataFrame(gk); save(gk.round(4), "table_groupkfold.csv")
say(f"  StratifiedKFold AUC {np.mean(sk_auc):.3f} +/- {np.std(sk_auc):.3f} | GroupKFold(PSU) AUC {gk['AUC'].mean():.3f} +/- {gk['AUC'].std(ddof=0):.3f} | difference {gk['AUC'].mean()-np.mean(sk_auc):+.3f}")

# ----------------------------- SUBGROUPS ------------------------------------
stage("8. Subgroups (test set, train-Youden threshold)")
dt = df.loc[i_test].copy(); dt["p"] = px; dt["y"] = yt
dt["agegrp"] = pd.cut(dt["dm005"], [0, 44, 59, 74, 200], labels=["<45", "45-59", "60-74", "75+"])
dt["idrsgrp"] = pd.cut(dt["IDRS"], [-1, 29, 59, 100], labels=["Low (<30)", "Moderate (30-59)", "High (>=60)"])
dt["anaemia"] = np.where(((dt["dm003"] == 1) & (dt["hb"] < 13)) | ((dt["dm003"] == 2) & (dt["hb"] < 12)), "Anaemia (WHO)", "No anaemia")
dt["sexlab"] = dt["dm003"].map({1: "Male", 2: "Female"}); dt["reslab"] = dt["residence"].map({1: "Rural", 2: "Urban"})
sg = [dict(Group="Overall", N=len(dt), **{})]
def addrow(label, s):
    if len(s) < 30 or s["y"].nunique() < 2: return
    m = metrics_at(s["y"].values, s["p"].values, tx)
    sg.append({"Group": label, "N": len(s), "Prevalence %": 100 * s["y"].mean(), "AUC": roc_auc_score(s["y"], s["p"]),
               "Sensitivity": m["Sensitivity"], "Specificity": m["Specificity"], "PPV": m["PPV"]})
sg = []; addrow("Overall", dt)
for col, nm in [("sexlab", "Sex"), ("agegrp", "Age"), ("reslab", "Residence"), ("idrsgrp", "IDRS group"), ("anaemia", "Anaemia")]:
    for v in dt[col].dropna().unique(): addrow(f"{nm}: {v}", dt[dt[col] == v])
sg = pd.DataFrame(sg); save(sg.round(4), "table_subgroups.csv"); say(sg.round(3).to_string(index=False))

# ----------------------------- SHAP -----------------------------------------
stage("9. SHAP (final XGBoost fitted on training set)")
try:
    import shap
    pipe = xgb_best_pipe().fit(X_train, y_train)
    Xs = X_test.sample(min(5000, len(X_test)), random_state=SEED)
    Xt = pd.DataFrame(pipe.named_steps["pre"].transform(Xs), columns=[LABELS[c] for c in FEATURES])
    sv = shap.TreeExplainer(pipe.named_steps["m"]).shap_values(Xt)
    plt.figure(); shap.summary_plot(sv, Xt, show=False, max_display=14); savefig("fig_shap.png")
    ms = pd.DataFrame({"Predictor": Xt.columns, "Mean |SHAP|": np.abs(sv).mean(axis=0)}).sort_values("Mean |SHAP|", ascending=False)
    save(ms.round(4), "table_shap_importance.csv"); say(ms.round(3).to_string(index=False))
    sgn = [{"Predictor": c, "Correlation of value with SHAP": float(np.corrcoef(Xt[c], sv[:, j])[0, 1])} for j, c in enumerate(Xt.columns)]
    save(pd.DataFrame(sgn).round(3), "table_shap_direction.csv")
except Exception as e:
    say("  SHAP step failed (everything else is unaffected):", repr(e))

# ----------------------------- DEPLOYED MODEL -------------------------------
stage("10. Deployed model: Platt-calibrated XGBoost fitted on all participants")
final = CalibratedClassifierCV(xgb_best_pipe(), method="sigmoid", cv=skf5).fit(X, y)
joblib.dump(final, os.path.join(OUT, "xgboost_diabetes_model_calibrated.pkl"))
joblib.dump(FEATURES, os.path.join(OUT, "model_features.pkl"))
say("  saved xgboost_diabetes_model_calibrated.pkl  (features: %s)" % FEATURES)

with open(os.path.join(OUT, "RESULTS_SUMMARY.txt"), "w", encoding="utf-8") as f: f.write("\n".join(LOG))
say(f"\nALL DONE in {(time.time()-T0)/60:.1f} min. Send me RESULTS_SUMMARY.txt and the CSV tables from: {OUT}")
