"""Leakage-aware evaluation of the Breast Cancer Wisconsin (Diagnostic) benchmark.

Reproduces the submitted analysis (locked split seed 42, CV fold seed 21, bootstrap seed 50)
and adds the camera-ready analyses requested by the reviewers:
  * stratified bootstrap 95% CIs for AUC, AP, Brier, sensitivity, specificity and paired model differences
  * calibration intercept and slope (logistic recalibration) and a smoothed calibration curve with bootstrap band
  * full threshold curve and decision-curve analysis
  * 100 repeated stratified 70/30 splits with full re-tuning (nested evaluation) for stability of ranking and errors
Outputs go to results/ and figures/.
"""
import json, os, warnings
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, roc_curve
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
SPLIT_SEED, CV_SEED, BOOT_SEED, MODEL_SEED = 42, 21, 50, 42
N_BOOT, N_REPEAT = 2000, 100
NAMES = {"LR": "Logistic regression", "RF": "Random forest", "SVM": "RBF SVM"}


def models():
    return {
        "LR": (Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000))]), {"clf__C": [0.01, 0.1, 1, 10]}),
        "RF": (Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("clf", RandomForestClassifier(n_estimators=300, random_state=MODEL_SEED))]),
               {"clf__max_depth": [None, 5], "clf__min_samples_leaf": [1, 3]}),
        "SVM": (Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                          ("clf", SVC(kernel="rbf", probability=True, random_state=MODEL_SEED))]),
                {"clf__C": [0.5, 2, 10], "clf__gamma": ["scale", 0.01]}),
    }


def tune_and_score(Xtr, ytr, Xte, cv_seed):
    out = {}
    for k, (pipe, grid) in models().items():
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=cv_seed))
        gs.fit(Xtr, ytr)
        out[k] = dict(params=gs.best_params_, cv_auc=gs.best_score_, est=gs.best_estimator_,
                      p=gs.best_estimator_.predict_proba(Xte)[:, 1])
    return out


def counts(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()
    return tp, fn, tn, fp


def thr_metrics(y, p, t):
    tp, fn, tn, fp = counts(y, p, t)
    return dict(sens=tp / (tp + fn), spec=tn / (tn + fp), ppv=tp / (tp + fp) if tp + fp else np.nan,
                npv=tn / (tn + fn) if tn + fn else np.nan, acc=(tp + tn) / len(y), f1=2 * tp / (2 * tp + fp + fn),
                TP=tp, FN=fn, TN=tn, FP=fp)


def cal_int_slope(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
        intercept = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    except Exception:
        slope, intercept = np.nan, np.nan
    return intercept, slope


def all_metrics(y, p):
    m = dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), brier=brier_score_loss(y, p))
    m.update({k: v for k, v in thr_metrics(y, p, 0.5).items() if k in ("sens", "spec")})
    m["cal_int"], m["cal_slope"] = cal_int_slope(y, p)
    return m


def strat_boot_idx(y, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.r_[rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)]


def net_benefit(y, p, t):
    tp, fn, tn, fp = counts(y, p, t)
    n = len(y)
    return tp / n - fp / n * t / (1 - t)


def main():
    d = load_breast_cancer()
    X, y = d.data, (d.target == 0).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SPLIT_SEED)
    res = tune_and_score(Xtr, ytr, Xte, CV_SEED)
    R = {"cohort": dict(n=len(y), mal=int(y.sum()), dev=len(ytr), dev_mal=int(ytr.sum()), test=len(yte), test_mal=int(yte.sum()))}

    # ---------------- point estimates on locked test set
    point = {}
    for k, v in res.items():
        p = v["p"]
        point[k] = dict(params={a.replace("clf__", ""): b for a, b in v["params"].items()}, cv_auc=v["cv_auc"], **all_metrics(yte, p),
                        t50=thr_metrics(yte, p, 0.5), t20=thr_metrics(yte, p, 0.2))
    R["point"] = point

    # ---------------- stratified bootstrap CIs and paired differences
    rng = np.random.default_rng(BOOT_SEED)
    B = {k: [] for k in res}
    D = {"SVM-LR": [], "RF-LR": []}
    for _ in range(N_BOOT):
        idx = strat_boot_idx(yte, rng)
        mm = {k: all_metrics(yte[idx], res[k]["p"][idx]) for k in res}
        for k in res:
            B[k].append(mm[k])
        for a, b in [("SVM", "LR"), ("RF", "LR")]:
            D[f"{a}-{b}"].append({m: mm[a][m] - mm[b][m] for m in ("auc", "ap", "brier", "sens", "spec")})
    ci = {}
    for k in B:
        df = pd.DataFrame(B[k]); ci[k] = {m: [float(np.nanpercentile(df[m], 2.5)), float(np.nanpercentile(df[m], 97.5))] for m in df}
    dci = {}
    for k in D:
        df = pd.DataFrame(D[k])
        dci[k] = {m: dict(est=float(point[k.split('-')[0]][m] - point['LR'][m]),
                          lo=float(np.percentile(df[m], 2.5)), hi=float(np.percentile(df[m], 97.5))) for m in df}
    R["ci"], R["diff_ci"] = ci, dci

    # ---------------- threshold curve and decision curve (test set)
    ts = np.round(np.arange(0.01, 0.991, 0.01), 2)
    thr = pd.DataFrame([dict(model=k, t=t, **{m: thr_metrics(yte, res[k]["p"], t)[m] for m in ("sens", "spec", "FN", "FP")})
                        for k in res for t in ts])
    thr.to_csv("results/threshold_curve.csv", index=False)
    tdca = np.round(np.arange(0.01, 0.61, 0.01), 2)
    prev = yte.mean()
    dca = pd.DataFrame([dict(t=t, treat_all=prev - (1 - prev) * t / (1 - t), treat_none=0.0,
                             **{k: net_benefit(yte, res[k]["p"], t) for k in res}) for t in tdca])
    dca.to_csv("results/decision_curve.csv", index=False)
    lr_thr = thr[thr.model == "LR"].set_index("t")
    R["lr_threshold_summary"] = {str(t): lr_thr.loc[t].drop("model").to_dict() for t in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]}
    R["dca"] = {str(t): dca.set_index("t").loc[t].to_dict() for t in [0.05, 0.1, 0.2, 0.3, 0.5]}

    # ---------------- repeated nested evaluation: 100 stratified 70/30 splits, full re-tuning each time
    rep = []
    pooled = {k: ([], []) for k in res}
    for r in range(N_REPEAT):
        a, b, c, e = train_test_split(X, y, test_size=0.30, stratify=y, random_state=1000 + r)
        o = tune_and_score(a, c, b, cv_seed=2000 + r)
        for k in o:
            p = o[k]["p"]; mtr = all_metrics(e, p); t50 = thr_metrics(e, p, 0.5); t20 = thr_metrics(e, p, 0.2)
            rep.append(dict(rep=r, model=k, **{m: mtr[m] for m in ("auc", "ap", "brier", "cal_int", "cal_slope")},
                            sens=t50["sens"], spec=t50["spec"], FN=t50["FN"], FP=t50["FP"],
                            sens20=t20["sens"], spec20=t20["spec"], FN20=t20["FN"], FP20=t20["FP"]))
            pooled[k][0].append(e); pooled[k][1].append(p)
        if r % 10 == 9:
            print("repeat", r + 1, flush=True)
    rep = pd.DataFrame(rep); rep.to_csv("results/repeated_splits.csv", index=False)
    summ = rep.groupby("model").agg(["mean", "std", lambda s: s.quantile(0.025), lambda s: s.quantile(0.975)])
    summ.columns = [f"{a}_{ {'mean':'mean','std':'sd','<lambda_0>':'q025','<lambda_1>':'q975'}[b] }" for a, b in summ.columns]
    summ.to_csv("results/repeated_splits_summary.csv")
    best = rep.loc[rep.groupby("rep")["auc"].idxmax(), "model"].value_counts().to_dict()
    lowest_brier = rep.loc[rep.groupby("rep")["brier"].idxmin(), "model"].value_counts().to_dict()
    wide = rep.pivot(index="rep", columns="model", values="auc")
    R["repeated"] = dict(best_auc_counts=best, best_brier_counts=lowest_brier,
                         svm_minus_lr_auc_mean=float((wide.SVM - wide.LR).mean()),
                         svm_minus_lr_auc_q=[float((wide.SVM - wide.LR).quantile(.025)), float((wide.SVM - wide.LR).quantile(.975))],
                         lr_auc_range=[float(wide.LR.min()), float(wide.LR.max())],
                         lr_FN_range=[int(rep[rep.model == 'LR'].FN.min()), int(rep[rep.model == 'LR'].FN.max())],
                         locked_split_lr_auc_percentile=float((wide.LR < point['LR']['auc']).mean()))
    # pooled out-of-sample calibration (more cases than one test set)
    R["pooled_cal"] = {}
    for k in pooled:
        yy = np.concatenate(pooled[k][0]); pp = np.concatenate(pooled[k][1])
        R["pooled_cal"][k] = dict(zip(("cal_int", "cal_slope"), cal_int_slope(yy, pp)), n=int(len(yy)), brier=float(brier_score_loss(yy, pp)))

    # ---------------- figures
    col = {"LR": "#1f77b4", "RF": "#2ca02c", "SVM": "#d62728"}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for k in res:
        f, t, _ = roc_curve(yte, res[k]["p"])
        ax[0].plot(f, t, color=col[k], lw=1.2, label=f"{NAMES[k]} ({point[k]['auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax[0].set_xlabel("1 − specificity"); ax[0].set_ylabel("Sensitivity"); ax[0].legend(fontsize=6.5, loc="lower right")
    ax[0].set_title("(A) ROC, locked test set", fontsize=8)
    grid = np.linspace(0.02, 0.98, 49)
    for k in res:
        p = res[k]["p"]
        sm_ = lowess(yte, p, frac=0.6, it=0, return_sorted=True)
        band = []
        rngb = np.random.default_rng(7)
        for _ in range(300):
            i = strat_boot_idx(yte, rngb)
            s = lowess(yte[i], p[i], frac=0.6, it=0, return_sorted=True)
            band.append(np.interp(grid, s[:, 0], s[:, 1], left=np.nan, right=np.nan))
        band = np.array(band)
        lo, hi = np.nanpercentile(band, 2.5, axis=0), np.nanpercentile(band, 97.5, axis=0)
        ax[1].fill_between(grid, np.clip(lo, 0, 1), np.clip(hi, 0, 1), color=col[k], alpha=0.12, lw=0)
        ax[1].plot(sm_[:, 0], np.clip(sm_[:, 1], 0, 1), color=col[k], lw=1.2, label=NAMES[k])
    ax[1].plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax[1].set_xlabel("Predicted probability of malignancy"); ax[1].set_ylabel("Observed proportion")
    ax[1].set_title("(B) Smoothed calibration with 95% band", fontsize=8); ax[1].legend(fontsize=6.5, loc="upper left")
    for a in ax: a.tick_params(labelsize=7); a.xaxis.label.set_size(7.5); a.yaxis.label.set_size(7.5); a.set_xlim(0, 1); a.set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig("figures/fig2_roc_calibration.pdf"); fig.savefig("figures/fig2_roc_calibration.png", dpi=200)

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    L = thr[thr.model == "LR"]
    ax[0].plot(L.t, L.sens, color="#1f77b4", lw=1.3, label="Sensitivity")
    ax[0].plot(L.t, L.spec, color="#ff7f0e", lw=1.3, label="Specificity")
    for t0 in (0.2, 0.5):
        ax[0].axvline(t0, color="grey", ls=":", lw=0.8)
    ax2 = ax[0].twinx(); ax2.step(L.t, L.FN, where="post", color="#1f77b4", ls="--", lw=0.8, label="Missed (FN)")
    ax2.step(L.t, L.FP, where="post", color="#ff7f0e", ls="--", lw=0.8, label="False alarms (FP)")
    ax2.set_ylabel("Count (n = 171)", fontsize=7.5); ax2.tick_params(labelsize=7)
    ax[0].set_ylim(0.6, 1.005); ax[0].set_xlabel("Threshold t"); ax[0].set_ylabel("Proportion")
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, fontsize=6, loc="center right"); ax[0].set_title("(A) Logistic regression across thresholds", fontsize=8)
    ax[1].plot(dca.t, dca.treat_all, color="grey", lw=1, label="Treat all")
    ax[1].axhline(0, color="black", lw=0.8, label="Treat none")
    for k in res:
        ax[1].plot(dca.t, dca[k], color=col[k], lw=1.2, label=NAMES[k])
    ax[1].set_ylim(-0.05, prev + 0.03); ax[1].set_xlabel("Threshold probability"); ax[1].set_ylabel("Net benefit")
    ax[1].set_title("(B) Decision curve, locked test set", fontsize=8); ax[1].legend(fontsize=6, loc="lower left")
    for a in ax: a.tick_params(labelsize=7); a.xaxis.label.set_size(7.5); a.yaxis.label.set_size(7.5)
    fig.tight_layout(); fig.savefig("figures/fig3_threshold_dca.pdf"); fig.savefig("figures/fig3_threshold_dca.png", dpi=200)

    # coefficient figure (as submitted)
    lr = res["LR"]["est"].named_steps["clf"]; coef = pd.Series(lr.coef_[0], index=d.feature_names)
    top = coef.reindex(coef.abs().sort_values(ascending=False).index)[:8][::-1]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.barh(top.index, top.values, color=["#d62728" if v > 0 else "#1f77b4" for v in top.values])
    ax.axvline(0, color="black", lw=0.6); ax.tick_params(labelsize=6.5); ax.set_xlabel("Standardised coefficient (log-odds)", fontsize=7)
    fig.tight_layout(); fig.savefig("figures/fig4_coefficients.pdf"); fig.savefig("figures/fig4_coefficients.png", dpi=200)
    R["coef_top8"] = top[::-1].to_dict()

    json.dump(R, open("results/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: R[k] for k in ("cohort", "repeated", "pooled_cal")}, indent=1, default=str))


if __name__ == "__main__":
    main()
