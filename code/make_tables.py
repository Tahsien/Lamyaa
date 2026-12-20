import json, pandas as pd
R = json.load(open("results/results.json")); P, CI, D = R["point"], R["ci"], R["diff_ci"]
S = pd.read_csv("results/repeated_splits_summary.csv", index_col=0)
N = {"LR": "Logistic regression", "RF": "Random forest", "SVM": "RBF SVM"}
best = R["repeated"]["best_auc_counts"]; bestb = R["repeated"]["best_brier_counts"]
pc = lambda x: f"{100*x:.1f}"
def ci3(lo, hi): return f"{lo:.3f}--{hi:.3f}"
rows = []
for k in ["LR", "RF", "SVM"]:
    p, c, t = P[k], CI[k], P[k]["t50"]
    rows.append(f"{N[k]} & {p['auc']:.3f} ({ci3(*c['auc'])}) & {p['brier']:.4f} ({c['brier'][0]:.4f}--{c['brier'][1]:.4f}) & "
                f"{pc(p['sens'])} ({pc(c['sens'][0])}--{pc(c['sens'][1])}) & {pc(p['spec'])} ({pc(c['spec'][0])}--{pc(c['spec'][1])}) & "
                f"{t['TP']}/{t['FN']}/{t['TN']}/{t['FP']} \\\\")
rows2 = []
for k in ["LR", "RF", "SVM"]:
    s = S.loc[k]
    rows2.append(f"{N[k]} & {s.auc_mean:.3f} ({s.auc_q025:.3f}--{s.auc_q975:.3f}) & {s.brier_mean:.4f} ({s.brier_q025:.4f}--{s.brier_q975:.4f}) & "
                 f"{pc(s.sens_mean)} ({pc(s.sens_q025)}--{pc(s.sens_q975)}) & {pc(s.spec_mean)} ({pc(s.spec_q025)}--{pc(s.spec_q975)}) & "
                 f"{s.FN_mean:.1f}/{s.FP_mean:.1f} & {best.get(k,0)}/{bestb.get(k,0)} \\\\")
t1 = r"""\begin{table*}[!t]
\caption{Held-out performance at $t=0.50$: locked split with bootstrap 95\% CIs, and stability over 100 repeated re-tuned splits}
\label{tab:perf}
\centering\footnotesize
\begin{tabular}{@{}lccccc@{}}
\toprule
\multicolumn{6}{@{}l}{\textit{(a) Locked test set ($n=171$; 64 malignant). Point estimate (stratified bootstrap 95\% CI, 2,000 resamples)}}\\
Model & ROC-AUC & Brier score & Sensitivity (\%) & Specificity (\%) & TP/FN/TN/FP \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
\multicolumn{7}{@{}l}{\textit{(b) 100 repeated stratified 70/30 splits with full re-tuning. Mean (2.5th--97.5th percentile)}}\\
Model & ROC-AUC & Brier score & Sensitivity (\%) & Specificity (\%) & Mean FN/FP & Best AUC/Brier \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}

\vspace{2pt}\parbox{\textwidth}{\scriptsize Sensitivity and specificity use malignant as the positive class. Best AUC/Brier: number of the 100 repeats in which the model had the highest ROC-AUC / lowest Brier score.}
\end{table*}
"""
open("paper/tab_perf.tex", "w").write(t1)

def dfmt(d, scale=1, dec=4):
    return f"{d['est']*scale:+.{dec}f} ({d['lo']*scale:+.{dec}f}, {d['hi']*scale:+.{dec}f})".replace("+", "$+$").replace("-", "$-$")
t2 = r"""\begin{table}[!t]
\caption{Paired bootstrap differences from logistic regression on the locked test set}
\label{tab:diff}
\centering\scriptsize
\begin{tabular}{@{}lcc@{}}
\toprule
Metric & SVM $-$ LR (95\% CI) & RF $-$ LR (95\% CI) \\
\midrule
ROC-AUC & """ + dfmt(D["SVM-LR"]["auc"]) + " & " + dfmt(D["RF-LR"]["auc"]) + r""" \\
Brier score & """ + dfmt(D["SVM-LR"]["brier"]) + " & " + dfmt(D["RF-LR"]["brier"]) + r""" \\
Sensitivity (pp) & """ + dfmt(D["SVM-LR"]["sens"], 100, 1) + " & " + dfmt(D["RF-LR"]["sens"], 100, 1) + r""" \\
Specificity (pp) & """ + dfmt(D["SVM-LR"]["spec"], 100, 1) + " & " + dfmt(D["RF-LR"]["spec"], 100, 1) + r""" \\
\bottomrule
\end{tabular}

\vspace{2pt}\parbox{\columnwidth}{\scriptsize Same 2,000 stratified resamples for all models (seed 50); pp = percentage points; for the Brier score, negative favours the comparator.}
\end{table}
"""
open("paper/tab_diff.tex", "w").write(t2)

th = R["lr_threshold_summary"]
rows3 = []
for t in ["0.5", "0.3", "0.2", "0.1"]:
    x = th[t]; FN, FP = int(x["FN"]), int(x["FP"]); TP, TN = 64 - FN, 107 - FP
    ppv, npv = TP / (TP + FP), TN / (TN + FN)
    lab = {"0.5": "0.50 (default)", "0.3": "0.30", "0.2": "0.20 (illustrative)", "0.1": "0.10"}[t]
    rows3.append(f"{lab} & {TP} & {FN} & {TN} & {FP} & {pc(x['sens'])} & {pc(x['spec'])} & {pc(ppv)} & {pc(npv)} \\\\")
t3 = r"""\begin{table}[!t]
\caption{Logistic-regression error profile at selected thresholds}
\label{tab:thr}
\centering\footnotesize\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
Threshold & TP & FN & TN & FP & Sens. & Spec. & PPV & NPV \\
\midrule
""" + "\n".join(rows3) + r"""
\bottomrule
\end{tabular}

\vspace{2pt}\parbox{\columnwidth}{\scriptsize Locked test set ($n=171$; 64 malignant, 107 benign); percentages. PPV and NPV depend on the 37.4\% malignant prevalence of this sample. The full curve is shown in Fig.~\ref{fig:thr}(A).}
\end{table}
"""
open("paper/tab_thr.tex", "w").write(t3)
print(t1, t2, t3)
