"""Analisi 2 e 3: discriminazione (C di Harrell sulla predizione media fra imputazioni, IC bootstrap),
ΔC appaiati, validazione temporale, contributo degli assi OPM oltre ENCALS (LR medio, Holm)."""
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.model_selection import KFold
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from config import CONSOLIDATO, OUT, load_imputations
from opmencals.data import load_cohort, IMPCOLS
from opmencals.imputation import standardized_mi, derive_from_imputed

d = load_cohort(CONSOLIDATO)
imp = load_imputations()
T, E = imp["T"], imp["E"]
n, M = len(T), imp["lp"].shape[0]

# ENCALS + OPM 3.3 combinati, out-of-fold
EO = np.zeros((M, n))
for m in range(M):
    X = pd.DataFrame({"e": imp["lp"][m], "o": imp["opm"][m]})
    for tr, te in KFold(10, shuffle=True, random_state=300 + m).split(X):
        D = X.iloc[tr].copy(); D["_T"], D["_E"] = T[tr], E[tr]
        EO[m, te] = CoxPHFitter().fit(D, "_T", "_E").predict_log_partial_hazard(X.iloc[te]).values

pred = {"ENCALS": imp["lp"].mean(0), "OPM 3.3": imp["opm"].mean(0), "OPM 3.1": imp["opm31"].mean(0),
        "ΔFS": imp["dfsT"].mean(0), "ENCALS-core": imp["core"].mean(0), "ENCALS + OPM 3.3": EO.mean(0)}
rng = np.random.default_rng(21)
boot = [rng.integers(0, n, n) for _ in range(300)]
post = d.anno.values >= 2017
C = lambda p, i: concordance_index(T[i], -p[i], E[i])
rows = []
for k, p in pred.items():
    bs = [C(p, i) for i in boot]
    rows.append(dict(modello=k, C=C(p, np.arange(n)), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                     C_dal_2017=C(p, np.where(post)[0])))
A2 = pd.DataFrame(rows)
print(A2.round(3).to_string(index=False))                      # atteso ENCALS 0,694; OPM 3.3 0,655
for k in ["OPM 3.3", "OPM 3.1", "ΔFS", "ENCALS + OPM 3.3"]:
    f = lambda i: C(pred[k], i) - C(pred["ENCALS"], i)
    bs = [f(i) for i in boot]
    print(f"ΔC {k} - ENCALS: {f(np.arange(n)):.3f} ({np.percentile(bs, 2.5):.3f}; {np.percentile(bs, 97.5):.3f})")
A2.to_csv(os.path.join(OUT, "a2_discriminazione.csv"), index=False)

# Analisi 3: assi OPM oltre ENCALS
def cox_ll(cols):
    D = pd.DataFrame(cols); D["_T"], D["_E"] = T, E
    f = CoxPHFitter().fit(D, "_T", "_E")
    return f.concordance_index_, f.log_likelihood_

Z0 = d[IMPCOLS].astype(float).values
res = []
for m in range(M):
    r = derive_from_imputed(d, standardized_mi(Z0, seed=2000 + m))
    X = r["X33"]
    base = {"enc": imp["lp"][m]}
    O = {c: X[c].values for c in ["O_B", "O_U", "O_R"]}
    Mx = {c: X[c].values for c in ["M1", "M2"]}
    P = {c: X[c].values for c in ["P1", "P1ln", "P0ln"]}
    res.append({k: cox_ll(v) for k, v in [("E", base), ("E+O", base | O), ("E+M", base | Mx), ("E+P", base | P),
                                         ("E+O+M+P", base | O | Mx | P)]})
out = []
for lab, gdl in [("E+O", 3), ("E+M", 2), ("E+P", 3), ("E+O+M+P", 8)]:
    LR = np.mean([2 * (r[lab][1] - r["E"][1]) for r in res])
    dC = np.mean([r[lab][0] - r["E"][0] for r in res])
    out.append(dict(modello=lab, LR=LR, gdl=gdl, p=chi2.sf(LR, gdl), dC=dC))
A3 = pd.DataFrame(out)
A3["p_Holm"] = np.minimum(1, A3.p * np.array([3, 3, 3, 1]))
print(A3.to_string(index=False))                               # atteso LR P 156,9; O+M+P 223,3
A3.to_csv(os.path.join(OUT, "a3_assi_oltre_encals.csv"), index=False)
