"""Analisi 9 (descrittiva): log NfL (standardizzato per piattaforma), log pTau-181 e log pTau-217 contro
gli assi O, M e P, un asse per volta, aggiustati per età, sesso e log ritardo; FDR di Benjamini-Hochberg su 9 test.
Riferimenti: esordio bulbare, M0, P0."""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from config import CONSOLIDATO, OUT
from opmencals.data import load_cohort, nfl_standardized

d = load_cohort(CONSOLIDATO)
bio = {"log NfL (z)": nfl_standardized(d), "log pTau-181": np.log(d.pTAU181.astype(float)).values,
       "log pTau-217": np.log(d.pTAU217.astype(float)).values}
cov = pd.DataFrame({"age": d.age, "sex": d.sex, "logrit": d.logrit})
axes = {"O": pd.get_dummies(d.O4, prefix="O", drop_first=True).astype(float),
        "M": pd.get_dummies(d.M3, prefix="M", drop_first=True).astype(float),
        "P": pd.DataFrame({"P1": (d.Pst == "P1").astype(float)}).where(d.Pst.notna())}
rows = []
for bn, y in bio.items():
    for an, A in axes.items():
        X = pd.concat([cov, A], axis=1)
        mk = np.isfinite(y) & X.notna().all(1).values
        f = sm.OLS(y[mk], sm.add_constant(X[mk])).fit()
        p = float(f.f_test(", ".join(f"{c} = 0" for c in A.columns)).pvalue)
        rows.append(dict(biomarcatore=bn, asse=an, n=int(mk.sum()), effetti="; ".join(f"{c} {f.params[c]:+.2f}" for c in A.columns), p=p))
R = pd.DataFrame(rows)
R["p_FDR"] = multipletests(R.p, method="fdr_bh")[1]
print(R.to_string(index=False))
R.to_csv(os.path.join(OUT, "a9_biomarcatori.csv"), index=False)
