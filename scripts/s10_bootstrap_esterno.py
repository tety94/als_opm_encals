"""Consolidamento dello scenario primario.

1. Bootstrap esterno: 200 ricampionamenti dei pazienti; per ciascuno si ristima il modello di riferimento
   (Weibull con ENCALS, punteggio OPM, spline dell'età, sesso) e si simulano 1.000 trial.
   I punteggi ENCALS e OPM non sono ristimati dentro il bootstrap.
2. La potenza verificata è in s10b_potenza_verificata.py.
Circa 20 minuti."""
import os
import numpy as np
import pandas as pd
from lifelines import WeibullAFTFitter
from config import CONSOLIDATO, OUT, load_imputations
from opmencals.data import load_cohort
from opmencals.survival import cox_first
from opmencals.simulation import gen_times, simulate, standard_adjust, power, ZA, ZB90

d = load_cohort(CONSOLIDATO)
imp = load_imputations()
lp, opm, tl, T, E = imp["lp"], imp["opm"], imp["tl"], imp["T"], imp["E"]
M, n = lp.shape
rng = np.random.default_rng(10101)
cols = ["lp", "opm", "a1", "a2", "sex"]
rows = []
for b in range(200):
    m = b % M
    ib = rng.integers(0, n, n)
    D = pd.DataFrame({"lp": lp[m][ib], "opm": opm[m][ib], "a1": d.a1.values[ib], "a2": d.a2.values[ib], "sex": d.sex.values[ib],
                      "T": np.maximum(T[ib], 1e-3), "E": E[ib]})
    f = WeibullAFTFitter().fit(D, "T", "E")
    be = f.params_["lambda_"]
    eta = be["Intercept"] + D[cols].values @ be[cols].values
    rho = np.exp(f.params_["rho_"]["Intercept"])
    pool = np.where(tl[m][ib])[0]
    L_, O_ = lp[m][ib], opm[m][ib]
    Z = {k: [] for k in ["non", "E", "O", "EO"]}
    for s in range(1000):
        ix = rng.choice(pool, 500, replace=False)
        trt = np.zeros(500); trt[rng.permutation(500)[:250]] = 1
        tt = gen_times(eta[ix], np.full(500, rho), trt, 0.75, rng)
        ee = (tt <= 18).astype(int); tt = np.minimum(tt, 18)
        for k, Zc in [("non", None), ("E", L_[ix]), ("O", O_[ix]), ("EO", np.c_[L_[ix], O_[ix]])]:
            X = trt[:, None] if Zc is None else np.c_[trt, Zc]
            bb, se = cox_first(tt, ee, X); Z[k].append(-bb / se)
    N = {k: 500 * ((ZA + ZB90) / np.nanmean(v)) ** 2 for k, v in Z.items()}
    rows.append(dict(boot=b, G_add=100 * (1 - N["EO"] / N["E"]), G_OPM=100 * (1 - N["O"] / N["E"]),
                     ENCALS_vs_non=100 * (1 - N["E"] / N["non"]), OPM_vs_non=100 * (1 - N["O"] / N["non"])))
    if b % 20 == 19:
        print(b + 1, "ricampionamenti", flush=True)
B = pd.DataFrame(rows)
B.to_csv(os.path.join(OUT, "a10_bootstrap_esterno.csv"), index=False)
for c in ["G_add", "G_OPM", "ENCALS_vs_non", "OPM_vs_non"]:
    print(c, "mediana e IC 95%:", np.round(np.percentile(B[c], [50, 2.5, 97.5]), 1))   # atteso G_add 0,7 (0,0-1,9); G_OPM -4,8 (-7,4; -2,2)

