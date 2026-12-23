"""Sensibilità sulla gestione dei dati mancanti (scenario primario, 3.000 trial).
1. Casi completi: tutti gli ingredienti ENCALS e lo stato di P osservati (1.515 pazienti).
2. Imputazione k-nearest neighbours (10 vicini, distanze pesate sull'informazione mutua di ogni variabile con il
   rischio cumulato; approssimazione del metodo di 32819346), una sola imputazione."""
import os
import json
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.feature_selection import mutual_info_regression
from lifelines.utils import concordance_index
from config import CONSOLIDATO, OUT
from opmencals.data import load_cohort, IMPCOLS
from opmencals.imputation import derive_from_imputed, oof_cox, reference_model
from opmencals.simulation import simulate, gain

d = load_cohort(CONSOLIDATO)
T, E = d["T"].values, d.ev.values.astype(float)
Z0 = d[IMPCOLS].astype(float).values
ci = {c: i for i, c in enumerate(IMPCOLS)}
RES = {}


def run(label, Zi, mask, seed_oof, seed_sim):
    r = derive_from_imputed(d, Zi)
    opm = oof_cox(r["X33"], T, E, seed=seed_oof, mask=mask)
    eta, rho = reference_model(r["X33"], r["lp"], d, T, E, mask=mask)
    one = {"lp": r["lp"][None], "opm": np.nan_to_num(opm)[None], "ref": np.c_[eta, np.full(len(eta), rho)][None]}
    adj = {"non": lambda m, ix: None, "E": lambda m, ix: one["lp"][0][ix], "O": lambda m, ix: one["opm"][0][ix],
           "EO": lambda m, ix: np.c_[one["lp"][0][ix], one["opm"][0][ix]]}
    pool = mask & r["tl"]
    R = simulate(one, adj, lambda m: pool, n_sim=3000, seed=seed_sim, rmst=False)
    RES[label] = dict(n=int(mask.sum()), pool=int(pool.sum()),
                      C_ENCALS=concordance_index(T[mask], -r["lp"][mask], E[mask]),
                      C_OPM=concordance_index(T[mask], -opm[mask], E[mask]),
                      **{lab: [round(x, 1) for x in gain(R, a, b, n_boot=1000)] for lab, a, b in
                         [("G_add", "EO", "E"), ("G_OPM", "O", "E"), ("ENCALS_vs_non", "E", "non"), ("OPM_vs_non", "O", "non")]})
    print(label, RES[label], flush=True)


need = ["dfs", "fvc", "defn", "ftd", "c9", "P1", "logn", "age", "bul"]
cc = np.all(np.isfinite(Z0[:, [ci[c] for c in need]]), axis=1)
run("casi completi", Z0.copy(), cc, 7, 41)

mu, sd = np.nanmean(Z0, 0), np.nanstd(Z0, 0)
Zs = (Z0 - mu) / sd
ok = np.all(np.isfinite(Z0), axis=1)
jH = ci["H"]
w = np.array([mutual_info_regression(Zs[ok][:, [j]], Z0[ok, jH], random_state=0)[0] if j != jH else np.nan for j in range(Z0.shape[1])])
w[jH] = np.nanmax(w); w = np.maximum(w, 0.02 * np.nanmax(w)); w = w / w.max()
Zk = KNNImputer(n_neighbors=10, weights="distance").fit_transform(Zs * np.sqrt(w)) / np.sqrt(w) * sd + mu
run("kNN pesato sull'informazione mutua", Zk, np.ones(len(T), bool), 8, 42)
json.dump(RES, open(os.path.join(OUT, "a12_dati_mancanti.json"), "w"), indent=1, default=float)
