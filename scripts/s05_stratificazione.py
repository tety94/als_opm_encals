"""Analisi 5: stratificazione della randomizzazione (metodo 29687024).
Trial da 50 a 500 pazienti, 1.000 per dimensione; stesso campione e stessi tempi per tutti gli schemi.
Schemi: semplice, esordio bulbare, strati OPM (O4 × M3 × stato di P, 24 strati), terzili ENCALS;
nella popolazione TRICALS anche MAGNET (profilo ≤ −4,5). Blocchi permutati di 4. Circa 3 minuti."""
import os
import numpy as np
import pandas as pd
from config import CONSOLIDATO, OUT, load_imputations
from opmencals.data import load_cohort
from opmencals.encals import tricals_profile
from opmencals.survival import cox_first, cox_strat

d = load_cohort(CONSOLIDATO)
imp = load_imputations()
lp, ref, tl = imp["lp"], imp["ref"], imp["tl"]
M = lp.shape[0]
cells = d.O4.astype(str) + "|" + d.M3.astype(str) + "|" + d.Pst.fillna("P0").astype(str)
OS = pd.factorize(cells)[0]
BUL = d.bul.values.astype(int)
M2 = (d.M3 == "M2d").values.astype(float)
TRI = tricals_profile(d.age, d.rit, d.dfs, d.fvc, d.bul, d.defn, d.ftd).values
WIN = np.isfinite(TRI) & (TRI > -6) & (TRI < -2)


def randomize(n, strata, rng, block=4):
    trt = np.zeros(n, int)
    if strata is None:
        trt[rng.permutation(n)[:n // 2]] = 1
        return trt
    for k in np.unique(strata):
        idx = np.where(strata == k)[0]
        seq = np.concatenate([rng.permutation([0, 0, 1, 1]) for _ in range(len(idx) // block + 1)])[:len(idx)]
        trt[idx] = seq
    return trt


rows = []
for popname, pool_fn, schemes, seed in [("trial_like", lambda m: tl[m], ["semplice", "bulbare", "OPM", "ENCALS_terzili"], 51),
                                        ("TRICALS", lambda m: WIN, ["semplice", "bulbare", "OPM", "ENCALS_terzili", "MAGNET"], 52)]:
    rng = np.random.default_rng(seed)
    for n in [50, 100, 200, 300, 500]:
        for r in range(1000):
            m = rng.integers(M)
            pool = np.where(pool_fn(m))[0]
            ix = rng.choice(pool, n, replace=False)
            lpi = lp[m][ix]
            terz = np.digitize(lpi, np.quantile(lp[m][pool], [1 / 3, 2 / 3]))
            eta, rho = ref[m][ix, 0], ref[m][ix, 1]
            U0 = rng.random(n)
            for sch in schemes:
                st = {"semplice": None, "bulbare": BUL[ix], "OPM": OS[ix], "ENCALS_terzili": terz,
                      "MAGNET": (TRI[ix] <= -4.5).astype(int)}[sch]
                trt = randomize(n, st, rng)
                sc = np.exp(eta)
                t0 = sc * (-np.log(U0)) ** (1 / rho); e0 = (t0 <= 18).astype(int); t0 = np.minimum(t0, 18)
                t1 = sc * (-np.log(U0) / np.where(trt == 1, 0.75, 1.0)) ** (1 / rho); e1 = (t1 <= 18).astype(int); t1 = np.minimum(t1, 18)
                sv = np.zeros(n, int) if st is None else st
                b0, _ = cox_first(t0, e0, trt[:, None].astype(float))
                bs, ses = cox_strat(t0, e0, trt.astype(float), sv)
                b1, s1 = cox_first(t1, e1, trt[:, None].astype(float))
                b2, s2 = cox_strat(t1, e1, trt.astype(float), sv)
                rows.append(dict(pop=popname, n=n, rep=r, schema=sch,
                                 sd_ENCALS=abs(lpi[trt == 1].mean() - lpi[trt == 0].mean()) / lpi.std(),
                                 sd_eta=abs(eta[trt == 1].mean() - eta[trt == 0].mean()) / eta.std(),
                                 d_bulbare=abs(BUL[ix][trt == 1].mean() - BUL[ix][trt == 0].mean()),
                                 d_M2=abs(M2[ix][trt == 1].mean() - M2[ix][trt == 0].mean()),
                                 logHR_nullo=b0, z_nullo_strat=bs / ses, z_eff_strat=b2 / s2))
        print(popname, n, flush=True)
R = pd.DataFrame(rows)
za = 1.959964
S = R.groupby(["pop", "n", "schema"]).agg(sd_ENCALS=("sd_ENCALS", "mean"), sd_prognosi=("sd_eta", "mean"),
                                          d_bulbare=("d_bulbare", "mean"), d_M2=("d_M2", "mean"),
                                          logHR_nullo_SD=("logHR_nullo", "std"),
                                          tipoI=("z_nullo_strat", lambda x: (np.abs(x) > za).mean()),
                                          potenza=("z_eff_strat", lambda x: (np.abs(x) > za).mean())).reset_index()
S.to_csv(os.path.join(OUT, "a5_stratificazione.csv"), index=False)
print(S.round(3).to_string(index=False))
