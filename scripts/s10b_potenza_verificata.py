"""Potenza verificata: 2.000 trial alla numerosità prevista dallo scenario primario, per ciascuno schema,
con un solo generatore (seme 555) per i quattro schemi in sequenza. Atteso: 0,910, 0,905, 0,911, 0,899."""
import os
import numpy as np
import pandas as pd
from config import OUT, load_imputations
from opmencals.survival import cox_first
from opmencals.simulation import gen_times, standard_adjust, ZA

imp = load_imputations()
tl, ref, M = imp["tl"], imp["ref"], imp["lp"].shape[0]
adj = standard_adjust(imp)
Nprev = {"non_aggiustato": 1573, "ENCALS": 1433, "OPM": 1484, "ENCALS_OPM": 1420}
rng = np.random.default_rng(555)
rows = []
for k, Nk in Nprev.items():
    hit = 0
    for s in range(2000):
        m = rng.integers(M); ix = rng.choice(np.where(tl[m])[0], Nk, replace=True)
        trt = np.zeros(Nk); trt[rng.permutation(Nk)[:Nk // 2]] = 1
        tt = gen_times(ref[m][ix, 0], ref[m][ix, 1], trt, 0.75, rng); ee = (tt <= 18).astype(int); tt = np.minimum(tt, 18)
        Z = adj[k](m, ix); X = trt[:, None] if Z is None else np.c_[trt, Z]
        b, se = cox_first(tt, ee, X); hit += abs(b / se) > ZA
    rows.append(dict(schema=k, N=Nk, potenza=hit / 2000)); print(k, Nk, hit / 2000, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "a10b_potenza_verificata.csv"), index=False)
