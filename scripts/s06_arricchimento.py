"""Analisi 6: arricchimento a parità di quota esclusa (metodo 30626653).
A ogni ripetizione la trial-like è divisa in due metà: soglie dalla metà di training, trial dalla metà di test.
Strategie: nessuna; ENCALS e OPM 10/20/30%; criterio O2p (EJN); ENCALS alla stessa quota di O2p.
3.000 trial per strategia, HR 0,75, 18 mesi. Circa 2 minuti."""
import os
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from config import CONSOLIDATO, OUT, load_imputations
from opmencals.data import load_cohort
from opmencals.survival import cox_first
from opmencals.simulation import gen_times, n_required

d = load_cohort(CONSOLIDATO)
imp = load_imputations()
lp, opm, ref, tl, T, E = imp["lp"], imp["opm"], imp["ref"], imp["tl"], imp["T"], imp["E"]
O2P = d.o2p.values.astype(bool)
M = lp.shape[0]
STRAT = ["nessuna", "ENC10", "ENC20", "ENC30", "OPM10", "OPM20", "OPM30", "O2p", "ENC_pari_O2p"]


def included(name, train, test, m):
    if name == "nessuna":
        return np.ones(len(test), bool)
    if name[:3] in ("ENC", "OPM") and name[3:].isdigit():
        sc = lp[m] if name.startswith("ENC") else opm[m]
        return sc[test] > np.quantile(sc[train], int(name[3:]) / 100)
    if name == "O2p":
        return ~O2P[test]
    thr = np.quantile(lp[m][train], O2P[train].mean())
    return lp[m][test] > thr


rng = np.random.default_rng(606)
rows = []
for s in range(3000):
    m = rng.integers(M)
    pool = np.where(tl[m])[0]
    perm = rng.permutation(pool)
    h = len(pool) // 2
    train, test = perm[:h], perm[h:]
    rng.random(len(pool))                     # mantiene la sequenza casuale del calcolo originale
    for st in STRAT:
        inc = test[included(st, train, test, m)]
        ix = rng.choice(inc, 500, replace=len(inc) < 500)
        trt = np.zeros(500); trt[rng.permutation(500)[:250]] = 1
        tt = ref[m][ix, 0]
        tt = np.exp(tt) * (-np.log(rng.random(500)) / np.where(trt == 1, 0.75, 1.0)) ** (1 / ref[m][ix, 1])
        ee = (tt <= 18).astype(int); tt = np.minimum(tt, 18)
        z = {}
        for k, X in [("non", trt[:, None]), ("ENC", np.c_[trt, lp[m][ix]]), ("OPM", np.c_[trt, opm[m][ix]])]:
            b, se = cox_first(tt, ee, X); z[k] = b / se
        rows.append(dict(sim=s, strategia=st, quota_esclusa=1 - len(inc) / len(test), eventi=ee.sum(), **{"z_" + k: v for k, v in z.items()}))
R = pd.DataFrame(rows)
S = []
for st, g in R.groupby("strategia", sort=False):
    q = g.quota_esclusa.mean()
    rec = dict(strategia=st, quota_esclusa=q, eventi=g.eventi.mean(), **{f"N90_{k}": n_required(g["z_" + k]) for k in ["non", "ENC", "OPM"]})
    rec["screening_agg_ENCALS"] = rec["N90_ENC"] / (1 - q)
    S.append(rec)
S = pd.DataFrame(S)
print(S.round(1).to_string(index=False))

# rappresentatività sulla trial-like intera (medie sulle imputazioni)
rep = []
for st in STRAT[1:]:
    acc = []
    for m in range(M):
        pool = np.where(tl[m])[0]
        if st == "O2p":
            exc = O2P[pool]
        else:
            sc = (lp if st.startswith("ENC") else opm)[m][pool]
            q = O2P[pool].mean() if st == "ENC_pari_O2p" else int(st[3:]) / 100
            exc = sc <= np.quantile(sc, q)
        ex, inc = pool[exc], pool[~exc]
        km = lambda i: KaplanMeierFitter().fit(T[i], E[i]).median_survival_time_
        acc.append([exc.mean(), d.age.values[ex].mean(), d.age.values[inc].mean(), d.bul.values[ex].mean(), d.bul.values[inc].mean(), km(ex), km(inc)])
    rep.append([st] + list(np.mean(acc, 0)))
Rp = pd.DataFrame(rep, columns=["strategia", "quota", "eta_esclusi", "eta_inclusi", "bulbari_esclusi", "bulbari_inclusi", "mediana_esclusi", "mediana_inclusi"])
print(Rp.round(2).to_string(index=False))
S.to_csv(os.path.join(OUT, "a6_arricchimento.csv"), index=False)
Rp.to_csv(os.path.join(OUT, "a6_rappresentativita.csv"), index=False)
