"""Analisi 7 e 8: endpoint funzionali con e senza NfL; discriminazione e simulazione con NfL.

Composito tipo CAFS e ALSFRS-R a 12 mesi: 20 imputazioni (seme 500 + m), trial-like, IC bootstrap sui pazienti.
Pendenza: modello misto a 6, 12, 18 mesi (3 imputazioni), IC a 18 mesi con 40 ricampionamenti (imputazione 1).
Scenari: NfL imputato; solo pazienti con NfL misurato. Circa 20 minuti (soprattutto la pendenza)."""
import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter
from config import CONSOLIDATO, LONGITUDINALE, OUT, load_imputations
from opmencals.data import load_cohort, load_visits
from opmencals.functional import alsfrs12, impute_functional, resid_var, saving, cafs_rank, slope_variance, slope_data
from opmencals.simulation import simulate, gain

d = load_cohort(CONSOLIDATO)
imp = load_imputations()
V = load_visits(LONGITUDINALE, d)
lp, opm, core, dfsT, zn, tl, T, E = (imp[k] for k in ["lp", "opm", "core", "dfsT", "znfl", "tl", "T", "E"])
obs = np.isfinite(imp["znfl_obs"])
M = lp.shape[0]
A12, lastv, dead12, base = alsfrs12(d, V)

SETS = {"E": lambda m: lp[m], "O": lambda m: opm[m], "core": lambda m: core[m], "DFS": lambda m: dfsT[m], "N": lambda m: zn[m],
        "EO": lambda m: np.c_[lp[m], opm[m]], "EN": lambda m: np.c_[lp[m], zn[m]], "ON": lambda m: np.c_[opm[m], zn[m]],
        "EON": lambda m: np.c_[lp[m], opm[m], zn[m]], "DFSN": lambda m: np.c_[dfsT[m], zn[m]]}
CMP = [("ENCALS sul rif.", "E", "rif"), ("OPM sul rif.", "O", "rif"), ("G_add", "EO", "E"), ("G_OPM", "O", "E"),
       ("ENCALS-core al posto di ENCALS", "core", "E"), ("ΔFS al posto di ENCALS", "DFS", "E"),
       ("NfL oltre ENCALS", "EN", "E"), ("OPM + NfL contro ENCALS + NfL", "ON", "EN"),
       ("OPM oltre ENCALS + NfL", "EON", "EN"), ("ΔFS + NfL contro ENCALS + NfL", "DFSN", "EN")]

stores = [impute_functional(d, A12, lastv, dead12, base, lp[m], opm[m], seed=500 + m) for m in range(M)]


def fstats(m, idx, mask):
    cafs_raw, a12wa, b0 = stores[m]
    t = (tl[m] & mask)[idx]
    cafs = cafs_rank(cafs_raw[idx][t]); y = a12wa[idx][t]; bb = b0[idx][t]
    r = {"CAFS_rif": resid_var(cafs), "A12_rif": resid_var(y, bb)}
    for k, f in SETS.items():
        X = f(m)[idx][t]
        r["CAFS_" + k] = resid_var(cafs, X); r["A12_" + k] = resid_var(y, np.c_[bb, X])
    return r


def summarize(stats):
    Q = pd.DataFrame(stats).mean()
    return {(ep, lab): saving(Q[f"{ep}_{a}"], Q[f"{ep}_rif"] if b == "rif" else Q[f"{ep}_{b}"]) for ep in ["CAFS", "A12"] for lab, a, b in CMP}


rows = []
rng = np.random.default_rng(12)
n = len(T)
for scen, mask in [("NfL imputato", np.ones(n, bool)), ("NfL misurato", obs)]:
    pt = summarize([fstats(m, np.arange(n), mask) for m in range(M)])
    bs = pd.DataFrame([summarize([fstats(m, rng.integers(0, n, n), mask)]) for m in range(10) for _ in range(50)])
    for k, v in pt.items():
        rows.append(dict(scenario=scen, endpoint=k[0], confronto=k[1], stima=v, lo=np.percentile(bs[k], 2.5), hi=np.percentile(bs[k], 97.5)))
F = pd.DataFrame(rows)
F.to_csv(os.path.join(OUT, "a7_funzionale.csv"), index=False)
print(F.round(1).to_string(index=False))

# pendenza
FORM = {"non": "ALSFRS_TOT ~ t", "E": "ALSFRS_TOT ~ t*lp", "O": "ALSFRS_TOT ~ t*opm", "EO": "ALSFRS_TOT ~ t*lp + t*opm",
        "DFS": "ALSFRS_TOT ~ t*dfsx", "EN": "ALSFRS_TOT ~ t*lp + t*nfl", "ON": "ALSFRS_TOT ~ t*opm + t*nfl",
        "EON": "ALSFRS_TOT ~ t*lp + t*opm + t*nfl", "DFSN": "ALSFRS_TOT ~ t*dfsx + t*nfl"}
rows = []
for scen, mask, ms in [("NfL imputato", np.ones(n, bool), [0, 1, 2]), ("NfL misurato", obs, [0])]:
    for hor in [6, 12, 18]:
        for m in ms:
            W = slope_data(V, d, tl[m] & mask, hor, {"lp": lp[m], "opm": opm[m], "dfsx": dfsT[m], "nfl": zn[m]})
            rows.append(dict(scenario=scen, orizzonte=hor, m=m, pazienti=W.pid.nunique(), **{k: slope_variance(W, f, hor) for k, f in FORM.items()}))
SL = pd.DataFrame(rows).groupby(["scenario", "orizzonte"]).mean(numeric_only=True)
g = lambda a, b: 100 * (1 - SL[a] / SL[b])
tab = pd.DataFrame({"ENCALS vs non": g("E", "non"), "OPM vs non": g("O", "non"), "G_add": g("EO", "E"), "G_OPM": g("O", "E"),
                    "ΔFS vs ENCALS": g("DFS", "E"), "ENCALS+NfL vs non": g("EN", "non"), "NfL oltre ENCALS": g("EN", "E"),
                    "OPM+NfL vs ENCALS+NfL": g("ON", "EN"), "OPM oltre ENCALS+NfL": g("EON", "EN"), "ΔFS+NfL vs ENCALS+NfL": g("DFSN", "EN")})
print(tab.round(1).T.to_string())
tab.to_csv(os.path.join(OUT, "a7_pendenza.csv"))
bsr = []
for b in range(40):
    W = slope_data(V, d, tl[0], 18, {"lp": lp[0], "opm": opm[0]}, boot_seed=9000 + b)
    bsr.append({k: slope_variance(W, FORM[k], 18) for k in ["non", "E", "O", "EO"]})
B = pd.DataFrame(bsr)
PB = []
for lab, a, b in [("ENCALS vs non", "E", "non"), ("OPM vs non", "O", "non"), ("G_add", "EO", "E"), ("G_OPM", "O", "E")]:
    q = np.percentile(100 * (1 - B[a] / B[b]), [2.5, 50, 97.5])
    print("pendenza 18 mesi", lab, np.round(q, 1))
    PB.append(dict(confronto=lab, lo=q[0], mediana=q[1], hi=q[2]))
pd.DataFrame(PB).to_csv(os.path.join(OUT, "a7_pendenza_18m_IC.csv"), index=False)

# sopravvivenza con NfL: discriminazione (C apparente media) e simulazione
def coxC(cols, mask):
    D = pd.DataFrame(cols); D["_T"], D["_E"] = T, E
    return CoxPHFitter().fit(D[mask], "_T", "_E").concordance_index_
CR = []
for scen, mask in [("NfL imputato", np.ones(n, bool)), ("NfL misurato", obs), ("senza Novara", (d.nov.values == 0) | obs)]:
    c = {k: np.mean([coxC(v(m), mask) for m in range(M)]) for k, v in
         {"ENCALS": lambda m: {"e": lp[m]}, "OPM": lambda m: {"o": opm[m]}, "ENCALS+NfL": lambda m: {"e": lp[m], "n": zn[m]},
          "OPM+NfL": lambda m: {"o": opm[m], "n": zn[m]}, "ΔFS+NfL": lambda m: {"d": dfsT[m], "n": zn[m]}}.items()}
    print("C", scen, {k: round(v, 3) for k, v in c.items()})
    CR.append(dict(scenario=scen, **c))
pd.DataFrame(CR).to_csv(os.path.join(OUT, "a8_C_con_NfL.csv"), index=False)
refZ = np.zeros_like(imp["ref"])
for m in range(M):
    D = pd.DataFrame({"lp": lp[m], "opm": opm[m], "a1": d.a1, "a2": d.a2, "sex": d.sex, "nfl": zn[m], "T": np.maximum(T, 1e-3), "E": E})
    f = WeibullAFTFitter().fit(D, "T", "E"); b = f.params_["lambda_"]; cols = ["lp", "opm", "a1", "a2", "sex", "nfl"]
    refZ[m, :, 0] = b["Intercept"] + D[cols].values @ b[cols].values; refZ[m, :, 1] = np.exp(f.params_["rho_"]["Intercept"])
adj = {"non": lambda m, ix: None, "E": lambda m, ix: lp[m][ix], "O": lambda m, ix: opm[m][ix],
       "EN": lambda m, ix: np.c_[lp[m][ix], zn[m][ix]], "ON": lambda m, ix: np.c_[opm[m][ix], zn[m][ix]],
       "EON": lambda m, ix: np.c_[lp[m][ix], opm[m][ix], zn[m][ix]], "EO": lambda m, ix: np.c_[lp[m][ix], opm[m][ix]]}
R = simulate(imp, adj, lambda m: tl[m], n_sim=3000, seed=808, ref=refZ, rmst=False)
GS = []
for lab, a, b in [("NfL oltre ENCALS", "EN", "E"), ("G_add", "EO", "E"), ("OPM + NfL contro ENCALS + NfL", "ON", "EN"), ("OPM oltre ENCALS + NfL", "EON", "EN")]:
    g = gain(R, a, b, n_boot=1000)
    print("sopravvivenza", lab, np.round(g, 1))
    GS.append(dict(confronto=lab, stima=g[0], lo=g[1], hi=g[2]))
pd.DataFrame(GS).to_csv(os.path.join(OUT, "a8_simulazione_NfL.csv"), index=False)
