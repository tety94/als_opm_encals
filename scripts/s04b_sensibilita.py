"""Sensibilità dell'analisi 4 (HR 0,75, 18 mesi salvo indicazione). Circa 25 minuti.

1. Popolazioni e covariate alternative (4.000 trial per popolazione, semi 9000 + k):
   trial-like; criteri 39270623 (esordio < 36 mesi, FVC ≥ 50%, senza ALS-FTD; mancanti ammessi);
   trial-like solo Torino; trial-like dal 2017. Covariate: OPM 3.1, ENCALS-core e combinazioni.
2. Popolazione TRICALS (profilo fra −6 e −2), modello di riferimento principale (5.000 trial, semi 16 e 17).
3. Modello di riferimento con NfL (log NfL grezzo, imputato su variabili standardizzate, seme 1000 + m) e controllo
   ristimato senza NfL (5.000 trial, semi 11-15).
4. Endpoint di ENCALS con NIV > 23 ore (item 12 = 1; regola del 02/11/2026), 4.000 trial per scenario,
   un solo generatore (seme 4242)."""
import os
import numpy as np
import pandas as pd
from lifelines import WeibullAFTFitter
from config import CONSOLIDATO, LONGITUDINALE, OUT, load_imputations
from opmencals.data import load_cohort, MESE
from opmencals.encals import tricals_profile
from opmencals.imputation import standardized_mi
from opmencals.simulation import simulate, standard_adjust, gain

d = load_cohort(CONSOLIDATO)
imp = load_imputations()
T, E = imp["T"], imp["E"]
lp, opm, core, opm31, tl, ref = imp["lp"], imp["opm"], imp["core"], imp["opm31"], imp["tl"], imp["ref"]
M = lp.shape[0]
res = []
PAIRS = [("G_add", "ENCALS_OPM", "ENCALS"), ("G_OPM", "OPM", "ENCALS"), ("G_OPM31", "OPM31", "ENCALS"),
         ("ENCALS_core vs ENCALS", "ENCALS_core", "ENCALS"), ("G_add OPM 3.1", "ENCALS_OPM31", "ENCALS"),
         ("ENCALS vs non", "ENCALS", "non_aggiustato"), ("OPM vs non", "OPM", "non_aggiustato")]


def report(R, label):
    for lab, a, b in PAIRS:
        if "z_" + a in R and "z_" + b in R:
            g = gain(R, a, b)
            res.append(dict(analisi=label, confronto=lab, stima=g[0], lo=g[1], hi=g[2], eventi=R.eventi.mean()))


def masks(d):
    crit = ((d.rit < 36) & ((d.fvc >= 50) | d.fvc.isna()) & (d.ftd != 1)).values
    tri = tricals_profile(d.age, d.rit, d.dfs, d.fvc, d.bul, d.defn, d.ftd).values
    return crit, (d.nov.values == 0), (d.anno.values >= 2017), np.isfinite(tri) & (tri > -6) & (tri < -2)


CRIT, TORINO, DAL2017, WIN = masks(d)

# 1. popolazioni e covariate alternative
adj = standard_adjust(imp, {"OPM31": lambda m, ix: opm31[m][ix], "ENCALS_core": lambda m, ix: core[m][ix],
                            "ENCALS_OPM31": lambda m, ix: np.c_[lp[m][ix], opm31[m][ix]],
                            "core_OPM": lambda m, ix: np.c_[core[m][ix], opm[m][ix]]})
POOLS = {"trial-like": lambda m: tl[m], "criteri 39270623": lambda m: CRIT,
         "trial-like Torino": lambda m: tl[m] & TORINO, "trial-like dal 2017": lambda m: tl[m] & DAL2017}
for k, (name, pool) in enumerate(POOLS.items()):
    report(simulate(imp, adj, pool, n_sim=4000, seed=9000 + k, rmst=False), name)
    print(name, "fatto", flush=True)

# 2. TRICALS
report(simulate(imp, standard_adjust(imp), lambda m: WIN, n_sim=5000, seed=16), "TRICALS")
print("TRICALS fatto", flush=True)


def weibull_ref(cols_data, Tt, Et):
    D = pd.DataFrame(cols_data); cols = list(D.columns)
    D["T"], D["E"] = np.maximum(Tt, 1e-3), Et
    f = WeibullAFTFitter().fit(D, "T", "E")
    b = f.params_["lambda_"]
    return b["Intercept"] + D[cols].values @ b[cols].values, np.exp(f.params_["rho_"]["Intercept"])


# 3. riferimento con NfL
zn = np.log(d.NfL.astype(float)).values      # log NfL grezzo, come nell'analisi originale
X0 = np.c_[d.a1, d.a2, d.sex, E, d.H, d.anno, d.nov]
refN, refB = np.zeros_like(ref), np.zeros_like(ref)
for m in range(M):
    ln = standardized_mi(np.c_[zn, lp[m], opm[m], X0], seed=1000 + m)[:, 0]
    base = {"lp": lp[m], "opm": opm[m], "a1": d.a1.values, "a2": d.a2.values, "sex": d.sex.values}
    refB[m, :, 0], refB[m, :, 1] = weibull_ref(base, T, E)
    refN[m, :, 0], refN[m, :, 1] = weibull_ref({**base, "lognfl": ln}, T, E)
report(simulate(imp, standard_adjust(imp), lambda m: tl[m], n_sim=5000, seed=11, ref=refN), "riferimento con NfL")
report(simulate(imp, standard_adjust(imp), lambda m: tl[m], n_sim=5000, seed=15, ref=refB), "riferimento ristimato senza NfL")
print("NfL fatto", flush=True)


# 4. endpoint con NIV
def niv_times(d, longitudinale):
    """Mesi dalla diagnosi alla NIV > 23 ore: prima visita con item 12 ≤ 1, data a metà fra quella visita e la
    precedente; un salto diretto a 0 da > 1 vale come tracheostomia ed è già nell'endpoint."""
    L = pd.read_excel(longitudinale, sheet_name="Sheet1", usecols=["CODICE", "date vis 1", "ALSFRS1_12"]).dropna()
    L["date vis 1"] = pd.to_datetime(L["date vis 1"], errors="coerce")
    L = L.dropna().sort_values(["CODICE", "date vis 1"])
    dmap = dict(zip(d.COD_PARALS, d.DD))
    niv = {}
    for c, g in L[L.CODICE.isin(dmap)].groupby("CODICE"):
        g = g.reset_index(drop=True)
        hit = g.index[g.ALSFRS1_12 <= 1]
        if len(hit) == 0:
            continue
        k = hit[0]
        if g.loc[k, "ALSFRS1_12"] == 0 and k > 0 and g.loc[k - 1, "ALSFRS1_12"] > 1:
            continue
        dt = g.loc[k, "date vis 1"] if k == 0 else g.loc[k - 1, "date vis 1"] + (g.loc[k, "date vis 1"] - g.loc[k - 1, "date vis 1"]) / 2
        niv[c] = (dt - dmap[c]).days / MESE
    return np.array([niv.get(c, np.nan) for c in d.COD_PARALS])


tn = niv_times(d, LONGITUDINALE)
first = np.isfinite(tn) & (tn < T)
Tn, En = np.where(first, np.maximum(tn, 0.03), T), np.where(first, 1, E)
print("NIV come primo evento:", int(first.sum()))
refV = np.zeros_like(ref)
for m in range(M):
    refV[m, :, 0], refV[m, :, 1] = weibull_ref({"lp": lp[m], "opm": opm[m], "a1": d.a1.values, "a2": d.a2.values, "sex": d.sex.values}, Tn, En)
rng = np.random.default_rng(4242)
report(simulate(imp, standard_adjust(imp), lambda m: tl[m], n_sim=4000, ref=refV, rmst=False, rng=rng), "endpoint con NIV")

S = pd.DataFrame(res)
S.to_csv(os.path.join(OUT, "a4b_sensibilita.csv"), index=False)
print(S.round(1).to_string(index=False))
