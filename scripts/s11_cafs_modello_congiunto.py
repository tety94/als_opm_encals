"""Simulazione del composito tipo CAFS da modello congiunto declino-sopravvivenza.

Per ogni imputazione: modello misto ALSFRS-R ~ t*ENCALS + t*OPM (visite dei primi 18 mesi) per la pendenza
individuale (parte fissa + effetto casuale stimato + dispersione residua); Weibull della sopravvivenza con
ENCALS, OPM, età, sesso e pendenza individuale (legame funzione-sopravvivenza).
Scenari: effetto sul declino (pendenza × 0,75), sulla mortalità (HR 0,75), su entrambi, nessuno.
Analisi: regressione lineare sui ranghi del composito, con e senza covariate. 3.000 trial per scenario."""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import WeibullAFTFitter
from config import CONSOLIDATO, LONGITUDINALE, OUT, load_imputations
from opmencals.data import load_cohort, load_visits
from opmencals.functional import alsfrs12, impute_functional
from opmencals.simulation import gain, n_required

d = load_cohort(CONSOLIDATO)
imp = load_imputations()
V = load_visits(LONGITUDINALE, d)
lp, opm, tl, T, E = imp["lp"], imp["opm"], imp["tl"], imp["T"], imp["E"]
M = lp.shape[0]
cod = d.COD_PARALS.values
A12, lastv, dead12, base = alsfrs12(d, V)
GEN = []
for m in range(M):
    W = V[V.t <= 18].copy(); i = W.CODICE.map(dict(zip(cod, range(len(cod))))).values
    mu_l, sd_l, mu_o, sd_o = lp[m].mean(), lp[m].std(), opm[m].mean(), opm[m].std()
    W["lp"] = (lp[m][i] - mu_l) / sd_l; W["opm"] = (opm[m][i] - mu_o) / sd_o
    fit = smf.mixedlm("ALSFRS_TOT ~ t*lp + t*opm", W, groups=W["CODICE"], re_formula="~t").fit(reml=True, method="lbfgs")
    fe = fit.fe_params
    zl, zo = (lp[m] - mu_l) / sd_l, (opm[m] - mu_o) / sd_o
    re = fit.random_effects
    blup = np.array([re[c].iloc[1] if c in re else 0.0 for c in cod])
    has = np.array([c in re for c in cod])
    extra = np.sqrt(max(fit.cov_re.values[1, 1] - blup[has].var(), 0.0))
    slope = fe["t"] + fe["t:lp"] * zl + fe["t:opm"] * zo + blup
    b0 = impute_functional(d, A12, lastv, dead12, base, lp[m], opm[m], seed=500 + m)[2]
    Dw = pd.DataFrame({"lp": zl, "opm": zo, "a1": d.a1, "a2": d.a2, "sex": d.sex, "sl": (slope - slope.mean()) / slope.std(),
                       "T": np.maximum(T, 1e-3), "E": E})
    fw = WeibullAFTFitter(penalizer=1e-4).fit(Dw, "T", "E"); b = fw.params_["lambda_"]
    c5 = ["lp", "opm", "a1", "a2", "sex"]
    GEN.append(dict(slope=slope, extra=extra, sig=np.sqrt(fit.scale), b0=b0, eta0=b["Intercept"] + Dw[c5].values @ b[c5].values,
                    bsl=b["sl"], slm=slope.mean(), sls=slope.std(), rho=np.exp(fw.params_["rho_"]["Intercept"])))


def rank_z(score, trt, Z):
    r = pd.Series(score).rank().values
    X = np.c_[np.ones(len(r)), trt] if Z is None else np.c_[np.ones(len(r)), trt, Z]
    b = np.linalg.lstsq(X, r, rcond=None)[0]
    res = r - X @ b
    cov = res @ res / (len(r) - X.shape[1]) * np.linalg.inv(X.T @ X)
    return b[1] / np.sqrt(cov[1, 1])


rng = np.random.default_rng(1212)
out = []
for scen, fs, hr in [("solo funzione", 0.75, 1.0), ("solo sopravvivenza", 1.0, 0.75), ("entrambi", 0.75, 0.75), ("nullo", 1.0, 1.0)]:
    rows = []
    for s in range(3000):
        m = rng.integers(M); G = GEN[m]; ix = rng.choice(np.where(tl[m])[0], 500, replace=False)
        trt = np.zeros(500); trt[rng.permutation(500)[:250]] = 1
        sl = (G["slope"][ix] + rng.normal(0, G["extra"], 500)) * np.where(trt == 1, fs, 1.0)
        a12 = np.clip(G["b0"][ix] + sl * 12 + rng.normal(0, G["sig"], 500), 0, 48)
        eta = G["eta0"][ix] + G["bsl"] * ((sl - G["slm"]) / G["sls"])
        tt = np.exp(eta) * (-np.log(rng.random(500)) / np.where(trt == 1, hr, 1.0)) ** (1 / G["rho"])
        ev = tt < 12
        score = np.where(ev, -1e3 + tt, a12 - G["b0"][ix])
        r = {"z_" + k: -rank_z(score, trt, Z) for k, Z in [("non", None), ("E", lp[m][ix]), ("O", opm[m][ix]), ("EO", np.c_[lp[m][ix], opm[m][ix]])]}
        rows.append(r)
    R = pd.DataFrame(rows)
    rec = dict(scenario=scen, **{f"potenza_{k}": float((R["z_" + k].abs() > 1.959964).mean()) for k in ["non", "E", "O", "EO"]})
    if scen != "nullo":
        for lab, a, b in [("G_add", "EO", "E"), ("G_OPM", "O", "E"), ("ENCALS_vs_non", "E", "non"), ("OPM_vs_non", "O", "non")]:
            rec[lab], rec[lab + "_lo"], rec[lab + "_hi"] = gain(R, a, b, n_boot=1000)
    out.append(rec)
    print(scen, "fatto", flush=True)
S = pd.DataFrame(out)
S.to_csv(os.path.join(OUT, "a11_cafs_modello_congiunto.csv"), index=False)
print(S.round(2).T.to_string())
