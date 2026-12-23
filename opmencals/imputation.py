"""Imputazione multipla e oggetti derivati per imputazione.

Procedura (report v6, sezione Esecuzione e completamenti del piano v23):
- equazioni concatenate (IterativeImputer, BayesianRidge, estrazione a posteriori), 10 iterazioni,
  variabili standardizzate prima dell'imputazione, seme 2000 + m per l'imputazione m (m = 0..19);
- per ogni imputazione: predittore ENCALS, ENCALS-core, termine ΔFS, assi OPM, FVC,
  popolazione trial-like;
- punteggi OPM 3.3 e 3.1 out-of-fold (Cox, 10 gruppi, seme 100 + m);
- modello di riferimento per le simulazioni: Weibull AFT con O, M, P, ENCALS, spline dell'età, sesso.
"""
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from lifelines import CoxPHFitter, WeibullAFTFitter

from .data import IMPCOLS
from .encals import encals_lp, dfs_term

M_DEFAULT = 20


def standardized_mi(Z, seed, max_iter=10):
    """Una imputazione con estrazione a posteriori su variabili standardizzate; restituisce la scala originale."""
    sc = StandardScaler()
    imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, random_state=seed, max_iter=max_iter)
    return sc.inverse_transform(imp.fit_transform(sc.fit_transform(Z)))


def derive_from_imputed(d, Zi):
    """Dalle variabili imputate (array con colonne IMPCOLS) ricava predittori e assi.

    I valori osservati restano quelli originali dove esistono (FVC, log n, ritardo)."""
    ci = {c: i for i, c in enumerate(IMPCOLS)}
    Z0 = d[IMPCOLS].astype(float).values
    g = lambda c: Zi[:, ci[c]]
    rit = np.exp(Z0[:, ci["logrit"]])
    fvcobs = Z0[:, ci["fvc"]]
    fvc = np.where(np.isfinite(fvcobs), fvcobs, np.clip(g("fvc"), 10, None))
    dfs = np.clip(g("dfs"), 0, None)
    r01 = lambda c: np.round(np.clip(g(c), 0, 1))
    bul, defn, ftd, c9 = r01("bul"), r01("defn"), r01("ftd"), r01("c9")
    lp = encals_lp(g("age"), rit, dfs, fvc, bul, defn, ftd, c9)
    core = encals_lp(g("age"), rit, dfs, fvc, bul, defn, ftd, c9, core=True)
    P1 = r01("P1")
    lognobs = Z0[:, ci["logn"]]
    logn = np.where(np.isfinite(lognobs), lognobs, g("logn"))
    X33 = pd.DataFrame({"O_B": g("O_B"), "O_U": g("O_U"), "O_R": g("O_R"), "M1": g("M_M1d"), "M2": g("M_M2d"),
                        "P1": P1, "P1ln": P1 * logn, "P0ln": (1 - P1) * logn})
    n = np.exp(logn)
    X31 = pd.DataFrame({"O_B": g("O_B"), "O_U": g("O_U"), "O_R": g("O_R"), "M1": g("M_M1d"), "M2": g("M_M2d"),
                        "PE": ((P1 == 1) & (n <= 12)).astype(float), "PN": ((P1 == 0) & (rit <= 12)).astype(float)})
    tl = (rit <= 24) & (d.ETADIA.values >= 18) & (d.ETADIA.values <= 80) & (fvc >= 65)
    return dict(lp=lp, core=core, dfsT=dfs_term(dfs), X33=X33, X31=X31, fvc=fvc, tl=tl, P1=P1)


def oof_cox(X, T, E, seed, mask=None, penalizer=1e-4, folds=10):
    """Predittore lineare out-of-fold di un modello di Cox (scala log-rischio). mask: righe usate."""
    out = np.full(len(T), np.nan)
    idx = np.arange(len(T)) if mask is None else np.where(mask)[0]
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(idx):
        a, b = idx[tr], idx[te]
        D = X.iloc[a].copy()
        D["_T"], D["_E"] = T[a], E[a]
        f = CoxPHFitter(penalizer=penalizer).fit(D, "_T", "_E")
        out[b] = f.predict_log_partial_hazard(X.iloc[b]).values
    return out


def reference_model(X33, lp, d, T, E, mask=None):
    """Modello di riferimento di Weibull (AFT) per generare gli eventi: O, M, P, ENCALS, spline dell'età, sesso.
    Restituisce (eta, rho): parametro di scala in log e forma."""
    D = X33.copy()
    D["lp"], D["a1"], D["a2"], D["sex"] = lp, d.a1.values, d.a2.values, d.sex.values
    cols = list(D.columns)
    W = D.copy()
    W["T"], W["E"] = np.maximum(T, 1e-3), E
    if mask is not None:
        W = W[mask]
    f = WeibullAFTFitter(penalizer=1e-4).fit(W, "T", "E")
    b = f.params_["lambda_"]
    return b["Intercept"] + D[cols].values @ b[cols].values, float(np.exp(f.params_["rho_"]["Intercept"]))


def build_imputations(d, M=M_DEFAULT, verbose=True):
    """Costruisce le M imputazioni e tutto ciò che serve alle analisi. Restituisce un dict di array (M × n)."""
    T, E = d["T"].values, d.ev.values.astype(float)
    Z0 = d[IMPCOLS].astype(float).values
    keys = ["lp", "core", "dfsT", "fvc", "tl", "P1", "opm", "opm31"]
    out = {k: [] for k in keys}
    out["ref"] = []
    for m in range(M):
        Zi = standardized_mi(Z0, seed=2000 + m)
        r = derive_from_imputed(d, Zi)
        r["opm"] = oof_cox(r["X33"], T, E, seed=100 + m)
        r["opm31"] = oof_cox(r["X31"], T, E, seed=100 + m)
        eta, rho = reference_model(r["X33"], r["lp"], d, T, E)
        out["ref"].append(np.c_[eta, np.full(len(eta), rho)])
        for k in keys:
            out[k].append(r[k])
        if verbose:
            print(f"imputazione {m + 1}/{M}", flush=True)
    res = {k: np.array(v) for k, v in out.items()}
    res["T"], res["E"] = T, E
    return res


def impute_nfl(d, znfl, lp, opm, seed):
    """Una imputazione di log NfL standardizzato (seme 800 + m nel report), con ENCALS, OPM, età, sesso,
    evento, rischio cumulato, anno, centro e ΔFS come predittori."""
    Z = np.c_[znfl, lp, opm, d.age.values, d.sex.values, d.ev.values, d.H.values, d.anno.values, d.nov.values,
              d.dfs.values.astype(float)]
    Zi = standardized_mi(Z, seed=seed)
    return np.where(np.isnan(znfl), Zi[:, 0], znfl)
