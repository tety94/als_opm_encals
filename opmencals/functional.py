"""Endpoint funzionali (analisi 7 e 8).

- ALSFRS-R a 12 mesi: visita più vicina a 12 mesi fra 9 e 15; per chi ha l'evento prima dei 12 mesi
  ultimo valore da vivo (LOCF); mancanti fra i vivi imputati.
- Composito tipo CAFS: eventi entro 12 mesi ordinati per tempo sotto a tutti i vivi; vivi ordinati per
  variazione dell'ALSFRS-R rispetto al basale.
- Risparmio di numerosità: 1 − varianza residua con la covariata / varianza residua di riferimento
  (logica ANCOVA; sui ranghi per il composito).
- Pendenza: modello misto a intercetta e pendenza casuali; varianza della pendenza stimata per un
  calendario a visite trimestrali (τ² residua + σ²/Sxx, Sxx = 18, 90, 252 per 6, 12, 18 mesi).
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .imputation import standardized_mi

SXX = {6: 18.0, 12: 90.0, 18: 252.0}


def alsfrs12(d, V):
    """Restituisce (A12 osservato fra 9 e 15 mesi, ultimo valore da vivo, maschera evento < 12 mesi, basale)."""
    w = V[(V.t >= 9) & (V.t <= 15)].copy()
    w["dd"] = (w.t - 12).abs()
    a12 = w.sort_values("dd").groupby("CODICE").ALSFRS_TOT.first()
    last = V.sort_values("t").groupby("CODICE").ALSFRS_TOT.last()
    cod = d.COD_PARALS.values
    A12 = np.array([a12.get(c, np.nan) for c in cod])
    lastv = np.array([last.get(c, np.nan) for c in cod])
    dead12 = (d["T"].values < 12) & (d.ev.values == 1)
    base = d.ALSFRS_TOT.astype(float).values
    return A12, lastv, dead12, base


def impute_functional(d, A12, lastv, dead12, base, lp, opm, seed):
    """Imputa ALSFRS-R a 12 mesi (vivi) e basale; restituisce (score CAFS, ALSFRS-R 12 mesi con LOCF, basale)."""
    T = d["T"].values
    Z = np.c_[np.where(~dead12, A12, np.nan), base, lp, opm, d.dfs.values.astype(float),
              np.log(np.maximum(T, 0.1)), d.ev.values, d.age.values]
    Zi = standardized_mi(Z, seed=seed)
    a12 = np.clip(Zi[:, 0], 0, 48)
    b0 = np.clip(Zi[:, 1], 0, 48)
    a12wa = np.where(dead12, np.where(np.isnan(lastv), a12, lastv), a12)
    cafs_raw = np.where(dead12, -1e3 + T, a12 - b0)
    return cafs_raw, a12wa, b0


def resid_var(y, X=None):
    X = np.ones((len(y), 1)) if X is None else np.c_[np.ones(len(y)), X]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return r.var(ddof=X.shape[1])


def saving(v_model, v_ref):
    return 100 * (1 - v_model / v_ref)


def cafs_rank(cafs_raw):
    return pd.Series(cafs_raw).rank().values / len(cafs_raw)


def slope_variance(W, formula, horizon):
    """Varianza effettiva della pendenza individuale per un calendario trimestrale, da modello misto."""
    fit = smf.mixedlm(formula, W, groups=W["pid"], re_formula="~t").fit(reml=True, method="lbfgs")
    return fit.cov_re.iloc[1, 1] + fit.scale / SXX[horizon]


def slope_data(V, d, mask, horizon, covs, boot_seed=None):
    """Prepara le visite dei primi 'horizon' mesi per i pazienti in mask, con covariate standardizzate.
    covs: dict nome -> array (n) allineato con d. boot_seed: ricampionamento dei pazienti."""
    keep = d.COD_PARALS.values[mask]
    if boot_seed is not None:
        keep = np.random.default_rng(boot_seed).choice(keep, len(keep), replace=True)
    kd = pd.DataFrame({"CODICE": keep, "pid": np.arange(len(keep))})
    W = V[V.t <= horizon].merge(kd, on="CODICE")
    idx = dict(zip(d.COD_PARALS, range(len(d))))
    i = W.CODICE.map(idx).values
    for k, v in covs.items():
        W[k] = v[i]
        W[k] = (W[k] - W[k].mean()) / W[k].std()
    return W[W.groupby("pid").t.transform("size") >= 2]
