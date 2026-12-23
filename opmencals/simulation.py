"""Simulazione di trial randomizzati e guadagni di numerosità.

Schema (analisi 4): a ogni trial si estrae un'imputazione a caso, si campionano N0 pazienti dalla
popolazione indicata, si randomizza 1:1, si generano i tempi dal modello di riferimento di Weibull
con l'effetto del trattamento come HR condizionato, si censura a F mesi e si stimano i modelli di Cox
non aggiustato e aggiustati. La numerosità per potenza 90% è N0 × ((z_α + z_β) / media(−z))².

G_add = 1 − N(ENCALS + OPM) / N(ENCALS);   G_OPM = 1 − N(OPM) / N(ENCALS).
"""
import numpy as np
import pandas as pd

from .survival import cox_first, rmst_diff

ZA, ZB90, ZB80 = 1.959964, 1.281552, 0.841621


def gen_times(eta, rho, trt, hr, rng, nonph=False):
    """Tempi di evento dal Weibull di riferimento (S(t) = exp(-(t/e^eta)^rho)); trattamento come HR.
    nonph=True: HR 0,60 nei primi 9 mesi, poi 0,90."""
    U = rng.random(len(eta))
    sc = np.exp(eta)
    rho = np.broadcast_to(rho, eta.shape).astype(float)
    if not nonph:
        return sc * (-np.log(U) / np.where(trt == 1, hr, 1.0)) ** (1 / rho)
    Hc = lambda t: (t / sc) ** rho
    target = -np.log(U)
    H9 = Hc(9.0) * np.where(trt == 1, 0.60, 1.0)
    out = np.empty(len(eta))
    m1 = target <= H9
    f1 = np.where(trt == 1, 0.60, 1.0)
    out[m1] = sc[m1] * (target[m1] / f1[m1]) ** (1 / rho[m1])
    m2 = ~m1
    f2 = np.where(trt == 1, 0.90, 1.0)
    out[m2] = sc[m2] * ((target[m2] - H9[m2]) / f2[m2] + Hc(9.0)[m2]) ** (1 / rho[m2])
    return out


def simulate(imp, adjust, pool, hr=0.75, F=18, n_sim=5000, N0=500, seed=0, nonph=False, ref=None, rmst=True, rng=None):
    """Simula n_sim trial.

    imp     dict da build_imputations (usa ref, salvo ref dato a parte)
    adjust  dict nome -> funzione (m, ix) che restituisce le covariate di aggiustamento (None = non aggiustato)
    pool    funzione m -> maschera booleana della popolazione di estrazione
    rng     generatore già avviato (per riprodurre più scenari in sequenza con un solo seme)
    Restituisce DataFrame con, per ogni trial, eventi, b_ e z_ per ciascun modello, e z_RMST.
    """
    ref = imp["ref"] if ref is None else ref
    M = ref.shape[0]
    rng = np.random.default_rng(seed) if rng is None else rng
    rows = []
    for s in range(n_sim):
        m = rng.integers(M)
        ix = rng.choice(np.where(pool(m))[0], N0, replace=False)
        trt = np.zeros(N0)
        trt[rng.permutation(N0)[:N0 // 2]] = 1
        tt = gen_times(ref[m][ix, 0], ref[m][ix, 1], trt, hr, rng, nonph)
        ee = (tt <= F).astype(int)
        tt = np.minimum(tt, F)
        r = {"sim": s, "eventi": ee.sum()}
        for name, f in adjust.items():
            Z = f(m, ix)
            X = trt[:, None] if Z is None else np.c_[trt, Z]
            b, se = cox_first(tt, ee, X)
            r["b_" + name], r["z_" + name] = b, b / se
        if rmst:
            dd, sd = rmst_diff(tt, ee, trt, F)
            r["z_RMST"] = dd / sd if sd > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def n_required(z, N0=500, power=0.90):
    """Numerosità per la potenza indicata dalla media di −z (z del trattamento, effetto protettivo)."""
    zb = ZB90 if power == 0.90 else ZB80
    return N0 * ((ZA + zb) / np.mean(-np.asarray(z))) ** 2


def gain(R, a, b, n_boot=2000, seed=7):
    """Guadagno 1 − N(a)/N(b) in %, con IC Monte Carlo (bootstrap dei trial simulati, appaiato)."""
    za, zb = -R["z_" + a].values, -R["z_" + b].values
    f = lambda i: 100 * (1 - (zb[i].mean() / za[i].mean()) ** 2)
    rng = np.random.default_rng(seed)
    n = len(R)
    bs = [f(rng.integers(0, n, n)) for _ in range(n_boot)]
    return f(np.arange(n)), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def power(R, name):
    return float((np.abs(R["z_" + name]) > ZA).mean())


def standard_adjust(imp, extra=None):
    """Schemi dell'analisi 4: non aggiustato, ENCALS, OPM 3.3, ENCALS + OPM 3.3 (più eventuali extra)."""
    lp, opm = imp["lp"], imp["opm"]
    a = {"non_aggiustato": lambda m, ix: None,
         "ENCALS": lambda m, ix: lp[m][ix],
         "OPM": lambda m, ix: opm[m][ix],
         "ENCALS_OPM": lambda m, ix: np.c_[lp[m][ix], opm[m][ix]]}
    if extra:
        a.update(extra)
    return a
