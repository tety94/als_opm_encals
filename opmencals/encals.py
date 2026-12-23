"""Predittore lineare ENCALS (29598923, supplemento S15) e profilo TRICALS.

Scala: rischio (valori alti = prognosi peggiore). Il predittore non contiene l'intercetta
e non richiede i nodi della spline, che non sono pubblicati.
"""
import numpy as np

COEF = dict(age=-0.267, rit=-2.373, dfs=-1.837, fvc=0.477, bul=0.269, defn=0.233, ftd=0.388, c9=0.256)


def transforms(age, rit, dfs, fvc):
    """Trasformazioni dei predittori continui (età all'esordio in anni, ritardo in mesi ≥ 0,5,
    ΔFS in punti/mese ≥ 0, FVC in % del predetto ≥ 10)."""
    return dict(age=(age / 100) ** -2,
                rit=(rit / 10) ** -0.5 + np.log(rit / 10),
                dfs=(dfs + 0.1) ** -0.5,
                fvc=(fvc / 100) ** -1 + (fvc / 100) ** -0.5)


def encals_lp(age, rit, dfs, fvc, bul, defn, ftd, c9, core=False):
    """Predittore lineare ENCALS. Con core=True senza i termini FTD e C9orf72 (ENCALS-core)."""
    t = transforms(age, rit, np.clip(dfs, 0, None), np.clip(fvc, 10, None))
    lp = (COEF["age"] * t["age"] + COEF["rit"] * t["rit"] + COEF["dfs"] * t["dfs"] + COEF["fvc"] * t["fvc"]
          + COEF["bul"] * bul + COEF["defn"] * defn)
    if not core:
        lp = lp + COEF["ftd"] * ftd + COEF["c9"] * c9
    return lp


def dfs_term(dfs):
    """Contributo del solo ΔFS al predittore (usato come predittore 'ΔFS da solo')."""
    return COEF["dfs"] * (np.clip(dfs, 0, None) + 0.1) ** -0.5


def tricals_profile(age, rit, dfs, fvc, bul, defn, ftd):
    """Profilo di rischio TRICALS (piano di analisi HEALEY, NCT05136885); esponente dell'età −2.
    Finestra MAGNET: > −6,0 e < −2,0; strato basso rischio ≤ −4,5."""
    rit = np.clip(rit, 0.5, None)
    return (0.474 * ((fvc / 100) ** -1 + (fvc / 100) ** -0.5)
            - 2.376 * ((rit / 10) ** -0.5 + np.log(rit / 10))
            - 1.839 * (dfs + 0.1) ** -0.5
            - 0.264 * (age / 100) ** -2
            + 0.271 * bul + 0.238 * defn + 0.415 * ftd)
