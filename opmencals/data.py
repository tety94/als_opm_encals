"""Lettura dei dati e costruzione della coorte di analisi.

La coorte è quella dell'analisi 2 del report: pazienti OPM_ELEGGIBILE, esclusi i fenotipi
PLS, PMA, MIL, MON, "PLS?" e gli M1p, con sopravvivenza dalla diagnosi > 0 e censura
amministrativa al 30/06/2026. Risultato atteso: 2.710 pazienti, 2.347 eventi.
"""
import numpy as np
import pandas as pd
from lifelines import NelsonAalenFitter

CENSURA = pd.Timestamp("2026-06-30")
MESE = 30.4375  # giorni per mese

# Variabili del modello di imputazione, nell'ordine usato (l'ordine conta per la riproducibilità)
IMPCOLS = ["ev", "H", "age", "logrit", "dfs", "fvc", "bul", "defn", "ftd", "c9",
           "P1", "logn", "O_B", "O_U", "O_R", "M_M1d", "M_M2d", "anno", "nov"]

O4_MAP = {"bulbar": "B", "UL_distal": "U", "UL_proximal": "U",
          "LL_distal": "L", "LL_proximal": "L", "respiratory": "R"}


def rcs3(x, knots):
    """Spline cubica ristretta a 3 nodi (due colonne: lineare e non lineare)."""
    k1, k2, k3 = knots
    f = lambda u: np.clip(u, 0, None) ** 3
    r2 = (f(x - k1) - f(x - k2) * (k3 - k1) / (k3 - k2) + f(x - k3) * (k2 - k1) / (k3 - k2)) / (k3 - k1) ** 2
    return np.asarray(x, float), np.asarray(r2, float)


def load_cohort(consolidato_path):
    """Legge il consolidato (foglio DATA) e restituisce la coorte di analisi con le variabili derivate.

    Colonne aggiunte principali:
      T, ev    tempo dalla diagnosi in mesi ed evento (morte o tracheostomia), censura al 30/06/2026
      rit      ritardo diagnostico in mesi (minimo 0,5), logrit
      age      età all'esordio; ETADIA età alla diagnosi (originale)
      dfs, fvc, bul, defn, ftd, c9   ingredienti ENCALS (NaN se mancanti)
      O4, M3, Pst, Pn                assi OPM (P come stato alla diagnosi, ND = mancante)
      O_B, O_U, O_R, M_M1d, M_M2d, P1, logn   codifica per i modelli
      H        rischio cumulato di Nelson-Aalen al tempo T (per l'imputazione)
      anno, nov, sex, a1, a2         anno di diagnosi, Novara, sesso (1 = F), spline dell'età
    """
    x = pd.read_excel(consolidato_path, sheet_name="DATA")
    d = x[x.OPM_ELEGGIBILE == 1].copy()
    d = d[~(d.PLS.astype(str).isin(["MON", "MIL", "PLS?", "PMA"]) | d.FENOTIPO.isin(["PMA", "PLS"]))]
    d = d[d.M != "M1p"]
    d["DE"] = pd.to_datetime(d.DATAESORDIO)
    d["DD"] = pd.to_datetime(d.DATADIAG)
    d["rit"] = ((d.DD - d.DE).dt.days / MESE).clip(lower=0.5)
    endd = d.DE + pd.to_timedelta(d.SURV_anni * 365.25, unit="D")
    d["ev"] = np.where(endd > CENSURA, 0, d.EVENTO)
    endd = endd.where(endd <= CENSURA, CENSURA)
    d["T"] = (endd - d.DD).dt.days / MESE
    d = d[d.SURV_anni.notna() & d.EVENTO.notna() & (d["T"] > 0)].reset_index(drop=True)

    d["bul"] = (d.O_label == "bulbar").astype(float)
    d["defn"] = (d.EL1 == "DEF").astype(float).where(d.EL1.notna())
    d["ftd"] = (d.STRONG2017 == "FTD").astype(float).where(d.STRONG2017.notna())
    d["c9"] = (d.C9 == "C9ORF72").astype(float).where(d.C9.notna())
    d["dfs"] = d.DECLINO_ALSFRS_MESE
    d["fvc"] = d.FVC_DIAG
    d["age"] = d.ETAESO
    d["O4"] = d.O_label.map(O4_MAP)
    d["M3"] = d.M.replace({"M2p": "M2d"})
    d["Pst"] = d.P_STATO_DIAGNOSI.replace({"ND": np.nan})
    d["Pn"] = d.P_N_MESI.astype(float)

    d["H"] = NelsonAalenFitter().fit(d["T"], d.ev).cumulative_hazard_at_times(d["T"]).values
    d["anno"] = d.DD.dt.year
    if "CENTRO" in d.columns:            # database pseudonimizzati
        d["nov"] = (d.CENTRO == "Novara").astype(float)
    else:                                 # database originali
        d["nov"] = d.COD_PARALS.str.startswith("NOV").astype(float)
    d["P1"] = (d.Pst == "P1").astype(float).where(d.Pst.notna())
    d["logn"] = np.log(d.Pn.clip(lower=0.5)).where(d.Pst.notna())
    for o in ["B", "U", "R"]:
        d["O_" + o] = (d.O4 == o).astype(float)
    for m in ["M1d", "M2d"]:
        d["M_" + m] = (d.M3 == m).astype(float)
    d["logrit"] = np.log(d.rit)
    d["sex"] = d.SESSO.astype(str).str.upper().str[0].isin(["F", "2"]).astype(float)
    d["a1"], d["a2"] = rcs3(d.age.values, np.percentile(d.age, [10, 50, 90]))
    d["o2p"] = (d.O_label == "UL_proximal").astype(float)
    return d


def load_visits(longitudinale_path, d):
    """Visite ALSFRS-R da vivo, in mesi dalla diagnosi, per i pazienti della coorte.

    Tiene le visite con -0,5 ≤ t ≤ T (prima di morte, tracheostomia o censura) e ALSFRS-R 0-48.
    Restituisce DataFrame con CODICE, t, ALSFRS_TOT.
    """
    L = pd.read_excel(longitudinale_path, sheet_name="Sheet1", usecols=["CODICE", "date vis 1", "ALSFRS_TOT"])
    L = L.dropna()
    L["date vis 1"] = pd.to_datetime(L["date vis 1"], errors="coerce")
    L = L.dropna()
    L = L[L.CODICE.isin(set(d.COD_PARALS))]
    dmap = dict(zip(d.COD_PARALS, d.DD))
    tmap = dict(zip(d.COD_PARALS, d["T"]))
    L["t"] = (L["date vis 1"] - L.CODICE.map(dmap)).dt.days / MESE
    L = L[(L.t >= -0.5) & (L.ALSFRS_TOT.between(0, 48))]
    L = L[L.t <= L.CODICE.map(tmap) + 0.01]
    return L[["CODICE", "t", "ALSFRS_TOT"]].reset_index(drop=True)


def nfl_standardized(d):
    """log NfL standardizzato dentro piattaforma (Lumipulse, SIMOA); NaN se non misurato."""
    ln = np.log(d.NfL.astype(float))
    z = ln.copy()
    for p in d.NfL_PIATTAFORMA.dropna().unique():
        m = d.NfL_PIATTAFORMA == p
        z[m] = (ln[m] - ln[m].mean()) / ln[m].std()
    return z.values
