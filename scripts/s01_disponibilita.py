"""Analisi 1: disponibilità alla diagnosi (dati grezzi, senza imputazione), 2.794 pazienti eleggibili."""
import os
import numpy as np
import pandas as pd
from config import CONSOLIDATO, OUT
from opmencals.encals import tricals_profile

x = pd.read_excel(CONSOLIDATO, sheet_name="DATA")
e = x[x.OPM_ELEGGIBILE == 1].copy()
a = e[~(e.PLS.astype(str).isin(["MON", "MIL", "PLS?", "PMA"]) | e.FENOTIPO.isin(["PMA", "PLS"]))].copy()
a["ANNO"] = pd.to_datetime(a.DATADIAG).dt.year
av = pd.DataFrame({"O": a.O_label.notna(), "M": a.M.notna(), "P_stato": a.P_STATO_DIAGNOSI.isin(["P1", "P0"]),
                   "eta_esordio": a.ETAESO.notna(), "ritardo": a.RITARDO.notna(), "DeltaFS": a.DECLINO_ALSFRS_MESE.notna(),
                   "FVC": a.FVC_DIAG.notna(), "El_Escorial": a.EL1.notna(), "FTD": a.STRONG2017.notna(),
                   "C9orf72": a.C9.notna(), "NfL": a.NfL.notna()})
av["OPM_completo"] = av[["O", "M", "P_stato"]].all(1)
av["ENCALS_core"] = av[["eta_esordio", "ritardo", "DeltaFS", "FVC", "El_Escorial", "O"]].all(1)
av["ENCALS_completo"] = av.ENCALS_core & av.FTD & av.C9orf72
print("N analizzabili", len(a))
print((av.mean() * 100).round(1).to_string())
cen = av.groupby(a.CENTRO.values)[["OPM_completo", "ENCALS_completo", "NfL"]].mean().mul(100).round(1)
print(cen)
cen.to_csv(os.path.join(OUT, "a1_disponibilita_per_centro.csv"))
print("stato di P:", a.P_STATO_DIAGNOSI.value_counts().to_dict())
tr = tricals_profile(a.ETAESO, a.RITARDO, a.DECLINO_ALSFRS_MESE, a.FVC_DIAG, (a.O_label == "bulbar").astype(float),
                     (a.EL1 == "DEF").astype(float), (a.STRONG2017 == "FTD").astype(float))
tr = tr[a.STRONG2017.notna()].dropna()
print("TRICALS calcolabile", len(tr), "| in finestra -6/-2:", int(((tr > -6) & (tr < -2)).sum()))
(av.mean() * 100).round(1).to_csv(os.path.join(OUT, "a1_disponibilita.csv"))
