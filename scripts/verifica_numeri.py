"""Controllo dei numeri chiave del report v6 sui risultati prodotti dagli script (cartella risultati).
Si lancia alla fine; segnala OK, DIVERSO o MANCANTE per ciascun numero. Tolleranza: mezza unità
dell'ultima cifra riportata nel report."""
import os
import json
import numpy as np
import pandas as pd
from config import CONSOLIDATO, OUT, load_imputations
from opmencals.data import load_cohort

chk = []


def check(nome, valore, atteso, tol):
    stato = "MANCANTE" if valore is None or (isinstance(valore, float) and np.isnan(valore)) else \
        ("OK" if abs(valore - atteso) <= tol else "DIVERSO")
    chk.append((stato, nome, atteso, None if valore is None else round(float(valore), 4)))


def csv(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


d = load_cohort(CONSOLIDATO)
check("pazienti", len(d), 2710, 0)
check("eventi", int(d.ev.sum()), 2347, 0)
imp = load_imputations()
check("trial-like media", imp["tl"].sum(1).mean(), 1708, 1)

A2 = csv("a2_discriminazione.csv")
if A2 is not None:
    g = dict(zip(A2.modello, A2.C))
    check("C ENCALS", g.get("ENCALS"), 0.694, 0.0005)
    check("C OPM 3.3", g.get("OPM 3.3"), 0.655, 0.0005)

S = csv("a4_riassunto.csv")
if S is not None:
    s1 = S[S.scenario.str.startswith("S1")].iloc[0]
    for k, v, t in [("G_add", 0.9, 0.05), ("G_add_lo", 0.6, 0.05), ("G_add_hi", 1.2, 0.05),
                    ("G_OPM", -3.5, 0.05), ("G_OPM_lo", -4.4, 0.05), ("G_OPM_hi", -2.7, 0.05),
                    ("N90_non_aggiustato", 1573, 0.5), ("N90_ENCALS", 1433, 0.5), ("N90_OPM", 1484, 0.5), ("N90_ENCALS_OPM", 1420, 0.5)]:
        check("scenario primario " + k, s1[k], v, t)

B = csv("a10_bootstrap_esterno.csv")
if B is not None:
    check("bootstrap esterno G_add mediana", np.median(B.G_add), 0.7, 0.05)
    check("bootstrap esterno G_OPM mediana", np.median(B.G_OPM), -4.8, 0.05)

p = os.path.join(OUT, "a12_dati_mancanti.json")
if os.path.exists(p):
    J = json.load(open(p))
    cc = J.get("casi completi", {})
    check("casi completi n", cc.get("n"), 1515, 0)
    check("casi completi G_add", (cc.get("G_add") or [None])[0], 0.5, 0.05)
    check("casi completi G_OPM", (cc.get("G_OPM") or [None])[0], -3.9, 0.05)
    kn = J.get("kNN pesato sull'informazione mutua", {})
    check("kNN G_add", (kn.get("G_add") or [None])[0], 1.3, 0.05)
    check("kNN G_OPM", (kn.get("G_OPM") or [None])[0], -3.5, 0.05)

for stato, nome, atteso, valore in chk:
    print(f"{stato:9s} {nome:40s} atteso {atteso:>8}   ottenuto {valore}")
print(f"\n{sum(c[0] == 'OK' for c in chk)} OK su {len(chk)}")
