"""Sensibilità: imputazione senza l'esito.

Nell'analisi principale il modello di imputazione contiene l'indicatore di evento e il rischio cumulato di
Nelson-Aalen (raccomandazione di 19452569 per le associazioni con la sopravvivenza). Qui li si toglie, come se
gli ingredienti mancanti fossero imputati alla diagnosi senza conoscere il decorso, che è la situazione di un
trial. Tutto il resto è invariato: semi 2000 + m, OPM out-of-fold con semi 100 + m, modello di riferimento,
simulazione dello scenario primario (5.000 trial, seme 20261222). Circa 3 minuti.
Uscite: imputazioni_senza_esito.npz, a13_imputazione_senza_esito.csv."""
import os
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from config import CONSOLIDATO, OUT, load_imputations
from opmencals.data import load_cohort, IMPCOLS
from opmencals.imputation import standardized_mi, derive_from_imputed, oof_cox, reference_model
from opmencals.simulation import simulate, standard_adjust, gain

d = load_cohort(CONSOLIDATO)
T, E = d["T"].values, d.ev.values.astype(float)
cols = [c for c in IMPCOLS if c not in ("ev", "H")]
Z0 = d[cols].astype(float).values


def as_impcols(Zi):
    """Riporta le colonne imputate nell'ordine IMPCOLS (ev e H restano quelli osservati, non usati dopo)."""
    out = np.zeros((len(d), len(IMPCOLS)))
    for j, c in enumerate(IMPCOLS):
        out[:, j] = d[c].values if c in ("ev", "H") else Zi[:, cols.index(c)]
    return out


acc = {"lp": [], "opm": [], "ref": [], "tl": []}
for m in range(20):
    r = derive_from_imputed(d, as_impcols(standardized_mi(Z0, seed=2000 + m)))
    r["opm"] = oof_cox(r["X33"], T, E, seed=100 + m)
    eta, rho = reference_model(r["X33"], r["lp"], d, T, E)
    r["ref"] = np.c_[eta, np.full(len(eta), rho)]
    for k in acc:
        acc[k].append(r[k])
noY = {k: np.array(v) for k, v in acc.items()}
noY["T"], noY["E"] = T, E
np.savez(os.path.join(OUT, "imputazioni_senza_esito.npz"), **noY)

rows = []
for lab, S in [("con esito (principale)", load_imputations()), ("senza esito", noY)]:
    rec = dict(imputazione=lab, C_ENCALS=concordance_index(T, -S["lp"].mean(0), E),
               C_OPM=concordance_index(T, -S["opm"].mean(0), E), trial_like=S["tl"].sum(1).mean())
    R = simulate(S, standard_adjust(S), lambda m: S["tl"][m], n_sim=5000, seed=20261222)
    for g, a, b in [("G_add", "ENCALS_OPM", "ENCALS"), ("G_OPM", "OPM", "ENCALS"), ("ENCALS_vs_non", "ENCALS", "non_aggiustato")]:
        rec[g], rec[g + "_lo"], rec[g + "_hi"] = gain(R, a, b)
    rows.append(rec)
    print(lab, "fatto", flush=True)
A = pd.DataFrame(rows)
A.to_csv(os.path.join(OUT, "a13_imputazione_senza_esito.csv"), index=False)
print(A.round(3).T.to_string())     # atteso senza esito: C 0,690 e 0,654; G_add 1,0; G_OPM -3,2
