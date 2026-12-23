"""Passo 0: coorte, 20 imputazioni, punteggi OPM out-of-fold, modello di riferimento, NfL imputato.
Scrive risultati/imputazioni.npz, usato da tutti gli script successivi (circa 2 minuti)."""
import numpy as np
from config import CONSOLIDATO, IMP_FILE
from opmencals.data import load_cohort, nfl_standardized
from opmencals.imputation import build_imputations, impute_nfl

d = load_cohort(CONSOLIDATO)
print("coorte:", len(d), "pazienti,", int(d.ev.sum()), "eventi")       # atteso 2710, 2347
imp = build_imputations(d)
z = nfl_standardized(d)
imp["znfl_obs"] = z
imp["znfl"] = np.array([impute_nfl(d, z, imp["lp"][m], imp["opm"][m], seed=800 + m) for m in range(imp["lp"].shape[0])])
print("trial-like media:", imp["tl"].sum(1).mean())                    # atteso circa 1708
np.savez(IMP_FILE, **imp)
print("salvato", IMP_FILE)
