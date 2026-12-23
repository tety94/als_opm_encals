"""Percorsi. Modificare DATA_DIR (o la variabile d'ambiente OPMENCALS_DATA) con la cartella dei due database."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # rende importabile il pacchetto opmencals

DATA_DIR = os.environ.get("OPMENCALS_DATA", os.path.join(os.path.dirname(HERE),  "database_pseudonimizzati"))
CONSOLIDATO = os.path.join(DATA_DIR, "OPM_v595_consolidato_PSEUDO.xlsx")
LONGITUDINALE = os.path.join(DATA_DIR, "PARALS_LONGITUD_v1061_PSEUDO.xlsx")
OUT = os.environ.get("OPMENCALS_OUT", os.path.join(os.path.dirname(HERE), "risultati"))
os.makedirs(OUT, exist_ok=True)
IMP_FILE = os.path.join(OUT, "imputazioni.npz")


def load_imputations():
    import numpy as np
    z = np.load(IMP_FILE)
    return {k: z[k] for k in z.files}
