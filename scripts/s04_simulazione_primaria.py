"""Analisi 4 (primaria): 7 scenari, 5.000 trial da 500 pazienti nella trial-like (circa 4 minuti).
Un solo generatore (seme 20261222) per tutti gli scenari, nell'ordine sotto: riproduce il report.
In coda, scenario primario con trial più piccoli (200 e 300 pazienti; seme 20261223 per ciascuno)."""
import os
import numpy as np
import pandas as pd
from config import OUT, load_imputations
from opmencals.simulation import simulate, standard_adjust, gain, power, n_required

imp = load_imputations()
adj = standard_adjust(imp)
pool = lambda m: imp["tl"][m]
SCEN = [("S1_principale_HR0.75_F18", 0.75, 18, False), ("S0_nulla_F18", 1.0, 18, False),
        ("S2_HR0.70_F18", 0.70, 18, False), ("S3_HR0.80_F18", 0.80, 18, False),
        ("S4_HR0.75_F12", 0.75, 12, False), ("S5_HR0.75_F24", 0.75, 24, False), ("S6_nonPH_F18", 1.0, 18, True)]
rng = np.random.default_rng(20261222)
rows = []
for name, hr, F, nonph in SCEN:
    R = simulate(imp, adj, pool, hr=hr, F=F, n_sim=5000, nonph=nonph, rng=rng)
    R.to_csv(os.path.join(OUT, f"a4_sim_{name}.csv"), index=False)
    rec = dict(scenario=name, eventi=R.eventi.mean(), **{f"potenza_{k}": power(R, k) for k in adj}, potenza_RMST=float((R.z_RMST.abs() > 1.959964).mean()))
    if hr != 1.0 or nonph:
        rec.update({f"N90_{k}": n_required(R["z_" + k]) for k in adj})
        for lab, a, b in [("G_add", "ENCALS_OPM", "ENCALS"), ("G_OPM", "OPM", "ENCALS"),
                          ("ENCALS_vs_non", "ENCALS", "non_aggiustato"), ("OPM_vs_non", "OPM", "non_aggiustato")]:
            rec[lab], rec[lab + "_lo"], rec[lab + "_hi"] = gain(R, a, b)
    rows.append(rec)
    print(name, "fatto", flush=True)
for N0 in [300, 200]:
    R = simulate(imp, adj, pool, n_sim=5000, N0=N0, seed=20261223)
    name = f"S1_principale_N{N0}"
    R.to_csv(os.path.join(OUT, f"a4_sim_{name}.csv"), index=False)
    rec = dict(scenario=name, eventi=R.eventi.mean(), **{f"potenza_{k}": power(R, k) for k in adj},
               potenza_RMST=float((R.z_RMST.abs() > 1.959964).mean()), **{f"N90_{k}": n_required(R["z_" + k], N0=N0) for k in adj})
    for lab, a, b in [("G_add", "ENCALS_OPM", "ENCALS"), ("G_OPM", "OPM", "ENCALS"),
                      ("ENCALS_vs_non", "ENCALS", "non_aggiustato"), ("OPM_vs_non", "OPM", "non_aggiustato")]:
        rec[lab], rec[lab + "_lo"], rec[lab + "_hi"] = gain(R, a, b)
    rows.append(rec)
    print(name, "fatto", flush=True)
S = pd.DataFrame(rows)
S.to_csv(os.path.join(OUT, "a4_riassunto.csv"), index=False)
print(S.round(2).T.to_string())         # atteso S1: G_add 0,9 (0,6-1,2); G_OPM -3,5 (-4,4; -2,7)
