"""Lancia tutte le analisi in ordine e alla fine il riassunto e il controllo dei numeri.

    python run_all.py              # tutto (circa 1 ora e mezza)
    python run_all.py s04 s13      # solo gli script indicati (s00 viene lanciato se manca imputazioni.npz)

Ogni script scrive il suo log in risultati/log/<script>.txt; i CSV, la figura e il Word vanno in risultati/.
"""
import os
import subprocess
import sys
import time

from config import OUT, IMP_FILE

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["s00_imputazioni", "s01_disponibilita", "s02_discriminazione", "s04_simulazione_primaria",
         "s04b_sensibilita", "s05_stratificazione", "s06_arricchimento", "s07_s08_funzionale_nfl",
         "s09_biomarcatori", "s10_bootstrap_esterno", "s10b_potenza_verificata", "s11_cafs_modello_congiunto",
         "s12_dati_mancanti", "s13_imputazione_senza_esito", "s99_riassunto", "verifica_numeri"]

want = sys.argv[1:]
todo = [s for s in ORDER if not want or any(s.startswith(w) for w in want)]
if "s00_imputazioni" not in todo and not os.path.exists(IMP_FILE):
    todo.insert(0, "s00_imputazioni")
logdir = os.path.join(OUT, "log")
os.makedirs(logdir, exist_ok=True)
failed = []
for s in todo:
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')}  {s} ...", end=" ", flush=True)
    with open(os.path.join(logdir, s + ".txt"), "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, "-W", "ignore", "-u", s + ".py"], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    print(f"{'ok' if r.returncode == 0 else 'ERRORE'} ({time.time() - t0:.0f} s)", flush=True)
    if r.returncode != 0:
        failed.append(s)
print("\nScript non riusciti:", ", ".join(failed) if failed else "nessuno")
print("Risultati in", OUT)
