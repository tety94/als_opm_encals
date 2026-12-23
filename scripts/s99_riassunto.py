"""Riassunto: raccoglie i CSV in risultati/, disegna la figura dei guadagni e scrive un Word con le tabelle.
Va lanciato dopo gli altri script (run_all.py lo fa da sé); le analisi mancanti vengono saltate.
Uscite: risultati/figura_guadagni.png, risultati/riassunto_guadagni.csv, risultati/riassunto_risultati.docx."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import OUT


def csv(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


# ---------- raccolta di G_OPM e G_add per analisi ----------
rows = []


def add(gruppo, analisi, g_opm, g_add):
    rows.append(dict(gruppo=gruppo, analisi=analisi, G_OPM=g_opm[0], G_OPM_lo=g_opm[1], G_OPM_hi=g_opm[2],
                     G_add=g_add[0], G_add_lo=g_add[1], G_add_hi=g_add[2]))


S = csv("a4_riassunto.csv")
NAMES = {"S1_principale_HR0.75_F18": "Primario: HR 0,75, 18 mesi, 500 pazienti", "S2_HR0.70_F18": "HR 0,70",
         "S3_HR0.80_F18": "HR 0,80", "S4_HR0.75_F12": "Follow-up 12 mesi", "S5_HR0.75_F24": "Follow-up 24 mesi",
         "S6_nonPH_F18": "Effetto non proporzionale", "S1_principale_N300": "Trial da 300 pazienti",
         "S1_principale_N200": "Trial da 200 pazienti"}
if S is not None:
    for _, r in S.dropna(subset=["G_OPM"]).iterrows():
        add("Sopravvivenza: scenari", NAMES.get(r.scenario, r.scenario),
            (r.G_OPM, r.G_OPM_lo, r.G_OPM_hi), (r.G_add, r.G_add_lo, r.G_add_hi))
B = csv("a10_bootstrap_esterno.csv")
if B is not None:
    q = lambda c: tuple(np.percentile(B[c], [50, 2.5, 97.5]))
    add("Sopravvivenza: sensibilità", "Bootstrap esterno del riferimento", q("G_OPM"), q("G_add"))
A = csv("a4b_sensibilita.csv")
if A is not None:
    for an, g in A.groupby("analisi", sort=False):
        if an == "trial-like":
            continue                       # replica a 4.000 trial dello scenario primario
        gg = g.set_index("confronto")
        if {"G_OPM", "G_add"} <= set(gg.index):
            add("Sopravvivenza: sensibilità", an[0].upper() + an[1:], tuple(gg.loc["G_OPM", ["stima", "lo", "hi"]]),
                tuple(gg.loc["G_add", ["stima", "lo", "hi"]]))
p = os.path.join(OUT, "a12_dati_mancanti.json")
if os.path.exists(p):
    for k, v in json.load(open(p)).items():
        add("Sopravvivenza: sensibilità", "Casi completi" if k == "casi completi" else "Imputazione kNN", v["G_OPM"], v["G_add"])
N = csv("a13_imputazione_senza_esito.csv")
if N is not None:
    r = N[N.imputazione == "senza esito"].iloc[0]
    add("Sopravvivenza: sensibilità", "Imputazione senza l'esito", (r.G_OPM, r.G_OPM_lo, r.G_OPM_hi), (r.G_add, r.G_add_lo, r.G_add_hi))
F = csv("a7_funzionale.csv")
if F is not None:
    for ep, lab in [("CAFS", "Composito tipo CAFS (analitico)"), ("A12", "ALSFRS-R a 12 mesi")]:
        g = F[(F.scenario == "NfL imputato") & (F.endpoint == ep)].set_index("confronto")
        add("Endpoint funzionali", lab, tuple(g.loc["G_OPM", ["stima", "lo", "hi"]]), tuple(g.loc["G_add", ["stima", "lo", "hi"]]))
P = csv("a7_pendenza_18m_IC.csv")
if P is not None:
    g = P.set_index("confronto")
    add("Endpoint funzionali", "Pendenza ALSFRS-R a 18 mesi", tuple(g.loc["G_OPM", ["mediana", "lo", "hi"]]),
        tuple(g.loc["G_add", ["mediana", "lo", "hi"]]))
J = csv("a11_cafs_modello_congiunto.csv")
if J is not None:
    for _, r in J.dropna(subset=["G_OPM"]).iterrows():
        add("Endpoint funzionali", f"CAFS simulato, effetto: {r.scenario}", (r.G_OPM, r.G_OPM_lo, r.G_OPM_hi), (r.G_add, r.G_add_lo, r.G_add_hi))
G = pd.DataFrame(rows)
G.to_csv(os.path.join(OUT, "riassunto_guadagni.csv"), index=False)

# ---------- figura ----------
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
fig_path = os.path.join(OUT, "figura_guadagni.png")
if len(G):
    labels, ys, y, heads = [], [], 0.0, []
    for gr, g in G.groupby("gruppo", sort=False):
        heads.append((y, gr)); y += 1
        for lab in g.analisi:
            labels.append(lab); ys.append(y); y += 1
        y += 0.4
    ys = np.array(ys)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.19 * y + 0.9), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, k, title in [(axes[0], "G_OPM", "OPM al posto di ENCALS"), (axes[1], "G_add", "OPM aggiunto a ENCALS")]:
        est, lo, hi = G[k].values, G[k + "_lo"].values, G[k + "_hi"].values
        ax.axvline(0, color="#6B6B6B", lw=0.8)
        ax.errorbar(est, ys, xerr=[est - lo, hi - est], fmt="o", ms=3.5, color="#1f4e79", ecolor="#1f4e79", elinewidth=1, capsize=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Risparmio di numerosità (%)")
        ax.margins(x=0.08)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys); axes[0].set_yticklabels(labels)
    for yh, gr in heads:
        axes[0].text(-0.02, yh, gr, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold")
    axes[0].set_ylim(y - 0.6, -0.8)
    axes[1].text(0.98, 0.0, "→ positivo = risparmio", transform=axes[1].transAxes, ha="right", va="bottom", fontsize=7, color="#6B6B6B")
    fig.savefig(fig_path)
    plt.close(fig)

# ---------- Word ----------
try:
    from docx import Document
    from docx.shared import Inches, Pt
except ImportError:
    print("python-docx non installato: niente Word (pip install python-docx)")
    raise SystemExit(0)

doc = Document()
doc.styles["Normal"].font.size = Pt(10)
doc.add_heading("OPM contro ENCALS: riassunto dei risultati", 1)
doc.add_paragraph("Generato da s99_riassunto.py dai file in risultati/. G_OPM: risparmio di numerosità usando OPM al posto "
                  "di ENCALS come covariata; G_add: risparmio aggiungendo OPM a ENCALS. Valori negativi: servono più pazienti.")


def table(df, title, fmt=1):
    doc.add_heading(title, 2)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for c, h in zip(t.rows[0].cells, df.columns):
        c.text = str(h)
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for c, v in zip(cells, r.values):
            c.text = f"{v:.{fmt}f}".replace(".", ",") if isinstance(v, (float, np.floating)) else str(v)


A2 = csv("a2_discriminazione.csv")
if A2 is not None:
    table(A2.rename(columns={"modello": "Modello", "lo": "IC inf", "hi": "IC sup", "C_dal_2017": "C dal 2017"}), "Discriminazione (C di Harrell)", 3)
A3 = csv("a3_assi_oltre_encals.csv")
if A3 is not None:
    table(A3[["modello", "LR", "gdl", "dC", "p_Holm"]].assign(p_Holm=A3.p_Holm.map(lambda v: f"{v:.1e}")), "Assi OPM oltre ENCALS", 3)
if len(G):
    def ic(r, k):
        return f"{r[k]:.1f} ({r[k + '_lo']:.1f} a {r[k + '_hi']:.1f})".replace(".", ",")
    T = pd.DataFrame({"Gruppo": G.gruppo, "Analisi": G.analisi, "G_OPM (IC 95%)": [ic(r, "G_OPM") for _, r in G.iterrows()],
                      "G_add (IC 95%)": [ic(r, "G_add") for _, r in G.iterrows()]})
    table(T, "Guadagni di numerosità per analisi")
    if os.path.exists(fig_path):
        doc.add_picture(fig_path, width=Inches(6.5))
if S is not None:
    cols = ["scenario", "eventi"] + [c for c in S.columns if c.startswith("N90_")]
    table(S[cols], "Numerosità per potenza 90% (analisi 4)", 0)
for name, title in [("a6_arricchimento.csv", "Arricchimento"), ("a10b_potenza_verificata.csv", "Potenza verificata")]:
    D = csv(name)
    if D is not None:
        table(D, title, 3 if "potenza" in name else 1)
doc.save(os.path.join(OUT, "riassunto_risultati.docx"))
print("scritti figura_guadagni.png, riassunto_guadagni.csv, riassunto_risultati.docx")
