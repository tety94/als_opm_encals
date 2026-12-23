"""opmencals: OPM 3.3 contro ENCALS per il disegno dei trial nella SLA (coorte PARALS).

Moduli
------
data        lettura dei database pseudonimizzati e costruzione della coorte di analisi
encals      predittore lineare ENCALS, profilo TRICALS
imputation  imputazione multipla degli ingredienti e di NfL; punteggi OPM out-of-fold;
            popolazione trial-like; modello di riferimento per le simulazioni
survival    modello di Cox veloce (Newton-Raphson, Breslow), Cox stratificato, RMST
simulation  generazione dei tempi di evento e simulazione dei trial; guadagni di numerosità
functional  endpoint funzionali: composito tipo CAFS, ALSFRS-R a 12 mesi, pendenza da modello misto

Uso tipico: vedi scripts/ (uno script per analisi) e LEGGIMI_libreria.md.
"""
__version__ = "1.0"
