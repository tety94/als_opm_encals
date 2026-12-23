"""Modelli di sopravvivenza veloci usati nelle simulazioni.

cox_first: Cox per Newton-Raphson con ties di Breslow; restituisce coefficiente ed errore standard
           della PRIMA colonna (il trattamento). Verificato contro lifelines (stesso b e se).
cox_strat: Cox stratificato con una sola covariata (trattamento).
rmst_diff: differenza di RMST fra bracci a tau, con varianza tipo Greenwood.
"""
import numpy as np


def cox_first(t, e, X, max_iter=30, tol=1e-7):
    o = np.argsort(-t, kind="stable")
    t, e, X = t[o], e[o], X[o]
    b = np.zeros(X.shape[1])
    _, inv, cnt = np.unique(-t, return_inverse=True, return_counts=True)
    j = (np.cumsum(cnt) - 1)[inv]          # ultimo indice con lo stesso tempo (Breslow)
    ev = e == 1
    for _ in range(max_iter):
        w = np.exp(X @ b)
        S0 = np.cumsum(w)
        S1 = np.cumsum(w[:, None] * X, 0)
        S2 = np.cumsum(w[:, None, None] * X[:, :, None] * X[:, None, :], 0)
        s0, s1, s2 = S0[j][ev], S1[j][ev], S2[j][ev]
        m1 = s1 / s0[:, None]
        g = (X[ev] - m1).sum(0)
        H = (s2 / s0[:, None, None] - m1[:, :, None] * m1[:, None, :]).sum(0)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b[0], se[0]


def cox_strat(t, e, x, strata, max_iter=25, tol=1e-7):
    b = 0.0
    o = np.lexsort((-t, strata))
    t, e, x, s = t[o], e[o], x[o], strata[o]
    for _ in range(max_iter):
        w = np.exp(b * x)
        g = H = 0.0
        for k in np.unique(s):
            m = s == k
            tt, ee, xx, ww = t[m], e[m], x[m], w[m]
            if ee.sum() == 0:
                continue
            S0, S1 = np.cumsum(ww), np.cumsum(ww * xx)
            _, inv, cnt = np.unique(-tt, return_inverse=True, return_counts=True)
            jj = (np.cumsum(cnt) - 1)[inv]
            evm = ee == 1
            r = S1[jj][evm] / S0[jj][evm]
            g += (xx[evm] - r).sum()
            H += (r - r ** 2).sum()
        if H <= 0:
            return np.nan, np.nan
        st = g / H
        b += st
        if abs(st) < tol:
            break
    return b, 1 / np.sqrt(H)


def rmst_diff(t, e, arm, tau):
    out = []
    for a in (1, 0):
        tt, ee = t[arm == a], e[arm == a]
        ut = np.unique(tt[(ee == 1) & (tt <= tau)])
        S, area, prev = 1.0, 0.0, 0.0
        nr, dv = [], []
        for u in ut:
            area += S * (u - prev)
            n = (tt >= u).sum()
            dd = ((tt == u) & (ee == 1)).sum()
            S *= 1 - dd / n
            prev = u
            nr.append(n); dv.append(dd)
        area += S * (tau - prev)
        var = 0.0
        if len(ut):
            Sv = np.cumprod(1 - np.array(dv) / np.array(nr))
            seg = np.diff(np.r_[ut, tau]) * Sv
            Acum = np.cumsum(seg[::-1])[::-1]
            nr, dv = np.array(nr), np.array(dv)
            var = np.sum(Acum ** 2 * dv / (nr * np.maximum(nr - dv, 1)))
        out.append((area, var))
    return out[0][0] - out[1][0], np.sqrt(out[0][1] + out[1][1])
