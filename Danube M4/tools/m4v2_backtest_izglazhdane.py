# -*- coding: utf-8 -*-
"""ПРОВЕРКА НА ИЗГЛАЖДАНЕТО (09.12.2026), копие на m4v2_backtest2.py. Не записва коефициенти и не пипа оперативните файлове.
M4v2, стъпка 3б. Подобрена проверка. Регресията има отделни входове:
  измерената пренесена промяна (дни до t-1) и бъдещия прираст по HBV за всеки подбасейн (дни от t),
  плюс скоростта на Лом за 1 и 3 дни. Така C съдържа B като частен случай.
Настройка 2020-2023 с HBV, задвижен от ERA5 (B е същото без бъдещия прираст).
Проверка 2024-03-16..2025-12-16 с реалните прогнози ECMWF (C) и с ERA5 (E, горна граница)."""
import json, os
import numpy as np, pandas as pd
from hbv_calib import hbv, BASINS, load
from m4v2_backtest import kernels, routed_split

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = range(1, 15)
S0 = np.array([0.0, 0.0, 100.0, 10.0, 50.0])
BS = list(BASINS)


def sim_series(pr, tm, b, par, idx):
    pts, st, area = BASINS[b]
    p = np.array(list(par[b]["params"].values()))
    q, _ = hbv(pr.reindex(idx).fillna(0.0).values, tm.reindex(idx).ffill().values, p, S0)
    return pd.Series(q * area / 86.4, idx)


def feats(t, h, obs, inc, W, L):
    sk, sf = routed_split(obs, inc, t, h, W)
    d1 = L[t] - L[t - pd.Timedelta(days=1)]
    d3 = L[t] - L[t - pd.Timedelta(days=3)]
    return [1.0, sk] + [sf[b] for b in BS] + [d1, d3]


def main():
    P, T, u = load()
    par = json.load(open(os.path.join(BASE, "data", "meteo", "hbv_params.json")))
    L = pd.read_csv(os.path.join(BASE, "data", "bg_levels.csv"), parse_dates=["date"]).set_index("date").lom.astype(float)
    W = kernels(u, L)
    obs = {b: u[BASINS[b][1]] for b in BS}
    idx = pd.date_range("2016-11-01", "2025-12-31")
    pb = {b: P[BASINS[b][0]].mean(axis=1) for b in BS}
    tb = {b: T[BASINS[b][0]].mean(axis=1) for b in BS}
    simE = {b: sim_series(pb[b], tb[b], b, par, idx) for b in BS}

    def inc_from(sims, t):
        last = t - pd.Timedelta(days=1)
        return {b: sims[b] - sims[b][last] for b in BS}

    zero = {b: pd.Series(0.0, idx) for b in BS}
    # ---- настройка 2020-2023
    XY = {(m, h): ([], []) for m in ("B", "C") for h in H}
    for t in pd.date_range("2020-01-10", "2023-12-15"):
        inc = inc_from(simE, t)
        for h in H:
            tt = t + pd.Timedelta(days=h)
            y = L.get(tt, np.nan) - L[t]
            f = feats(t, h, obs, inc, W, L)
            if not np.isfinite(f + [y]).all():
                continue
            XY[("C", h)][0].append(f); XY[("C", h)][1].append(y)
            XY[("B", h)][0].append([f[0], f[1], f[-2], f[-1]]); XY[("B", h)][1].append(y)
    lam = 1e-6
    coef = {}
    for k, (X, y) in XY.items():
        X, y = np.array(X), np.array(y)
        sd = X.std(0); sd[0] = 1.0; sd[sd == 0] = 1.0
        Z = X / sd
        A = Z.T @ Z + lam * len(y) * np.diag([0] + [1] * (Z.shape[1] - 1))
        coef[k] = np.linalg.solve(A, Z.T @ y) / sd
    # Изглаждане по дни: всеки коефициент за ден h = средно от дни h-1, h, h+1 (в границите 1-14).
    coefS = {}
    for h in H:
        nb = [k for k in (h - 1, h, h + 1) if k in H]
        coefS[h] = np.mean([coef[("C", k)] for k in nb], axis=0)
    print("Коефициенти за бъдещия прираст по подбасейни (см на m3/s), h=7 и h=14:")
    for h in (7, 14):
        print("  h=%d" % h, dict(zip(BS, np.round(coef[("C", h)][2:2 + len(BS)], 3))))

    # ---- прогнози ECMWF
    r = pd.read_csv(os.path.join(BASE, "data", "meteo", "runs_all.csv"), parse_dates=["run", "date"])
    r["lead"] = (r.date - r.run).dt.days
    clim = P.groupby(P.index.month).mean()
    st_ = r[(r.lead >= 1) & (r.lead <= 3)].sort_values("run").drop_duplicates(["point", "date"], keep="last")
    Pst = st_.pivot(index="date", columns="point", values="precip_mm")
    Tst = st_.pivot(index="date", columns="point", values="tmean_c")
    rows = []
    for run in sorted(r.run.unique()):
        t = pd.Timestamp(run)
        if t < pd.Timestamp("2024-03-16") or t > pd.Timestamp("2025-12-16"):
            continue
        fr = r[r.run == run]
        fP = fr.pivot(index="date", columns="point", values="precip_mm")
        fT = fr.pivot(index="date", columns="point", values="tmean_c")
        fP, fT = fP[fP.index > t], fT[fT.index > t].ffill()
        for c in fP.columns:
            fP[c] = fP[c].fillna(pd.Series(fP.index.month, index=fP.index).map(clim[c]))
        ops_end = t - pd.Timedelta(days=6)
        ix = pd.date_range("2016-11-01", t + pd.Timedelta(days=14))
        simC = {}
        for b in BS:
            pts = BASINS[b][0]
            pl = pd.concat([pb[b][pb[b].index <= ops_end],
                            Pst[pts].mean(axis=1)[(Pst.index > ops_end) & (Pst.index <= t)],
                            fP[pts].mean(axis=1)]).reindex(ix).fillna(pb[b].reindex(ix)).fillna(0.0)
            tl = pd.concat([tb[b][tb[b].index <= ops_end],
                            Tst[pts].mean(axis=1)[(Tst.index > ops_end) & (Tst.index <= t)],
                            fT[pts].mean(axis=1)]).reindex(ix).fillna(tb[b].reindex(ix)).ffill()
            simC[b] = sim_series(pl, tl, b, par, ix)
        incC, incE = inc_from(simC, t), inc_from(simE, t)
        for h in H:
            tt = t + pd.Timedelta(days=h)
            y = L.get(tt, np.nan) - L[t]
            if not np.isfinite(y):
                continue
            fC = feats(t, h, obs, incC, W, L)
            fE = feats(t, h, obs, incE, W, L)
            fB = [fC[0], fC[1], fC[-2], fC[-1]]
            rows.append({"run": t.date(), "h": h, "N": abs(y),
                         "B": abs(np.dot(coef[("B", h)], fB) - y),
                         "C": abs(np.dot(coef[("C", h)], fC) - y),
                         "E": abs(np.dot(coef[("C", h)], fE) - y),
                         "Cs": abs(np.dot(coefS[h], fC) - y),
                         "pC": float(np.dot(coef[("C", h)], fC)), "pCs": float(np.dot(coefS[h], fC))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(BASE, "sluzhebni", "m4v2_izglazhdane_redove.csv"), index=False)
    tab = df.groupby("h")[["N", "C", "Cs"]].mean().round(1)
    tab["n"] = df.groupby("h").size()
    print("\nСредна абсолютна грешка (см), Лом, 2024-03..2025-12: C сега, Cs изгладено")
    print(tab.to_string())
    for a_, z_ in [(1, 1), (2, 3), (4, 6), (7, 10), (11, 14)]:
        s_ = df[(df.h >= a_) & (df.h <= z_)]
        print("дни %d-%d: C %.1f  Cs %.1f" % (a_, z_, s_.C.mean(), s_.Cs.mean()))
    p = df.pivot(index="run", columns="h", values="pC"); ps = df.pivot(index="run", columns="h", values="pCs")
    print("средна |скок| между ден 5 и 6: C %.1f  Cs %.1f см" % ((p[6] - p[5]).abs().mean(), (ps[6] - ps[5]).abs().mean()))
    print("средна |скок| между съседни дни (всички): C %.1f  Cs %.1f см" % (p.diff(axis=1).abs().mean().mean(), ps.diff(axis=1).abs().mean().mean()))
    pd.DataFrame({"h": list(H), **{"c%d" % i: [coefS[h][i] for h in H] for i in range(len(coefS[1]))}}).to_csv(
        os.path.join(BASE, "sluzhebni", "m4v2_izglazheni_koef.csv"), index=False)


if __name__ == "__main__":
    main()
