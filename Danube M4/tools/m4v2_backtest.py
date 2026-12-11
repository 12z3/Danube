# -*- coding: utf-8 -*-
"""M4v2, стъпка 3. Честна проверка: помага ли прогнозата на валежа за дни 7-14?
Цел: промяната на нивото в Лом (Козлодуй следва Лом с наклон около 1.05).
Методи:
  N  без промяна
  B  само реката: измерените оттоци горе по течението (като M4v1), за бъдещето приема последното измерване
  C  B плюс HBV, задвижен с реалната прогноза ECMWF от деня на пускането (без поглед в бъдещето)
  E  като C, но с реално паднал валеж (ERA5). Горна граница, недостижима на живо.
  O  измерените бъдещи оттоци горе. Горна граница на самата река.
Настройка на връзките 2020-2023. Проверка на пусканията 2024-03-16 .. 2025-12-16."""
import json, os
import numpy as np, pandas as pd
from hbv_calib import hbv, BASINS, load

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = range(1, 15)
KMAX = 8


def kernels(u, L):
    dL = L.diff()
    W = {}
    for b, (_, st, _) in BASINS.items():
        dq = u[st].diff()
        c = np.array([dL.loc["2020":"2023"].corr(dq.shift(k).loc["2020":"2023"]) for k in range(KMAX)])
        c = np.clip(c, 0, None)
        W[b] = c / c.sum()
    return W


def routed_split(Qobs, Qfut, t, h, W):
    """Пренесена промяна спрямо t-1, разделена: измерена част (дни до t-1) и бъдеща част по подбасейни (дни от t)."""
    last = t - pd.Timedelta(days=1)
    sk, sf = 0.0, {}
    for b, w in W.items():
        ref = Qobs[b].get(last, np.nan)
        f = 0.0
        for k, wk in enumerate(w):
            d = t + pd.Timedelta(days=h - k)
            if d <= last:
                sk += wk * (Qobs[b].get(d, np.nan) - ref)
            else:
                f += wk * Qfut[b].get(d, np.nan)
        sf[b] = f
    return sk, sf


def routed(Qb, t, h, W):
    """Сума по подбасейни на пренесената промяна на оттока спрямо деня t-1 за хоризонт h."""
    s = 0.0
    for b, w in W.items():
        q = Qb[b]
        ref = q.get(t - pd.Timedelta(days=1), np.nan)
        for k, wk in enumerate(w):
            d = t + pd.Timedelta(days=h - k)
            s += wk * (q.get(d, np.nan) - ref)
    return s


def main():
    P, T, u = load()
    par = json.load(open(os.path.join(BASE, "data", "meteo", "hbv_params.json")))
    L = pd.read_csv(os.path.join(BASE, "data", "bg_levels.csv"), parse_dates=["date"]).set_index("date").lom.astype(float)
    W = kernels(u, L)
    print("Ядра на пренасяне (ден 0..7):")
    for b, w in W.items():
        print("  %-7s" % b, np.round(w, 2))
    obs = {b: u[st] for b, (_, st, _) in BASINS.items()}

    # прогнози ECMWF
    r = pd.read_csv(os.path.join(BASE, "data", "meteo", "runs_all.csv"), parse_dates=["run", "date"])
    r["lead"] = (r.date - r.run).dt.days
    clim = P.groupby(P.index.month).mean()
    runs = sorted(r.run.unique())
    # непрекъснат ред от кратките срокове (ден 1-3) на поредните пускания: замества ERA5 за последните дни
    st_ = r[(r.lead >= 1) & (r.lead <= 3)].sort_values("run").drop_duplicates(["point", "date"], keep="last")
    Pst = st_.pivot(index="date", columns="point", values="precip_mm")
    Tst = st_.pivot(index="date", columns="point", values="tmean_c")

    def basin_series(pts, pr, tm):
        return pr[pts].mean(axis=1), tm[pts].mean(axis=1)

    # ---- регресия 2020-2023: dL(h) = a + b*S + g1*dL1 + g3*dL3, отделно за B и за O/C/E
    days_tr = pd.date_range("2020-01-10", "2023-12-15", freq="D")
    coef = {}
    XY = {(m, h): ([], []) for m in ("B", "O") for h in H}
    for t in days_tr:
        if t - pd.Timedelta(days=3) not in L.index:
            continue
        d1 = L[t] - L[t - pd.Timedelta(days=1)]
        d3 = L[t] - L[t - pd.Timedelta(days=3)]
        kn = {b: obs[b].where(obs[b].index <= t - pd.Timedelta(days=1)).ffill() for b in obs}
        for meth, Qb in (("B", kn), ("O", obs)):
            for h in H:
                tt = t + pd.Timedelta(days=h)
                if tt not in L.index:
                    continue
                s = routed(Qb, t, h, W)
                yy = L[tt] - L[t]
                if np.isfinite([s, d1, d3, yy]).all():
                    XY[(meth, h)][0].append([1, s, d1, d3]); XY[(meth, h)][1].append(yy)
    for key, (X, y) in XY.items():
        coef[key] = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
    print("Наклон dL/dQ (см на m3/s), метод O:", [round(coef[("O", h)][1], 3) for h in (1, 4, 7, 10, 14)])

    # ---- проверка
    rows = []
    for run in runs:
        t = pd.Timestamp(run)
        if t < pd.Timestamp("2024-03-16") or t > pd.Timestamp("2025-12-16"):
            continue
        if t not in L.index or t - pd.Timedelta(days=3) not in L.index:
            continue
        fr = r[r.run == run]
        fP = fr.pivot(index="date", columns="point", values="precip_mm")
        fT = fr.pivot(index="date", columns="point", values="tmean_c")
        fP = fP[fP.index > t]
        fT = fT[fT.index > t].ffill()
        for c in fP.columns:  # липсващи дни 10-14: месечна климатична норма
            fP[c] = fP[c].fillna(pd.Series(fP.index.month, index=fP.index).map(clim[c]))
        ops_end = t - pd.Timedelta(days=6)
        sims = {}
        for b, (pts, st, area) in BASINS.items():
            conv = area / 86.4
            p = np.array(list(par[b]["params"].values()))
            pe, te = basin_series(pts, P, T)
            # живо: ERA5 до t-6, после кратките срокове на прогнозите до t, после прогнозата от пускането t
            ps, ts_ = basin_series(pts, Pst, Tst)
            pf, tf = basin_series(pts, fP, fT)
            idx = pd.date_range("2016-11-01", t + pd.Timedelta(days=14))
            pl = pd.concat([pe[pe.index <= ops_end], ps[(ps.index > ops_end) & (ps.index <= t)], pf]).reindex(idx)
            tl = pd.concat([te[te.index <= ops_end], ts_[(ts_.index > ops_end) & (ts_.index <= t)], tf]).reindex(idx)
            pl = pl.fillna(pe.reindex(idx)).fillna(0.0)
            tl = tl.fillna(te.reindex(idx)).ffill()
            qc, _ = hbv(pl.values, tl.values, p, np.array([0.0, 0.0, 100.0, 10.0, 50.0]))
            qe, _ = hbv(pe.reindex(idx).fillna(0.0).values, te.reindex(idx).ffill().values, p, np.array([0.0, 0.0, 100.0, 10.0, 50.0]))
            sims[b] = (pd.Series(qc * conv, idx), pd.Series(qe * conv, idx))
        known = {b: obs[b].where(obs[b].index <= t - pd.Timedelta(days=1)).ffill() for b in obs}
        Qc, Qe = {}, {}
        for b in obs:
            last = t - pd.Timedelta(days=1)
            base = known[b].get(last, np.nan)
            for name, k in (("C", 0), ("E", 1)):
                sim = sims[b][k]
                fut = base + (sim - sim[last])
                ser = known[b].copy().reindex(sim.index)
                ser[sim.index >= t] = fut[sim.index >= t]
                (Qc if name == "C" else Qe)[b] = ser
        d1 = L[t] - L[t - pd.Timedelta(days=1)]
        d3 = L[t] - L[t - pd.Timedelta(days=3)]
        for h in H:
            tt = t + pd.Timedelta(days=h)
            if tt not in L.index or not np.isfinite(L[tt]):
                continue
            y = L[tt] - L[t]
            res = {"run": t.date(), "h": h, "N": abs(y)}
            for meth, Qb, cf in (("B", known, "B"), ("C", Qc, "O"), ("E", Qe, "O"), ("O", obs, "O")):
                s = routed(Qb, t, h, W)
                a = coef[(cf, h)]
                res[meth] = abs(a[0] + a[1] * s + a[2] * d1 + a[3] * d3 - y)
            rows.append(res)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(BASE, "sluzhebni", "m4v2_backtest_redove.csv"), index=False)
    tab = df.groupby("h")[["N", "B", "C", "E", "O"]].mean().round(1)
    tab["n"] = df.groupby("h").size()
    tab["C_vs_B_%"] = (100 * (tab.C - tab.B) / tab.B).round(0)
    print("\nСредна абсолютна грешка (см), Лом, пускания 2024-03..2025-12:")
    print(tab.to_string())
    tab.to_csv(os.path.join(BASE, "sluzhebni", "m4v2_backtest.csv"))


if __name__ == "__main__":
    main()
