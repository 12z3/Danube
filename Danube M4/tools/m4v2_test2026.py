# -*- coding: utf-8 -*-
"""M4v2, стъпка 4. Проверка в сушата на 2026 направо за Козлодуй и сравнение с публикуваната прогноза на M3.
Коефициентите са от 2020-2023 (без промяна). Валежът за 2026 е само от кратките срокове на прогнозите,
защото ERA5 е изтеглен до 2025-12-31. Така е и на живо.
Оттоци горе: данни в реално време от DanubeHIS. За Тиса няма такива, затова Тиса = Смедерево - Нови Сад - Сава.
Тимок в реално време почти липсва, затова за него се ползва само HBV."""
import json, os
import numpy as np, pandas as pd
from hbv_calib import BASINS, load
from m4v2_backtest import routed_split
from m4v2_backtest2 import sim_series, BS

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = range(1, 15)


def main():
    P, T, u = load()
    par = json.load(open(os.path.join(BASE, "data", "meteo", "hbv_params.json")))
    cj = json.load(open(os.path.join(BASE, "data", "meteo", "m4v2_coef.json")))
    W = {b: np.array(v) for b, v in cj["W"].items()}
    coef = {k: np.array(v) for k, v in cj["coef"].items()}
    fl = pd.read_csv(os.path.join(BASE, "data", "d3", "forecast_log.csv"), parse_dates=["date"]).set_index("date")
    K = fl.koz_cm.astype(float)
    la = pd.read_csv(os.path.join(BASE, "data", "d3", "live_anchor_cache.csv"), parse_dates=["date"]).set_index("date").koz
    K = K.combine_first(la.astype(float)).sort_index()

    rt = {"updr": u.Q_Bogojevo, "sava": u.Q_SavaSMitrovica, "morava": u.Q_MoravaLjubicevski,
          "tisa": u.Q_Smederevo - u.Q_NoviSad - u.Q_SavaSMitrovica, "timok": None}

    r = pd.read_csv(os.path.join(BASE, "data", "meteo", "runs_all.csv"), parse_dates=["run", "date"])
    r["lead"] = (r.date - r.run).dt.days
    clim = P.groupby(P.index.month).mean()
    st_ = r[(r.lead >= 1) & (r.lead <= 3)].sort_values("run").drop_duplicates(["point", "date"], keep="last")
    Pst = st_.pivot(index="date", columns="point", values="precip_mm")
    Tst = st_.pivot(index="date", columns="point", values="tmean_c")
    end_e = pd.Timestamp("2025-12-31")
    rows = []
    for run in sorted(r.run.unique()):
        t = pd.Timestamp(run)
        if t < pd.Timestamp("2026-08-28") or t not in K.index or (t - pd.Timedelta(days=3)) not in K.index:
            continue
        fr = r[r.run == run]
        fP = fr.pivot(index="date", columns="point", values="precip_mm")
        fT = fr.pivot(index="date", columns="point", values="tmean_c")
        fP, fT = fP[fP.index > t], fT[fT.index > t].ffill()
        for c in fP.columns:
            fP[c] = fP[c].fillna(pd.Series(fP.index.month, index=fP.index).map(clim[c]))
        ix = pd.date_range("2016-11-01", t + pd.Timedelta(days=14))
        last = t - pd.Timedelta(days=1)
        obs, inc = {}, {}
        for b in BS:
            pts = BASINS[b][0]
            pe, te = P[pts].mean(axis=1), T[pts].mean(axis=1)
            pl = pd.concat([pe[pe.index <= end_e], Pst[pts].mean(axis=1)[(Pst.index > end_e) & (Pst.index <= t)],
                            fP[pts].mean(axis=1)]).reindex(ix).fillna(0.0)
            tl = pd.concat([te[te.index <= end_e], Tst[pts].mean(axis=1)[(Tst.index > end_e) & (Tst.index <= t)],
                            fT[pts].mean(axis=1)]).reindex(ix).ffill()
            sim = sim_series(pl, tl, b, par, ix)
            inc[b] = sim - sim[last]
            o = rt[b].reindex(ix) if rt[b] is not None else pd.Series(np.nan, ix)
            o = o.where(o.index <= last)
            if not np.isfinite(o.get(last, np.nan)):
                o = o.ffill()
            if not np.isfinite(o.get(last, np.nan)):
                o = sim.where(sim.index <= last)   # няма измерване: ползва се HBV
            obs[b] = o.interpolate(limit_area="inside")
        d1 = K[t] - K.get(t - pd.Timedelta(days=1), np.nan)
        d3 = K[t] - K[t - pd.Timedelta(days=3)]
        for h in H:
            tt = t + pd.Timedelta(days=h)
            if tt not in K.index:
                continue
            y = K[tt] - K[t]
            sk, sf = routed_split(obs, inc, t, h, W)
            fC = np.array([1.0, sk] + [sf[b] for b in BS] + [d1, d3])
            fB = np.array([1.0, sk, d1, d3])
            m3 = fl.get("pub_c%d" % h, pd.Series(dtype=float)).get(t, np.nan)
            rows.append({"run": t.date(), "h": h, "N": abs(y), "B": abs(coef["B_%d" % h] @ fB - y),
                         "C": abs(coef["C_%d" % h] @ fC - y), "M3": abs(m3 - y) if np.isfinite(m3) else np.nan,
                         "real": y, "C_pr": coef["C_%d" % h] @ fC, "M3_pr": m3})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(BASE, "sluzhebni", "m4v2_test2026_redove.csv"), index=False)
    tab = df.groupby("h")[["N", "B", "C"]].mean().round(1)
    tab["n"] = df.groupby("h").size()
    sub = df.dropna(subset=["M3"])
    tab["C_sM3"] = sub.groupby("h").C.mean().round(1)
    tab["M3"] = sub.groupby("h").M3.mean().round(1)
    tab["n_M3"] = sub.groupby("h").size()
    print("Средна абсолютна грешка (см), Козлодуй, пускания 2026-08-28..2026-11-16:")
    print(tab.to_string())
    tab.to_csv(os.path.join(BASE, "sluzhebni", "m4v2_test2026.csv"))


if __name__ == "__main__":
    main()
