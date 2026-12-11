# -*- coding: utf-8 -*-
"""M4v2, стъпка 2. Настройка на воден баланс тип HBV за всеки подбасейн.
Вход: ERA5 (data/meteo/era5_all.csv) и измерени дневни оттоци DanubeHIS (data/upstream/upstream_daily.csv).
Настройка 2016-11..2023-12, независима проверка 2024-01..2025-12.
Изход: data/meteo/hbv_params.json и таблица с качеството (KGE, NSE)."""
import json, os, sys
import numpy as np, pandas as pd
from numba import njit
from scipy.optimize import differential_evolution

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# подбасейн: (точки, станция, приблизителна площ km2)
BASINS = {
    "updr":   (["upper_%d" % i for i in range(1, 8)] + ["drava_1", "drava_2", "drava_3"], "QD_Bogojevo", 251600.0),
    "tisa":   (["tisa_%d" % i for i in range(1, 7)], "QD_TisaSenta", 141700.0),
    "sava":   (["sava_%d" % i for i in range(1, 6)], "QD_SavaSMitrovica", 88000.0),
    "morava": (["morava_1", "morava_2", "morava_3"], "QD_MoravaLjubicevski", 37300.0),
    "timok":  (["timok_1"], "QD_TimokZajecar", 3600.0),
}
NAMES = ["TT", "CFMAX", "FC", "BETA", "LP", "CET", "K1", "K2", "PERC", "MAXBAS", "PCF", "QB"]
LOW = np.array([-2.0, 1.0, 50.0, 1.0, 0.3, 0.02, 0.01, 0.001, 0.0, 1.0, 0.6, 0.0])
UPP = np.array([2.0, 8.0, 500.0, 6.0, 1.0, 0.40, 0.50, 0.100, 4.0, 15.0, 1.6, 0.6])


@njit(cache=True)
def hbv(P, T, p, s0):
    """Дневен HBV. P мм/ден, T °C. Връща отток мм/ден и крайното състояние [сняг, вода в снега, почва, горна, долна].
    QB е постоянен приток в мм/ден (подземни води и язовири, които не се виждат във валежа)."""
    TT, CFMAX, FC, BETA, LP, CET, K1, K2, PERC, MAXBAS, PCF, QB = p
    n = P.shape[0]
    sp, wc, sm, suz, slz = s0[0], s0[1], s0[2], s0[3], s0[4]
    qg = np.zeros(n)
    for i in range(n):
        pr = P[i] * PCF
        t = T[i]
        if t < TT:
            sp += pr
            rain = 0.0
        else:
            rain = pr
        melt = 0.0
        if t > TT:
            melt = min(sp, CFMAX * (t - TT))
            sp -= melt
        inp = rain + melt
        r = inp * (sm / FC) ** BETA if sm > 0 else 0.0
        sm += inp - r
        if sm > FC:
            r += sm - FC
            sm = FC
        pet = CET * max(t, 0.0) * 1.0
        et = pet * min(sm / (LP * FC), 1.0)
        et = min(et, sm)
        sm -= et
        suz += r
        perc = min(PERC, suz)
        suz -= perc
        slz += perc
        q1 = K1 * suz
        suz -= q1
        q2 = K2 * slz
        slz -= q2
        qg[i] = q1 + q2 + QB
    # триъгълно пренасяне по реката
    mb = MAXBAS
    m = int(np.ceil(mb))
    w = np.zeros(m)
    for k in range(m):
        a, b = k, min(k + 1.0, mb)
        # площ под триъгълник с основа mb между a и b
        def_tri = 0.0
        steps = 20
        for j in range(steps):
            x = a + (b - a) * (j + 0.5) / steps
            h = 1.0 - abs(2.0 * x / mb - 1.0)
            def_tri += max(h, 0.0) * (b - a) / steps
        w[k] = def_tri
    w = w / w.sum()
    q = np.zeros(n)
    for i in range(n):
        acc = 0.0
        for k in range(m):
            if i - k >= 0:
                acc += w[k] * qg[i - k]
        q[i] = acc
    return q, np.array([sp, wc, sm, suz, slz])


def kge(sim, obs):
    r = np.corrcoef(sim, obs)[0, 1]
    a = sim.std() / obs.std()
    b = sim.mean() / obs.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)


def nse(sim, obs):
    return 1 - ((sim - obs) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()


def load():
    e = pd.read_csv(os.path.join(BASE, "data", "meteo", "era5_all.csv"), parse_dates=["date"])
    P = e.pivot(index="date", columns="point", values="precip_mm")
    T = e.pivot(index="date", columns="point", values="tmean_c")
    u = pd.read_csv(os.path.join(BASE, "data", "upstream", "upstream_daily.csv"), parse_dates=["d"]).set_index("d")
    return P, T, u


def main():
    P, T, u = load()
    idx = P.index
    out, rep = {}, []
    tr = (idx >= "2017-01-01") & (idx <= "2023-12-31")
    te = (idx >= "2024-01-01") & (idx <= "2025-12-31")
    for b, (pts, st, area) in BASINS.items():
        p = P[pts].mean(axis=1).values.astype(float)
        t = T[pts].mean(axis=1).values.astype(float)
        obs = u[st].reindex(idx).values.astype(float)
        conv = area / 86.4   # мм/ден -> m3/s
        s0 = np.array([0.0, 0.0, 100.0, 10.0, 50.0])
        mtr = tr & ~np.isnan(obs)
        mte = te & ~np.isnan(obs)

        def cost(x):
            q, _ = hbv(p, t, x, s0)
            return -kge(q[mtr] * conv, obs[mtr])

        res = differential_evolution(cost, list(zip(LOW, UPP)), seed=1, maxiter=120, popsize=20, tol=1e-6, polish=False)
        q, _ = hbv(p, t, res.x, s0)
        qs = q * conv
        rep.append((b, st, round(kge(qs[mtr], obs[mtr]), 3), round(nse(qs[mtr], obs[mtr]), 3),
                    round(kge(qs[mte], obs[mte]), 3), round(nse(qs[mte], obs[mte]), 3)))
        out[b] = {"points": pts, "station": st, "area_km2": area, "params": dict(zip(NAMES, map(float, res.x)))}
        print(rep[-1], flush=True)
    json.dump(out, open(os.path.join(BASE, "data", "meteo", "hbv_params.json"), "w"), indent=1)
    df = pd.DataFrame(rep, columns=["basin", "station", "KGE_2017_23", "NSE_2017_23", "KGE_2024_25", "NSE_2024_25"])
    df.to_csv(os.path.join(BASE, "sluzhebni", "hbv_kachestvo.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
