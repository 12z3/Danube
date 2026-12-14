# -*- coding: utf-8 -*-
"""
DanubeM4_v2 - прогноза за котата на Дунав при Козлодуй (1..14 дни) с валеж и воден баланс.

Как е построена (обосновка: PROGRESS.md, тестове в tools/):
  - Дни 1-6: прогнозата на DanubeM_3 без промяна (бюлетинът на ИАППД, най-добрата проверена).
  - Дни 7-14: M4v2(h) = M3(6) + [P(h) - P(6)], където P е промяната на нивото по физичния модел:
      1. Воден баланс тип HBV за 5 подбасейна (Горен Дунав с Драва, Тиса, Сава, Велика Морава, Тимок):
         сняг, почвена влага, отток. Настроен по ERA5 и измерените оттоци 2017-2023 (tools/hbv_calib.py).
      2. Задвижва се с прогнозата на ECMWF IFS 9 km за 15 дни (Open-Meteo).
      3. Измерените оттоци горе по течението (DanubeHIS) дават известната част. HBV дава само бъдещия прираст.
      4. Пренасяне до Козлодуй с ядра от данните и линейна връзка, настроена 2020-2023.
    Проверка с архивирани реални прогнози (без поглед в бъдещето):
      2024-03..2025-12, Лом: грешката в дни 7-14 е с 34-41% по-малка от тази на модел само по реката.
      2026 (суша), Козлодуй: с 26-35% по-малка от „без промяна“. Срещу публикуваната M3 (малко случаи):
      ден 8: 18.5 срещу 21.6 см, ден 10: 23.9 срещу 29.7, ден 12: 35.3 срещу 41.1, ден 14: 39.5 срещу 46.7.
  - Поясът 95% е този на M3, преместен около новата стойност.

Пускане: чрез run_all.py (след M3 и M4v1) или  python3 DanubeM4_v2.py
Пише само в "Danube M4": data/meteo/ops_meteo.csv, data/upstream/upstream_live.csv,
data/m4v2_forecast_log.csv, output/.
Данните за времето са от Open-Meteo (безплатно за нетърговска употреба).
"""
import os, re, sys, json, datetime as dt, urllib.request, urllib.parse
import numpy as np, pandas as pd

import DanubeM4_v1 as v1

BASE = os.path.dirname(os.path.abspath(__file__))
MET = os.path.join(BASE, "data", "meteo")
OPS = os.path.join(MET, "ops_meteo.csv")
UPL = os.path.join(BASE, "data", "upstream", "upstream_live.csv")
LOG2 = os.path.join(BASE, "data", "m4v2_forecast_log.csv")
OUT = os.path.join(BASE, "output")
TODAY = v1.TODAY
H_BASE = 6
# точки за осредняване (същите като в tools/download_meteo.py)
POINTS = {
    "upper_1": (48.4, 10.9), "upper_2": (47.4, 11.4), "upper_3": (48.0, 13.0), "upper_4": (47.8, 14.5),
    "upper_5": (48.3, 16.2), "upper_6": (48.7, 18.6), "upper_7": (47.4, 17.3),
    "drava_1": (46.7, 13.6), "drava_2": (46.5, 15.6), "drava_3": (46.0, 17.4),
    "tisa_1": (48.2, 23.6), "tisa_2": (47.6, 22.6), "tisa_3": (46.6, 24.2), "tisa_4": (46.4, 21.6),
    "tisa_5": (48.6, 21.3), "tisa_6": (47.0, 20.4),
    "sava_1": (46.1, 14.6), "sava_2": (45.4, 15.8), "sava_3": (44.4, 17.6), "sava_4": (43.8, 19.0),
    "sava_5": (45.0, 19.2),
    "morava_1": (43.1, 21.9), "morava_2": (43.7, 20.6), "morava_3": (44.2, 21.1),
    "timok_1": (43.8, 22.3),
    "local_1": (44.8, 21.8), "local_2": (45.1, 22.3), "local_3": (43.9, 23.0),
}
BS = ["updr", "tisa", "sava", "morava", "timok"]
S0 = [0.0, 0.0, 100.0, 10.0, 50.0]
STN = {"RS42020": "Bogojevo", "RS42035": "NoviSad", "RS42055": "Smederevo", "RS45090": "SMitrovica",
       "RS47090": "Ljubicevski", "RS42929": "Zajecar"}


# ---------------------------------------------------------------- воден баланс (същият като в tools/hbv_calib.py)
def hbv(P, T, p):
    TT, CFMAX, FC, BETA, LP, CET, K1, K2, PERC, MAXBAS, PCF, QB = p
    sp, wc, sm, suz, slz = S0
    qg = np.zeros(len(P))
    for i in range(len(P)):
        pr, t = P[i] * PCF, T[i]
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
        et = min(CET * max(t, 0.0) * min(sm / (LP * FC), 1.0), sm)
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
    m = int(np.ceil(MAXBAS))
    w = np.zeros(m)
    for k in range(m):
        a, b = k, min(k + 1.0, MAXBAS)
        s = 0.0
        for j in range(20):
            x = a + (b - a) * (j + 0.5) / 20
            s += max(1.0 - abs(2.0 * x / MAXBAS - 1.0), 0.0) * (b - a) / 20
        w[k] = s
    w /= w.sum()
    q = np.zeros(len(P))
    for k in range(m):
        q[k:] += w[k] * qg[:len(P) - k]
    return q


# ---------------------------------------------------------------- данни на живо
def fetch_meteo(par):
    """Прогноза ECMWF IFS 9 km за 28-те точки: 10 минали и 15 бъдещи дни. Връща таблица P_, T_ по подбасейни."""
    keys = [k for b in BS for k in par[b]["points"]]
    q = {"latitude": ",".join(str(POINTS[k][0]) for k in keys), "longitude": ",".join(str(POINTS[k][1]) for k in keys),
         "daily": "precipitation_sum,temperature_2m_mean", "models": "ecmwf_ifs", "past_days": 10,
         "forecast_days": 15, "timezone": "GMT"}
    url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q)
    raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "DanubeM4"}), timeout=90).read()
    js = json.loads(raw)
    if isinstance(js, dict):
        js = [js]
    frames = {}
    for k, part in zip(keys, js):
        d = part["daily"]
        frames[k] = pd.DataFrame({"P": d["precipitation_sum"], "T": d["temperature_2m_mean"]},
                                 index=pd.to_datetime(d["time"]), dtype=float)
    out = {}
    for b in BS:
        pp = pd.concat([frames[k]["P"] for k in par[b]["points"]], axis=1)
        tt = pd.concat([frames[k]["T"] for k in par[b]["points"]], axis=1)
        out["P_" + b] = pp.mean(axis=1)
        out["T_" + b] = tt.mean(axis=1)
    df = pd.DataFrame(out)
    df.index.name = "date"
    return df


def fetch_upstream():
    """Последните оттоци от danubehis.org/latest-results/Q за 6 станции. Връща {име: (дата, Q)}."""
    import time
    for opit in (1, 2):   # при временна грешка на сайта: втори опит след 30 s
        try:
            raw = urllib.request.urlopen(urllib.request.Request("https://www.danubehis.org/latest-results/Q",
                                                                headers={"User-Agent": "Mozilla/5.0 (DanubeM4)"}), timeout=60).read()
            break
        except Exception as e:
            if opit == 2:
                raise
            print(" [Оттоци] DanubeHIS не отговаря (опит 1): %s, нов опит след 30 s" % str(e)[:80])
            time.sleep(30)
    txt = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), raw.decode("utf-8", "replace")).replace("\\/", "/")
    res = {}
    for code, name in STN.items():
        m = re.search(code + r"_HYDRO<br />.{0,400}?(\d{4}-\d{2}-\d{2}) \d{2}:\d{2}<br /><strong>([\d,\.]+) m", txt, re.S)
        if m:
            res[name] = (m.group(1), float(m.group(2).replace(",", "")))
    return res


def update_files(par, offline):
    ops = pd.read_csv(OPS, index_col=0, parse_dates=True)
    fc = None
    if not offline:
        try:
            fc = fetch_meteo(par)
            past = fc[fc.index < pd.Timestamp(TODAY)]
            ops = pd.concat([ops[~ops.index.isin(past.index)], past]).sort_index()
            ops.round(3).to_csv(OPS)
            print(" [Времето] Прогноза ECMWF до %s, минали дни до %s записани." % (
                fc.index[-1].strftime("%d.%m.%Y"), past.index[-1].strftime("%d.%m.%Y")))
        except Exception as e:
            print(" [Времето] Open-Meteo не отговаря: %s" % str(e)[:120])
        try:
            got = fetch_upstream()
            up = pd.read_csv(UPL, index_col=0, parse_dates=True)
            for name, (d, qv) in got.items():
                up.loc[pd.Timestamp(d), name] = qv
            up.sort_index().to_csv(UPL)
            print(" [Оттоци] %s" % ", ".join("%s %s: %.0f" % (n, d[5:], qv) for n, (d, qv) in got.items()))
        except Exception as e:
            print(" [Оттоци] DanubeHIS не отговаря: %s" % str(e)[:120])
    return ops, fc


# ---------------------------------------------------------------- физичната част
def physics(par, cj, ops, fc, koz):
    W = {b: np.array(cj["W"][b]) for b in BS}
    coef = {k: np.array(v) for k, v in cj["coef"].items()}
    t = pd.Timestamp(TODAY)
    last = t - pd.Timedelta(days=1)
    if fc is None or fc.index[-1] < t + pd.Timedelta(days=13):
        print(" [Физика] Няма прогноза на валежа - M4v2 = M3.")
        return None
    met = pd.concat([ops[ops.index < t], fc[fc.index >= t]])
    ix = pd.date_range(met.index[0], t + pd.Timedelta(days=14))
    met = met.reindex(ix)
    up = pd.read_csv(UPL, index_col=0, parse_dates=True).reindex(ix)
    rt = {"updr": up.Bogojevo, "sava": up.SMitrovica, "morava": up.Ljubicevski,
          "tisa": None, "timok": up.Zajecar}
    # Тиса: няма измерване в реално време, а разликата Смедерево - Нови Сад - Сава е ненадеждна
    # (Смедерево е в подпора от Железни врата). Затова за Тиса се ползва само водният баланс.
    # Проверка 2026: дни 6-14 без промяна, дни 1-5 малко по-точно (tools/m4v2_test2026_tisaHBV.py).
    obs, inc = {}, {}
    for b in BS:
        p = list(par[b]["params"].values())
        q = hbv(met["P_" + b].fillna(0.0).values, met["T_" + b].ffill().values, p) * par[b]["area_km2"] / 86.4
        sim = pd.Series(q, ix)
        inc[b] = sim - sim[last]
        o = rt[b].where(rt[b].index <= last).interpolate(limit_area="inside") if rt[b] is not None else pd.Series(np.nan, ix)
        if not np.isfinite(o.get(last, np.nan)):
            o = o.ffill()
        if not np.isfinite(o.get(last, np.nan)) or o.loc[last - pd.Timedelta(days=8):last].isna().any():
            o = sim.where(sim.index <= last)       # няма измерване: ползва се HBV
        obs[b] = o
    # Един липсващ ден на водомера (напр. блокирало пускане) се попълва по права линия между
    # съседните дни. Само за изчисленията тук, кешът на M3 не се променя.
    # При дублирана дата (напр. две пускания в един ден) се взима последният запис.
    koz = koz[~koz.index.duplicated(keep="last")]
    koz = koz.sort_index().asfreq("D").interpolate(limit=1, limit_area="inside")
    d1 = koz.get(t, np.nan) - koz.get(t - pd.Timedelta(days=1), np.nan)
    d3 = koz.get(t, np.nan) - koz.get(t - pd.Timedelta(days=3), np.nan)
    if not np.isfinite([d1, d3]).all():
        print(" [Физика] Няма водомер Козлодуй за днес и 3 дни назад - M4v2 = M3.")
        return None
    res = {}
    for h in range(1, 15):
        sk, sf = 0.0, {}
        for b in BS:
            ref = obs[b][last]
            f = 0.0
            for k, wk in enumerate(W[b]):
                d = t + pd.Timedelta(days=h - k)
                if d <= last:
                    sk += wk * (obs[b][d] - ref)
                else:
                    f += wk * inc[b][d]
            sf[b] = f
        x = np.array([1.0, sk] + [sf[b] for b in BS] + [d1, d3])
        res[h] = float(coef["C_%d" % h] @ x)
    return res


KALAFAT_VKL = False   # кандидатът по Калафат е спрян на 09.12.2026
K_ORY = 1.02   # промяна на Козлодуй / промяна на Оряхово (историческа оценка, не е напасвана по вълната)


def kandidat_buletin():
    """КАНДИДАТ В ПРОВЕРКА (не влиза в прогнозата на M4v2):
    промяната на Козлодуй за дни 2-6 = 1.02 x промяната на бюлетина на ИАППД за Оряхово спрямо ден 1.
    Анализ 23.11.2026 (sluzhebni/analiz_dni_1_7_23-11-2026.txt): във вълната 17-22.11 M3 пренася само 0.63
    от промяната на бюлетина. Решение дали да замени M3 за дни 2-6 - по дневника на разликите, не по-рано от 05.12.2026.
    Връща {ден: промяна в см спрямо ден 1} или None."""
    f = os.path.join(BASE, "data", "bulletin_iappd.csv")
    if not os.path.exists(f):
        return None
    b = pd.read_csv(f)
    b = b[(b.station == "Оряхово") & (b.issue == TODAY.isoformat())]
    if b.empty:
        return None
    fc = {(dt.date.fromisoformat(d) - TODAY).days: float(v) for d, v in zip(b.date, b.fc)}
    if 1 not in fc:
        return None
    return {h: K_ORY * (fc[h] - fc[1]) for h in range(2, 7) if h in fc}


def kandidat_kalafat():
    """ВТОРИ КАНДИДАТ В ПРОВЕРКА (не влиза в прогнозата на M4v2): корекция на M3 за дни 1-6 по промяната на Калафат.
    Грешка на M3 = a + b1 x dKalafat(1 ден) + b2 x dKalafat(2 дни), настроено по дневника 2026-08..16.11
    с данни DanubeHIS (data/kalafat_koef.json). Проверка с оставяне на един случай: ден 3 4.9 -> 3.9 см, ден 6 14.8 -> 12.7.
    На живо Калафат е от архива на чуждестранния участък (ИАППД). Ако днешното число още не е въведено,
    се ползват коефициентите за 1 ден закъснение. Връща ({ден: корекция в см}, дата на Калафат) или (None, причина)."""
    f = os.path.join(BASE, "data", "chuzhdestranen_uchastak.csv")
    kf = os.path.join(BASE, "data", "kalafat_koef.json")
    if not (os.path.exists(f) and os.path.exists(kf)):
        return None, "няма архив или коефициенти"
    a = pd.read_csv(f)
    c = a[a.stanciya == "Калафат"].copy()
    c["za_data"] = pd.to_datetime(c.za_data).dt.date
    c = c.drop_duplicates("za_data", keep="last").set_index("za_data").nivo_cm.astype(float)
    if c.empty:
        return None, "няма Калафат в архива"
    L = max(d for d in c.index if d <= TODAY)
    lag = (TODAY - L).days
    if lag > 1:
        return None, "последният Калафат е от %s" % L.strftime("%d.%m")
    d1, d2 = L - dt.timedelta(days=1), L - dt.timedelta(days=2)
    if d1 not in c.index or d2 not in c.index:
        return None, "архивът на Калафат е още кратък (нужни са 3 поредни дни)"
    dC1, dC2 = c[L] - c[d1], c[L] - c[d2]
    k = json.load(open(kf, encoding="utf-8"))
    kor = {}
    for h in range(1, 7):
        e = k.get("lag%d_h%d" % (lag, h))
        if e and e["use"]:
            w = e["w"]
            kor[h] = -(w[0] + w[1] * dC1 + w[2] * dC2)   # корекция = минус очакваната грешка на M3
        else:
            kor[h] = 0.0
    return kor, "Калафат %s: %+.0f см за 1 ден, %+.0f см за 2 дни" % (L.strftime("%d.%m"), dC1, dC2)


def main():
    print("\nDanubeM4_v2 - %s" % TODAY.strftime("%d.%m.%Y"))
    m3, f3 = v1.m3_today()
    if m3 is None:
        print(" [СТОП] Няма прогноза на DanubeM_3 от днес. Пуснете първо DanubeM_3.py.")
        return
    par = json.load(open(os.path.join(MET, "hbv_params.json")))
    cj = json.load(open(os.path.join(MET, "m4v2_coef.json")))
    ops, fc = update_files(par, "--offline" in sys.argv or "--date" in sys.argv)
    koz = v1.koz_series()
    phy = physics(par, cj, ops, fc, koz)

    E0 = m3[0][1] - m3[0][4] / 100.0
    kb = kandidat_buletin()
    kand = {}
    # ПОПРАВКА 14.12.2026 (одобрена): при бюлетин за по-малко от 6 дни кандидатът се изчислява
    # за дните, които бюлетинът покрива. Дни 7-14 се изчисляват само ако има ден 6.
    if kb:
        for h in range(1, 15):
            if h == 1:
                kand[h] = m3[0][1]
            elif h <= 6:
                kand[h] = m3[0][1] + kb[h] / 100.0 if h in kb else None
            elif phy and 6 in kb:
                kand[h] = m3[0][1] + kb[6] / 100.0 + (phy[h] - phy[H_BASE]) / 100.0
    # Кандидатът по Калафат е СПРЯН на 09.12.2026 по решение на Благой: за дни 1-6 (45 случая) грешката му е
    # 27.1 см срещу 26.1 см за M3, тоест не подобрява M3. Кодът и архивът остават. Връщане: KALAFAT_VKL = True.
    kk_, kk_txt = kandidat_kalafat() if KALAFAT_VKL else (None, "спрян на 09.12.2026 (не подобрява M3)")
    kalaf = {}
    if kk_:
        for h in range(1, 15):
            if h <= 6:
                kalaf[h] = m3[h - 1][1] + kk_[h] / 100.0
            elif phy:
                kalaf[h] = m3[5][1] + kk_[6] / 100.0 + (phy[h] - phy[H_BASE]) / 100.0
    rows = []
    for h, (d, lvl, lo, hi, _) in enumerate(m3, start=1):
        new = lvl
        if phy and h > H_BASE:
            new = m3[H_BASE - 1][1] + (phy[h] - phy[H_BASE]) / 100.0
        sh = new - lvl
        rows.append({"issue": TODAY.isoformat(), "h": h, "date": d.isoformat(), "m3_m": round(lvl, 3),
                     "phys_cm": (round(phy[h], 1) if phy else None), "m4v2_m": round(new, 3),
                     "lo95_m": round(lo + sh, 3), "hi95_m": round(hi + sh, 3),
                     "kand_m": (round(kand[h], 3) if kand.get(h) is not None else None),
                     "kalafat_m": (round(kalaf[h], 3) if kalaf.get(h) is not None else None)})
    print("\n  Дата        Ден   M3 (m)   M4v2 (m)   Долна 95%   Горна 95%   Физика след ден 6 (см)   Кандидат (m)   Калафат (m)")
    for r in rows:
        ci = ("%+6.1f" % (phy[r["h"]] - phy[H_BASE])) if (phy and r["h"] > H_BASE) else "     -"
        kc = ("%7.3f" % r["kand_m"]) if r["kand_m"] is not None else "      -"
        kl = ("%7.3f" % r["kalafat_m"]) if r["kalafat_m"] is not None else "      -"
        print("  %s  %3d   %6.3f   %6.3f     %6.3f      %6.3f        %s              %s      %s" % (
            r["date"], r["h"], r["m3_m"], r["m4v2_m"], r["lo95_m"], r["hi95_m"], ci, kc, kl))
    print("\n Дни 1-6 = M3. Дни 7-14 = M3 до ден 6 + изменението по физичния модел след ден 6.")
    print(" Кандидат (в проверка, НЕ е прогнозата): дни 2-6 = ден 1 на M3 + 1.02 x промяната на бюлетина за Оряхово,"
          " дни 7-14 = + физиката. " + ("" if (kb and 6 in kb) else ("Днес бюлетинът за Оряхово е до ден %d - кандидатът е само до него." % max(kb) if kb else "Днес няма бюлетин за Оряхово - кандидатът не е изчислен.")))
    print(" Калафат (втори кандидат в проверка, НЕ е прогнозата): M3 за дни 1-6, коригиран по промяната на Калафат,"
          " дни 7-14 = + физиката. " + (kk_txt if kalaf else "Не е изчислен: " + kk_txt + "."))

    if "--date" not in sys.argv:
        tab = pd.DataFrame(rows)
        old = pd.read_csv(LOG2) if os.path.exists(LOG2) else pd.DataFrame()
        pd.concat([old, tab]).drop_duplicates(["issue", "h"], keep="last").to_csv(LOG2, index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt, matplotlib.dates as mdates
        dd = [TODAY] + [dt.date.fromisoformat(r["date"]) for r in rows]
        fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
        ax.fill_between(dd, [E0] + [r["lo95_m"] for r in rows], [E0] + [r["hi95_m"] for r in rows],
                        color="#1b3a5b", alpha=0.10, label="Пояс 95% (на M3, преместен)")
        ax.plot(dd, [E0] + [r["m3_m"] for r in rows], color="#d1701a", ls="--", lw=2, marker="s", ms=4, label="DanubeM_3")
        l1 = pd.read_csv(v1.LOG) if os.path.exists(v1.LOG) else pd.DataFrame()
        l1 = l1[l1.issue == TODAY.isoformat()] if len(l1) else l1
        if len(l1):
            ax.plot(dd, [E0] + list(l1.sort_values("h").m4v1_m), color="#7b5ea7", lw=1.6, marker="^", ms=4, label="DanubeM4_v1")
        ax.plot(dd, [E0] + [r["m4v2_m"] for r in rows], color="#1b3a5b", lw=2.6, marker="o", ms=5, label="DanubeM4_v2")
        if kand:
            kk = [(dt.date.fromisoformat(r["date"]), r["kand_m"]) for r in rows if r["kand_m"] is not None]
            ax.plot([TODAY] + [x for x, _ in kk], [E0] + [y for _, y in kk], color="#2e7d32", ls=":", lw=1.8,
                    marker=".", label="Кандидат: бюлетин 1:1 (в проверка)")
        ax.set_title("Прогноза за котата на Дунав при Козлодуй - DanubeM4_v2 (%s)\nДни 1-6 = M3, дни 7-14 = M3 до ден 6 + "
                     "изменението по валежа (ECMWF) и водния баланс на подбасейните." % TODAY.strftime("%d.%m.%Y"), fontsize=10)
        ax.set_ylabel("Кота, m (Балтийска скала)")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="upper left", framealpha=0.4)
        os.makedirs(OUT, exist_ok=True)
        pref = ("proba_za_%s_" % TODAY.strftime("%d.%m.%Y")) if "--date" in sys.argv else ""
        png = os.path.join(OUT, pref + "prognoza_M4v2 - %s.png" % dt.datetime.now().strftime("%d.%m.%Y - %H∶%M∶%S"))
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(" Графика: %s" % png)
    except Exception as e:
        print(" [Графика] неуспешна: %s" % str(e)[:150])


if __name__ == "__main__":
    main()
