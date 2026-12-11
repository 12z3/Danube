# -*- coding: utf-8 -*-
"""
DanubeM5 - Надзорник. Следи точността на всички модели за кота Козлодуй и съставя крайна
прогноза като претеглена смес от тях, според режима на реката и деня напред.
Работи В СЯНКА: записва се и се проверява, но не е официалната прогноза до одобрение.

Чете (без да променя нищо):
  - sluzhebni/razliki_prognozi.csv - прогнозите на всички модели и реалността (от dnevnik_razliki.py),
  - data/bulletin_iappd.csv - бюлетина на ИАППД (Оряхово) за очаквания режим,
  - реалния водомер Козлодуй (кешът на M3, чрез dnevnik_razliki.real_level).
Пише:
  - data/m5_forecast_log.csv - дневник на прогнозите на M5,
  - sluzhebni/nadzor_ДД-ММ-ГГГГ.txt - дневен отчет: режим, тегла, паспорти, тревоги,
  - sluzhebni/m5_proverka_nazad.csv и .txt - проверка назад по всички запазени дни,
  - output/prognoza_M5 - дата - час.png - графика.

Режим (определя се само с данни, известни в деня на издаване):
  - наблюдаван: промяна на водомера за 3 дни (праг PRAG3) или за 1 ден (праг PRAG1),
  - очакван: промяната за 3 дни по бюлетина за Оряхово (ден 1 до ден 4), иначе по физиката,
  - ако очакваният е покачване или спад и се различава от наблюдавания, се взима очакваният
    (реката обръща посоката, а прогнозата е за бъдещето).
Праговете са 67-и и 80-и процентил на |промяната| по водомера Козлодуй (08-12.2026).

Смес: за всеки модел, ден напред и режим се смятат средната грешка (системно отклонение)
и средният квадрат на грешката, като по-новите прогнози тежат повече (наполовина за
POLU дни). Оценката за режима се свива към общата за всички режими (KSV случая), а
системното отклонение - към нула. Теглата са обратно пропорционални на квадрата на
грешката след поправката, най-много MAXW за един модел.
"""
import os, sys, json, datetime as dt, importlib.util
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SL = os.path.join(BASE, "sluzhebni")
OUT = os.path.join(BASE, "output")
RAZ = os.path.join(SL, "razliki_prognozi.csv")
BUL = os.path.join(BASE, "data", "bulletin_iappd.csv")
LOG5 = os.path.join(BASE, "data", "m5_forecast_log.csv")
ZERO = 23.43

PRAG3 = 15.0      # см за 3 дни (67-и процентил на водомера)
PRAG1 = 7.0       # см за 1 ден (80-и процентил на водомера)
POLU = 10.0       # дни, за които тежестта на една прогноза пада наполовина
KSV = 5.0         # свиване на оценката за режима към общата (брой случаи)
KB = 5.0          # свиване на системното отклонение към нула (брой случаи)
MAXB = 30.0       # най-голяма поправка за системно отклонение, см
MAXW = 0.70       # най-голямо тегло на един модел
MINN = 10         # най-малък брой случаи с известна реалност, за да участва модел в сместа
MAXH_B = 10       # поправка на системното отклонение само за дни 1-10 (на 11-14 не се предсказва)
MINB = 10         # най-малък брой случаи в режима за поправка на системното отклонение
KP = 5.0          # тежест (в брой случаи) на опората от проверката 2024-2025 за физиката
MAXW_FIZ = 0.90   # таван на теглото на физиката за дни 4-14 (одобрено 02.12)
M3BT = os.path.join(os.path.dirname(BASE), "Danube 3", "output", "SysArchCashe", "m3_bektest_rmse.csv")
VAN = {"Без промяна"}               # само за сравнение, не участва в сместа

MODS = {"M3": "M3_m", "M4v1": "M4v1_m", "M4v2": "M4v2_m", "Физика": "Физика_m",
        "Кандидат": "Кандидат_m", "Калафат": "Калафат_m", "Железни врата": "ЖВ_m",
        "Без промяна": "без_промяна_m"}
SAMO_DALECHNI = {"M4v1", "M4v2"}     # за дни 1-6 съвпадат с M3, затова участват само в дни 7-14


def _opora_fizika():
    """Среден квадрат на грешката на физиката по ден напред от проверката 2024-2025 (sluzhebni/
    m4v2_backtest2_redove.csv, колона C). Целта там е Лом, а не Козлодуй - ползва се само като
    слаба опора за дни 4-14, където предимството на физиката е потвърдено и на живо."""
    f = os.path.join(SL, "m4v2_backtest2_redove.csv")
    if not os.path.exists(f):
        return {}
    d = pd.read_csv(f)
    return {int(h): float((g["C"] ** 2).mean()) for h, g in d.groupby("h") if h >= 4}


OPORA = _opora_fizika()
try:
    M3RMSE = {int(r.h): float(r.rmse_cm) for r in pd.read_csv(M3BT).itertuples()}
except Exception:
    M3RMSE = {}


def _dnevnik():
    s = importlib.util.spec_from_file_location("dnevnik_razliki", os.path.join(BASE, "dnevnik_razliki.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def load():
    R = pd.read_csv(RAZ)
    R["издадена"] = pd.to_datetime(R["издадена"])
    R["за_дата"] = pd.to_datetime(R["за_дата"])
    for c in list(MODS.values()) + ["реално_m"]:
        R[c] = pd.to_numeric(R[c], errors="coerce")
    K = _dnevnik().real_level()
    K = K[~K.index.duplicated(keep="last")].sort_index().asfreq("D").interpolate(limit=1, limit_area="inside")
    B = pd.read_csv(BUL) if os.path.exists(BUL) else pd.DataFrame(columns=["issue", "station", "date", "fc"])
    B = B[B["station"] == "Оряхово"].copy()
    B["issue"] = pd.to_datetime(B["issue"])
    B["date"] = pd.to_datetime(B["date"])
    return R, K, B


def _klas(d1, d3):
    up = (np.isfinite(d3) and d3 >= PRAG3) or (np.isfinite(d1) and d1 >= PRAG1)
    dn = (np.isfinite(d3) and d3 <= -PRAG3) or (np.isfinite(d1) and d1 <= -PRAG1)
    if up and dn:                       # противоречие: решава последният ден
        return "покачване" if d1 > 0 else "спад"
    return "покачване" if up else ("спад" if dn else "спокойно")


def rezhim(D, R, K, B):
    """Режимът в деня на издаване D и обяснение."""
    k0 = K.get(D, np.nan)
    d1 = k0 - K.get(D - pd.Timedelta(days=1), np.nan)
    d3 = k0 - K.get(D - pd.Timedelta(days=3), np.nan)
    nab = _klas(d1, d3) if np.isfinite(k0) else "неизвестен"
    ex, izt = np.nan, "няма"
    b = B[B["issue"] == D].set_index("date")["fc"]
    a, z = D + pd.Timedelta(days=1), D + pd.Timedelta(days=4)
    if a in b.index and z in b.index:
        ex, izt = float(b[z] - b[a]), "бюлетин Оряхово"
    else:
        f = R[(R["издадена"] == D) & (R["ден"] == 3)]
        if len(f) and np.isfinite(f["Физика_m"].iloc[0]) and np.isfinite(f["без_промяна_m"].iloc[0]):
            ex, izt = float((f["Физика_m"].iloc[0] - f["без_промяна_m"].iloc[0]) * 100), "физика"
    och = _klas(np.nan, ex) if np.isfinite(ex) else "неизвестен"
    rez = nab
    if och in ("покачване", "спад") and och != nab:
        rez = och
    if rez == "неизвестен":
        rez = "спокойно"
    return rez, {"d1": d1, "d3": d3, "наблюдаван": nab, "очакван": och, "очаквана_промяна": ex, "източник": izt}


def _ocenka(e, w, wr, er):
    """Средна грешка и квадрат за режима, свити към общите. e,w - всички режими, er,wr - режимът."""
    na = w.sum()
    ba = (w * e).sum() / (na + KB)
    msa = (w * e ** 2).sum() / na
    nr = wr.sum()
    msr = (wr * er ** 2).sum() / nr if nr > 0 else msa
    ms = (nr * msr + KSV * msa) / (nr + KSV)
    b = ((wr * er).sum() + KB * ba) / (nr + KB)
    b = float(np.clip(b, -MAXB, MAXB))
    msc = max(ms - b ** 2, 0.3 * ms, 0.25)
    return b, msc, na, nr, max(ms, 0.25)


def smes(D, h, rez, R, rezh_map):
    """M5 за издаване D и ден h. Ползва само грешки с реалност преди D."""
    cur = R[(R["издадена"] == D) & (R["ден"] == h)]
    if not len(cur):
        return None
    cur = cur.iloc[0]
    old = R[(R["ден"] == h) & (R["за_дата"] < D) & R["реално_m"].notna()]
    age = (D - old["издадена"]).dt.days.values
    wt = 0.5 ** (age / POLU)
    rg = old["издадена"].map(rezh_map).values == rez
    kand = {}
    nal = [m for m, c in MODS.items() if not (h <= 6 and m in SAMO_DALECHNI) and m not in VAN and np.isfinite(cur[c])
           and not (m == "Железни врата" and h != 1)]   # ЖВ в сместа само за ден 1: на ден 2 влошава (проверка 11.12)
    sledeni = {}
    # Честно сравнение: грешките се оценяват по общите случаи, в които всички налични днес
    # модели имат прогноза. Ако общите случаи са твърде малко, всеки модел се оценява по своите.
    obshti = np.ones(len(old), bool)
    for m in nal:
        obshti &= old[MODS[m]].notna().values
    if obshti.sum() < 2 * MINN:
        obshti = None
    for m, c in MODS.items():
        if m not in nal:
            continue
        x = cur[c]
        ok = old[c].notna().values if obshti is None else obshti
        s_opora = (m == "Физика" and h in OPORA)    # физиката за дни 4-14 участва и с опората
        if ok.sum() < MINN and not s_opora:
            sledeni[m] = int(old[c].notna().sum())
            continue
        if not ok.any():                   # само опората от 2024-2025
            kand[m] = {"x": float(x), "xc": float(x), "b": 0.0, "ms": OPORA[h], "n": 0.0, "nr": 0.0}
            continue
        e = (old[c].values[ok] - old["реално_m"].values[ok]) * 100
        w = wt[ok]
        b, msc, na, nr, ms0 = _ocenka(e, w, w[rg[ok]], e[rg[ok]])
        if rg[ok].sum() < MINB or h > MAXH_B:   # малко случаи в режима или далечен ден: без поправка
            b, msc = 0.0, ms0
        if m == "Физика" and h in OPORA:
            msc = (na * msc + KP * OPORA[h]) / (na + KP)
        kand[m] = {"x": float(x), "xc": float(x) - b / 100, "b": b, "ms": msc, "n": na, "nr": nr}
    if not kand:
        if np.isfinite(cur["M3_m"]):
            return {"m5": float(cur["M3_m"]), "sig": np.nan, "sig_m": np.nan, "teg": {"M3": 1.0}, "kand": {},
                    "spread": np.nan, "sledeni": sledeni}
        return None
    inv = {m: 1.0 / v["ms"] for m, v in kand.items()}
    s = sum(inv.values())
    w = {m: v / s for m, v in inv.items()}
    tav = {m: (MAXW_FIZ if (m == "Физика" and h >= 4) else MAXW) for m in w}
    if len(w) > 1:                       # таван на теглото, излишъкът се разпределя пропорционално
        for _ in range(10):
            over = {m: v for m, v in w.items() if v > tav[m] + 1e-9}
            if not over:
                break
            ex = sum(v - tav[m] for m, v in over.items())
            rest = {m: v for m, v in w.items() if m not in over}
            for m in over:
                w[m] = tav[m]
            sr = sum(rest.values())
            for m in rest:
                w[m] += ex * rest[m] / sr if sr > 0 else 0
    m5 = sum(w[m] * kand[m]["xc"] for m in w)
    sm = np.sqrt(sum(w[m] * kand[m]["ms"] for m in w))
    sp = np.sqrt(sum(w[m] * ((kand[m]["xc"] - m5) * 100) ** 2 for m in w))
    return {"m5": m5, "sig": float(sm), "sig_m": float(sm), "spread": float(sp),
            "teg": w, "kand": kand, "sledeni": sledeni}


def proverka_nazad(R, K, B, rezh_map):
    """M5 за всяко запазено издаване, само с известното тогава. Връща редове с грешки."""
    rows = []
    for D in sorted(R["издадена"].unique()):
        D = pd.Timestamp(D)
        for h in range(1, 15):
            r = smes(D, h, rezh_map[D], R, rezh_map)
            cur = R[(R["издадена"] == D) & (R["ден"] == h)]
            if r is None or not len(cur) or not np.isfinite(cur["реално_m"].iloc[0]):
                continue
            real = cur["реално_m"].iloc[0]
            row = {"издадена": D.date(), "ден": h, "режим_M5": rezh_map[D], "реално_m": real,
                   "M5_m": round(r["m5"], 3), "грешка_M5_см": round((r["m5"] - real) * 100, 1),
                   "сигма_см": round(r["sig"], 1) if np.isfinite(r["sig"]) else None}
            for m, c in MODS.items():
                v = cur[c].iloc[0]
                row["грешка_" + m + "_см"] = round((v - real) * 100, 1) if np.isfinite(v) else None
            rows.append(row)
    P = pd.DataFrame(rows)
    if len(P):
        P["пояс_см"] = [polushirina(P, int(r["ден"]), pd.Timestamp(r["издадена"]), r["режим_M5"], r["сигма_см"])
                       for _, r in P.iterrows()]
    return P


BLOKOVE = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 14)]


def polushirina(P, h, D, rez, sig):
    """Половин ширина на пояса 95%, см: 95-и процентил на |грешката| на M5 за деня напред h
    по по-ранни случаи (реалност преди D) в същия режим, при поне 15, иначе по всички режими.
    Никога по-тясна от 1.96 сигми на моделите и от 1.96 RMSE от 5-годишната проверка на M3."""
    osn = 1.96 * sig if np.isfinite(sig) else np.nan
    if h in M3RMSE:                       # не по-тясна от 5-годишната проверка на M3
        osn = max(osn, 1.96 * M3RMSE[h]) if np.isfinite(osn) else 1.96 * M3RMSE[h]
    if not len(P):
        return osn
    zd = pd.to_datetime(P["издадена"]) + pd.to_timedelta(P["ден"], unit="D")
    s = P[(P["ден"] == h) & (zd < D)]
    e = s[s["режим_M5"] == rez]["грешка_M5_см"].abs()
    if rez == "спокойно" and h <= 3 and len(e) >= 15:   # само дни 1-3 (одобрено 07.12)
        # Спокойна вода (одобрено 07.12): само реалните грешки на M5 в този режим със запас 1.2,
        # без долната граница от 5-годишната проверка на M3 (тя е за всички режими и е много широка).
        return 1.2 * float(np.percentile(e, 95))
    if len(e) < 15:
        e = s["грешка_M5_см"].abs()
    if len(e) < 15:
        return osn
    q = float(np.percentile(e, 95))
    return max(q, osn) if np.isfinite(osn) else q


def otchet_nazad(P):
    L = ["Проверка назад на M5 (всяко издаване ползва само грешки с реалност преди него)",
         "Средна абсолютна грешка, см. В скоби: брой случаи. Сравнението е само по общите случаи.", ""]
    for rez in ["всички", "покачване", "спад", "спокойно"]:
        S = P if rez == "всички" else P[P["режим_M5"] == rez]
        L.append("Режим: %s  (%d издавания)" % (rez, S["издадена"].nunique()))
        L.append("   %-12s" % "модел" + "".join("%16s" % ("ден %d-%d" % b if b[0] != b[1] else "ден %d" % b[0]) for b in BLOKOVE))
        for m in ["M5"] + list(MODS):
            cells = []
            for a, z in BLOKOVE:
                s = S[(S["ден"] >= a) & (S["ден"] <= z)]
                c = "грешка_%s_см" % m
                s = s[s[c].notna()]
                cells.append("%10.1f (%3d)" % (s[c].abs().mean(), len(s)) if len(s) else "%16s" % "-")
            L.append("   %-12s" % m + "".join("%16s" % c for c in cells))
        L.append("   Сравнение по общите случаи (M5 срещу модела, средна абсолютна грешка):")
        for m in MODS:
            c = "грешка_%s_см" % m
            cells = []
            for a, z in BLOKOVE:
                s = S[(S["ден"] >= a) & (S["ден"] <= z) & S[c].notna()]
                cells.append("%5.1f/%5.1f(%3d)" % (s["грешка_M5_см"].abs().mean(), s[c].abs().mean(), len(s)) if len(s) else "-")
            L.append("   %-12s" % m + "".join("%16s" % c for c in cells))
        s = S[S["пояс_см"].notna()]
        if len(s):
            cov = (s["грешка_M5_см"].abs() <= s["пояс_см"]).mean() * 100
            L.append("   Попадения в пояса 95%% на M5 (пояс само от по-ранни случаи): %.0f%% от %d случая, средна половин ширина %.0f см"
                     % (cov, len(s), s["пояс_см"].mean()))
        L.append("")
    return "\n".join(L)


def trevogi(D, R, K, B, rez_info, res):
    T = []
    if not np.isfinite(K.get(D, np.nan)):
        T.append("Няма водомер Козлодуй за деня на издаване.")
    if not (B["issue"] == D).any():
        T.append("Няма бюлетин на ИАППД за Оряхово за деня.")
    cur = R[R["издадена"] == D]
    for m, c in MODS.items():
        if m in ("Без промяна", "Калафат"):   # Калафат е спрян на 09.12.2026
            continue
        hs = range(7, 15) if m in SAMO_DALECHNI else (range(1, 3) if m == "Железни врата" else range(1, 15 if m not in ("Кандидат", "Калафат") else 7))
        miss = [h for h in hs if not np.isfinite(cur[cur["ден"] == h][c].iloc[0] if len(cur[cur["ден"] == h]) else np.nan)]
        if miss:
            T.append("Липсва %s за дни %s." % (m, ",".join(str(h) for h in miss) if len(miss) < 14 else "всички"))
    for h in (1, 3, 7, 14):
        r = res.get(h)
        if not r or not r["kand"]:
            continue
        xs = [v["x"] for v in r["kand"].values()]
        rng = (max(xs) - min(xs)) * 100
        prag = r.get("hw", np.nan) if np.isfinite(r.get("hw", np.nan)) else 2 * r.get("sig_m", np.nan)
        if np.isfinite(prag) and rng > prag and rng > 10:
            lo = min(r["kand"], key=lambda m: r["kand"][m]["x"])
            hi = max(r["kand"], key=lambda m: r["kand"][m]["x"])
            T.append("Разминаване на ден %d: %.0f см между %s (%.3f) и %s (%.3f), по-голямо от пояса 95%% (±%.0f см)."
                     % (h, rng, lo, r["kand"][lo]["x"], hi, r["kand"][hi]["x"], prag))
    for m, c in MODS.items():
        for h in (1, 3, 7):
            s = R[(R["ден"] == h) & R[c].notna() & R["реално_m"].notna() & (R["за_дата"] < D)]
            if len(s) < 8:
                continue
            nov = s[s["издадена"] >= D - pd.Timedelta(days=5)]
            st = s[s["издадена"] < D - pd.Timedelta(days=5)]
            if len(nov) >= 3 and len(st) >= 5:
                a = ((nov[c] - nov["реално_m"]).abs() * 100).mean()
                b = ((st[c] - st["реално_m"]).abs() * 100).mean()
                if a > 2 * b and a > 5:
                    T.append("%s се е влошил на ден %d: %.1f см за последните 5 дни срещу %.1f см преди." % (m, h, a, b))
    return T


def grafika(D, K, R, res, rez):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    k = K[(K.index >= D - pd.Timedelta(days=14)) & (K.index <= D)].dropna()
    ax.plot(k.index, ZERO + k / 100, "k-o", ms=3, label="Реално (водомер)")
    cur = R[R["издадена"] == D].sort_values("ден")
    for m, st in [("M3", "C0--"), ("M4v2", "C1--"), ("Физика", "C2:"), ("Кандидат", "C4:"), ("Калафат", "C5:")]:
        s = cur[cur[MODS[m]].notna()]
        if len(s):
            ax.plot(s["за_дата"], s[MODS[m]], st, lw=1, label=m)
    hs = sorted(res)
    dd = [D + pd.Timedelta(days=h) for h in hs]
    m5 = np.array([res[h]["m5"] for h in hs])
    sg = np.array([res[h].get("hw", np.nan) for h in hs]) / 100 / 1.96
    ax.plot(dd, m5, "r-", lw=2.5, label="M5 (в сянка)")
    if np.isfinite(sg).all():
        ax.fill_between(dd, m5 - 1.96 * sg, m5 + 1.96 * sg, color="r", alpha=0.12, label="M5 пояс 95%")
    ax.set_title("M5 Надзорник - кота Козлодуй, издадена %s, режим: %s" % (D.strftime("%d.%m.%Y"), rez))
    ax.set_ylabel("кота, m")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.autofmt_xdate()
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, "prognoza_M5 - %s - %s.png" % (D.strftime("%d.%m.%Y"), dt.datetime.now().strftime("%H∶%M∶%S")))
    fig.savefig(f, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f


def main():
    R, K, B = load()
    issues = [pd.Timestamp(x) for x in sorted(R["издадена"].unique())]
    rezh_map, info_map = {}, {}
    for D in issues:
        rezh_map[D], info_map[D] = rezhim(D, R, K, B)

    P = proverka_nazad(R, K, B, rezh_map)
    P.to_csv(os.path.join(SL, "m5_proverka_nazad.csv"), index=False)
    with open(os.path.join(SL, "m5_proverka_nazad.txt"), "w", encoding="utf-8") as f:
        f.write(otchet_nazad(P))
    if "--proverka" in sys.argv:
        print(otchet_nazad(P))
        return

    D = pd.Timestamp(dt.date.today())
    if D not in rezh_map:
        print(" [M5] Няма прогнози за днес в дневника на разликите - M5 не е изчислен.")
        return
    rez, inf = rezh_map[D], info_map[D]
    res = {h: r for h in range(1, 15) if (r := smes(D, h, rez, R, rezh_map)) is not None}
    # Пояс 95%: сигмата се умножава по множител от реалните попадения на M5 при проверката назад.
    for h, r in res.items():
        r["hw"] = polushirina(P, h, D, rez, r["sig"])
    T = trevogi(D, R, K, B, inf, res)

    print("\nDanubeM5 (Надзорник, в сянка) - %s" % D.strftime("%d.%m.%Y"))
    print(" [Режим] %s. Наблюдаван: %s (1 ден %+.1f см, 3 дни %+.1f см). Очакван: %s (%s, %+.1f см за 3 дни)."
          % (rez, inf["наблюдаван"], inf["d1"], inf["d3"], inf["очакван"], inf["източник"],
             inf["очаквана_промяна"] if np.isfinite(inf["очаквана_промяна"]) else float("nan")))
    print("\n  Дата        Ден   M5 (m)   Долна 95%   Горна 95%   Тегла")
    log = []
    for h, r in res.items():
        lo = r["m5"] - r["hw"] / 100 if np.isfinite(r["hw"]) else np.nan
        hi = r["m5"] + r["hw"] / 100 if np.isfinite(r["hw"]) else np.nan
        tg = ", ".join("%s %.0f%%" % (m, v * 100) for m, v in sorted(r["teg"].items(), key=lambda x: -x[1]))
        print("  %s  %3d   %6.3f   %9.3f   %9.3f   %s" % ((D + pd.Timedelta(days=h)).date(), h, r["m5"], lo, hi, tg))
        log.append({"issue": D.date(), "h": h, "date": (D + pd.Timedelta(days=h)).date(), "rezhim": rez,
                    "m5_m": round(r["m5"], 3), "lo95_m": round(lo, 3), "hi95_m": round(hi, 3),
                    "sigma_cm": round(r["sig"], 1), "tegla": json.dumps({m: round(v, 3) for m, v in r["teg"].items()}, ensure_ascii=False)})
    L = pd.DataFrame(log)
    if os.path.exists(LOG5):
        o = pd.read_csv(LOG5)
        o["issue"] = pd.to_datetime(o["issue"]).dt.date
        L = pd.concat([o[~o["issue"].isin(L["issue"])], L])
    L.to_csv(LOG5, index=False)

    print("\n [Тревоги] " + ("няма" if not T else ""))
    for t in T:
        print("   - " + t)
    s = P[P["ден"] <= 7]
    if len(s):
        print(" [Проверка назад, дни 1-7] M5 %.1f см, M3 %.1f см (средна абсолютна грешка, %d случая). Отчет: sluzhebni/m5_proverka_nazad.txt"
              % (s["грешка_M5_см"].abs().mean(), s[s["грешка_M3_см"].notna()]["грешка_M3_см"].abs().mean(), len(s)))

    N = ["Надзорник M5 - отчет за %s (в сянка, не е официалната прогноза)" % D.strftime("%d.%m.%Y"), "",
         "Режим: %s" % rez,
         "  наблюдаван: %s (промяна за 1 ден %+.1f см, за 3 дни %+.1f см, прагове %.0f и %.0f см)"
         % (inf["наблюдаван"], inf["d1"], inf["d3"], PRAG1, PRAG3),
         "  очакван: %s (източник %s, промяна за 3 дни %s см)" % (inf["очакван"], inf["източник"],
                                                                 "%+.1f" % inf["очаквана_промяна"] if np.isfinite(inf["очаквана_промяна"]) else "н/д"), ""]
    N.append("Паспорт на моделите за режим %s (системно отклонение / средна квадратична грешка след поправка, см, случаи общо / в режима):" % rez)
    for h in (1, 3, 7, 14):
        r = res.get(h)
        if not r:
            continue
        N.append("  ден %d:" % h)
        if r.get("sledeni"):
            N.append("     следят се, още не участват (под %d случая): %s" % (MINN, ", ".join("%s %d" % kv for kv in r["sledeni"].items())))
        for m, v in sorted(r["kand"].items(), key=lambda x: x[1]["ms"]):
            N.append("     %-12s отклонение %+6.1f   грешка %6.1f   случаи %5.1f / %4.1f   тегло %3.0f%%"
                     % (m, v["b"], np.sqrt(v["ms"]), v["n"], v["nr"], r["teg"].get(m, 0) * 100))
    N += ["", "Тревоги:"] + (["  няма"] if not T else ["  - " + t for t in T])
    N += ["", otchet_nazad(P)]
    fn = os.path.join(SL, "nadzor_%s.txt" % D.strftime("%d-%m-%Y"))
    with open(fn, "w", encoding="utf-8") as f:
        f.write("\n".join(N))
    print(" Отчет: %s" % fn)
    print(" Графика: %s" % grafika(D, K, R, res, rez))


if __name__ == "__main__":
    main()
