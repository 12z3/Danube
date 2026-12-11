# -*- coding: utf-8 -*-
"""
Дневник на разликите между прогнозите и реалността за кота Козлодуй.
Пуска се сам от run_all.py като 4-та стъпка. Не променя нито един модел, само наблюдава.

Чете:
  - архива на M3 ("Danube 3/output/ResArchive", последното пускане за всеки ден),
  - data/m4v1_forecast_log.csv и data/m4v2_forecast_log.csv (в M4v2 е и физиката за всички 14 дни),
  - възстановката на физиката с архивирани прогнози ECMWF (sluzhebni/m4v2_test2026_tisaHBV_redove.csv),
  - реалния водомер Козлодуй (кешът на M3).
Пише:
  - sluzhebni/razliki_prognozi.csv - ред за всяка прогноза и ден напред, със стойности, грешки и режим,
  - sluzhebni/problemi.txt - кратък отчет: грешки по режим и ден, изоставане на ден 1, най-големите грешки.
Режимът се определя само от данните в деня на издаване: промяна на водомера за 3 дни
над +10 см е покачване, под -10 см е спад, иначе е спокойно.
"""
import os, re, glob, datetime as dt
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
D3 = os.path.join(os.path.dirname(BASE), "Danube 3")
SL = os.path.join(BASE, "sluzhebni")
ZERO = 23.43                 # калибрирана нула на водомера Козлодуй, m
PRAG = 10.0                  # см за 3 дни, праг за режим
MODELS = ["M3", "M4v1", "M4v2", "Физика", "Кандидат", "Калафат", "ЖВ"]   # ЖВ = Железни врата (от 11.12.2026)


def real_level():
    lc = pd.read_csv(os.path.join(D3, "output", "SysArchCashe", "live_anchor_cache.csv"), index_col=0, parse_dates=True)["koz"]
    fl = pd.read_csv(os.path.join(D3, "output", "SysArchCashe", "forecast_log.csv"), index_col=0, parse_dates=True)["koz_cm"]
    k = lc.astype(float).combine_first(fl.astype(float)).dropna().sort_index()
    k = k[~k.index.duplicated(keep="last")]
    return k   # см по водомера


def m3_archive():
    """Последното пускане на M3 за всеки ден: котвата му и прогнозната промяна в см по дни.
    Ползва се промяната, защото по-старите версии на M3 са в друга нулева кота (до 2.6 m разлика)."""
    from openpyxl import load_workbook
    files = [f for f in glob.glob(os.path.join(D3, "output", "ResArchive", "**", "prognoza_kozloduy - *.xlsx"), recursive=True)
             if not os.path.basename(f).startswith("~$")]
    best = {}
    for f in files:
        m = re.search(r"(\d{2})\.(\d{2})\.(\d{4}) - (\d{2})\D(\d{2})\D(\d{2})", os.path.basename(f))
        if not m:
            continue
        d = dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        key = (m.group(4), m.group(5), m.group(6))
        if d not in best or key > best[d][0]:
            best[d] = (key, f)
    num = r"(-?\d+(?:\.\d+)?)"
    rx = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(\d+)\s+" + r"\s+".join([num] * 4))
    out = {}
    for d, (_, f) in best.items():
        try:
            ws = load_workbook(f, read_only=True)["Прогноза"]
            lines = [str(r[0]) for r in ws.iter_rows(values_only=True) if r and r[0]]
        except Exception:
            continue
        s = next((i for i, l in enumerate(lines) if "14-ДНЕВНА ПРОГНОЗА" in l), None)
        rows = {}
        for l in lines[s + 1:] if s is not None else []:
            mm = rx.match(l)
            if mm:
                rows[int(mm.group(2))] = (float(mm.group(3)), float(mm.group(6)))
            elif rows:
                break
        if 1 in rows:
            anchor = rows[1][0] - rows[1][1] / 100.0     # днешната кота, от която тръгва M3
            out[d] = {"anchor": anchor, "ch": {h: (v[0] - anchor) * 100 for h, v in rows.items()}}
    return out


def build():
    K = real_level()
    Ki = K.resample("D").mean().interpolate(limit=2, limit_area="inside")   # само за котва и режим при липсващ ден
    m3 = m3_archive()
    l1 = pd.read_csv(os.path.join(BASE, "data", "m4v1_forecast_log.csv")) if os.path.exists(os.path.join(BASE, "data", "m4v1_forecast_log.csv")) else pd.DataFrame()
    l2 = pd.read_csv(os.path.join(BASE, "data", "m4v2_forecast_log.csv")) if os.path.exists(os.path.join(BASE, "data", "m4v2_forecast_log.csv")) else pd.DataFrame()
    rec = os.path.join(SL, "m4v2_test2026_tisaHBV_redove.csv")
    rc = pd.read_csv(rec) if os.path.exists(rec) else pd.DataFrame()
    v1 = {(r.issue, int(r.h)): r.m4v1_m for r in l1.itertuples()} if len(l1) else {}
    v2 = {(r.issue, int(r.h)): (r.m4v2_m, r.phys_cm) for r in l2.itertuples()} if len(l2) else {}
    kl = {(r.issue, int(r.h)): r.kalafat_m for r in l2.itertuples() if pd.notna(getattr(r, "kalafat_m", None))} if (len(l2) and "kalafat_m" in l2.columns) else {}
    kd = {(r.issue, int(r.h)): r.kand_m for r in l2.itertuples() if pd.notna(getattr(r, "kand_m", None))} if (len(l2) and "kand_m" in l2.columns) else {}
    phr = {(r.run, int(r.h)): r.C_pr for r in rc.itertuples()} if len(rc) else {}

    issues = sorted(set(m3) | {dt.date.fromisoformat(i) for i, _ in v2} | {dt.date.fromisoformat(i) for i, _ in phr})
    rows = []
    for d in issues:
        t = pd.Timestamp(d)
        k0 = K.get(t, np.nan)
        k3 = Ki.get(t - pd.Timedelta(days=3), np.nan)
        if not np.isfinite(k0):
            k0 = Ki.get(t, np.nan)
        d3 = k0 - k3
        rez = "покачване" if d3 > PRAG else ("спад" if d3 < -PRAG else "спокойно") if np.isfinite(d3) else "неизвестен"
        for h in range(1, 15):
            iso = d.isoformat()
            tt = t + pd.Timedelta(days=h)
            kr = K.get(tt, np.nan)
            row = {"издадена": iso, "ден": h, "за_дата": tt.date().isoformat(), "режим": rez,
                   "промяна_3дни_см": round(d3, 1) if np.isfinite(d3) else None,
                   "реално_m": round(ZERO + kr / 100, 3) if np.isfinite(kr) else None,
                   "без_промяна_m": round(ZERO + k0 / 100, 3) if np.isfinite(k0) else None}
            # всички модели се привеждат към реалното ниво в деня на издаване: реално(t) + прогнозна промяна
            base = ZERO + k0 / 100 if np.isfinite(k0) else None
            anc = m3.get(d, {}).get("anchor")
            ch3 = m3.get(d, {}).get("ch", {}).get(h)
            row["M3_m"] = round(base + ch3 / 100, 3) if (base is not None and ch3 is not None) else None
            if (iso, h) in v1 and base is not None and anc is not None:
                row["M4v1_m"] = round(base + v1[(iso, h)] - anc, 3)
            if (iso, h) in v2 and base is not None and anc is not None:
                row["M4v2_m"] = round(base + v2[(iso, h)][0] - anc, 3)
            if (iso, h) in kd and base is not None and anc is not None:
                row["Кандидат_m"] = round(base + kd[(iso, h)] - anc, 3)
            if (iso, h) in kl and base is not None and anc is not None:
                row["Калафат_m"] = round(base + kl[(iso, h)] - anc, 3)
            if (iso, h) in v2 and pd.notna(v2[(iso, h)][1]) and np.isfinite(k0):
                row["Физика_m"] = round(ZERO + k0 / 100 + v2[(iso, h)][1] / 100, 3)
                row["физика_източник"] = "живо"
            elif (iso, h) in phr and np.isfinite(k0):
                row["Физика_m"] = round(ZERO + k0 / 100 + phr[(iso, h)] / 100, 3)
                row["физика_източник"] = "възстановка"
            if row["M3_m"] is None and row.get("M4v2_m") is None and row.get("Физика_m") is None:
                continue
            for m in MODELS + ["без_промяна"]:
                v = row.get(m + "_m")
                row["грешка_" + m + "_см"] = round((v - row["реално_m"]) * 100, 1) if (v is not None and pd.notna(v) and row["реално_m"] is not None) else None
            rows.append(row)
    return pd.DataFrame(rows)


def report(df):
    L = []
    w = L.append
    ok = df[df["реално_m"].notna()]
    w("ДНЕВНИК НА РАЗЛИКИТЕ - кота Козлодуй")
    w("Обновен: %s" % dt.datetime.now().strftime("%d.%m.%Y %H:%M"))
    w("Прогнози с известна реалност: %d реда, издадени от %s до %s." % (len(ok), ok["издадена"].min(), ok["издадена"].max()) if len(ok) else "Още няма прогнози с известна реалност.")
    w("Режим в деня на издаване: промяна на водомера за 3 дни над +%.0f см е покачване, под -%.0f см е спад." % (PRAG, PRAG))
    w("Физика: „живо“ е от DanubeM4_v2 (от 19.11.2026), „възстановка“ е проверка с архивирани прогнози ECMWF (през 3 дни).")
    w("Грешка = прогноза - реалност. Отрицателна грешка значи, че прогнозата е под реалното ниво.")
    w("Всички модели се сравняват по прогнозираната ПРОМЯНА, приложена към реалното ниво в деня на издаване.")
    w("Причина: по-старите версии на M3 са в друга нулева кота (до 2.6 m разлика), а промяната е съпоставима.")
    blocks = [(1, 3), (4, 6), (7, 10), (11, 14)]
    for rez in ["всички", "покачване", "спад", "спокойно"]:
        sub = ok if rez == "всички" else ok[ok["режим"] == rez]
        w("")
        w("=" * 92)
        w(" РЕЖИМ: %s   (средна абсолютна грешка, см, в скоби броят случаи)" % rez.upper())
        w("=" * 92)
        w(" Ден   " + "".join("%-14s" % m for m in MODELS + ["Без промяна"]))
        for h in range(1, 15):
            s = sub[sub["ден"] == h]
            cells = []
            for m in MODELS + ["без_промяна"]:
                e = s["грешка_%s_см" % m].dropna().abs()
                cells.append(("%5.1f (%d)" % (e.mean(), len(e))) if len(e) else "    -")
            w(" %3d   " % h + "".join("%-14s" % c for c in cells))
        w(" Най-добър модел по групи дни (само на общите случаи на M3 и физиката, поне 5):")
        for a, b in blocks:
            s = sub[(sub["ден"] >= a) & (sub["ден"] <= b)].dropna(subset=["грешка_M3_см", "грешка_Физика_см"])
            if len(s) >= 5:
                e3, ef = s["грешка_M3_см"].abs().mean(), s["грешка_Физика_см"].abs().mean()
                w("   дни %2d-%-2d: M3 %.1f см, Физика %.1f см (%d случая) -> по-добър е %s" % (a, b, e3, ef, len(s), "M3" if e3 <= ef else "Физиката"))
            else:
                w("   дни %2d-%-2d: под 5 общи случая, още няма извод" % (a, b))
    w("")
    w("=" * 92)
    w(" СИСТЕМНО ОТКЛОНЕНИЕ НА M3 ЗА ДЕН 1 (средна грешка със знак, см)")
    w("=" * 92)
    for rez in ["покачване", "спад", "спокойно"]:
        e = ok[(ok["ден"] == 1) & (ok["режим"] == rez)]["грешка_M3_см"].dropna()
        w("   %-10s %s" % (rez, ("%+.1f см от %d случая" % (e.mean(), len(e))) if len(e) else "няма случаи"))
    w("")
    w("=" * 92)
    w(" НАЙ-ГОЛЕМИТЕ ГРЕШКИ (над 20 см, до 25 реда)")
    w("=" * 92)
    lst = []
    for m in MODELS:
        s = ok[ok["грешка_%s_см" % m].abs() > 20]
        for _, r in s.iterrows():
            lst.append((abs(r["грешка_%s_см" % m]), m, r))
    lst.sort(key=lambda x: -x[0])
    w(" Издадена    Ден  За дата     Режим       Модел    Прогноза  Реално   Грешка")
    for _, m, r in lst[:25]:
        w(" %s  %3d  %s  %-10s  %-7s  %7.3f  %7.3f  %+6.1f" % (r["издадена"], r["ден"], r["за_дата"], r["режим"], m,
                                                              r["%s_m" % m], r["реално_m"], r["грешка_%s_см" % m]))
    if not lst:
        w(" Няма.")
    return "\n".join(L) + "\n"


CVETOVE = {"M3": "#d1701a", "M4v1": "#7b5ea7", "M4v2": "#1b3a5b", "Физика": "#888888",
           "Кандидат": "#2e7d32", "Калафат": "#c62828"}


def grafiki(df):
    """Обща проверка: прогнозата отпреди 7 и 14 дни на всички модели срещу реалната кота.
    Издание: последното пускане за деня (от дневника). Ако денят липсва, най-близкият по-ранен."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.dates as mdates
    out = os.path.join(BASE, "output")
    dnes = dt.date.today()
    stamp = dt.datetime.now().strftime("%d.%m.%Y - %H\u2236%M\u2236%S")
    for H in (7, 14):
        tgt = dnes - dt.timedelta(days=H)
        izd = sorted({dt.date.fromisoformat(x) for x in df["издадена"] if dt.date.fromisoformat(x) <= tgt}, reverse=True)
        fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
        ime = os.path.join(out, "proverka_vsichki_%ddni - %s.png" % (H, stamp))
        if not izd or (tgt - izd[0]).days > 3:
            ax.text(0.5, 0.5, "Още няма архивирана прогноза отпреди %d дни (нужна е от %s)." % (H, tgt.strftime("%d.%m.%Y")),
                    ha="center", va="center", fontsize=13, transform=ax.transAxes)
            ax.set_axis_off()
            fig.savefig(ime, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(" [Проверка всички %d дни] няма прогноза отпреди %d дни." % (H, H))
            continue
        d0 = izd[0]
        g = df[(df["издадена"] == d0.isoformat()) & (df["ден"] <= H)].sort_values("ден")
        dd = [dt.date.fromisoformat(x) for x in g["за_дата"]]
        redove = []
        for m in MODELS:
            col = m + "_m"
            if col in g and g[col].notna().any():
                ax.plot(dd, g[col], color=CVETOVE.get(m, "k"), lw=2.6 if m == "M4v2" else 1.6,
                        ls=":" if m in ("Кандидат", "Калафат", "Физика") else "-", marker="o", ms=3.5, label=m)
                e = (g[col] - g["реално_m"]).dropna() * 100
                if len(e):
                    redove.append("%s %.1f см (%d дни)" % (m, e.abs().mean(), len(e)))
        r = g.dropna(subset=["реално_m"])
        ax.plot([dt.date.fromisoformat(x) for x in r["за_дата"]], r["реално_m"], color="black", lw=3, marker="s", ms=5,
                label="Реална кота Козлодуй")
        ax.set_title("Проверка на %d-дневните прогнози, издадени на %s, срещу реалната кота при Козлодуй\n"
                     "Всички модели са приведени към реалното ниво в деня на издаване (сравнява се прогнозираната промяна)."
                     % (H, d0.strftime("%d.%m.%Y")), fontsize=10)
        ax.set_ylabel("Кота, m (Балтийска скала)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="upper left", framealpha=0.4, fontsize=9)
        fig.text(0.5, 0.01, "Средна абсолютна грешка: " + (" | ".join(redove) if redove else "още няма реални данни"),
                 ha="center", fontsize=9)
        fig.savefig(ime, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(" [Проверка всички %d дни] издадена %s: %s" % (H, d0.strftime("%d.%m"), " | ".join(redove) or "няма реални данни"))


def main():
    os.makedirs(SL, exist_ok=True)
    df = build()
    import zhelezni_vrata                       # кандидат „Железни врата“ за ден 1 и 2 (в сянка)
    df = zhelezni_vrata.dobavi(df, BASE)
    for c in df.columns:   # числовите колони да са числа и когато даден модел още няма стойности
        if c.startswith("грешка_") or c.endswith("_m"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_csv(os.path.join(SL, "razliki_prognozi.csv"), index=False)
    txt = report(df)
    with open(os.path.join(SL, "problemi.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    n = df["реално_m"].notna().sum() if len(df) else 0
    print(" [Дневник] %d реда, от тях %d с известна реалност. Отчет: sluzhebni/problemi.txt" % (len(df), n))
    dnes = df[(df["издадена"] == df["издадена"].max()) & df["ЖВ_m"].notna()]
    if len(dnes):
        print(" [Железни врата] (в сянка) " + ", ".join("ден %d: %.3f m" % (int(r["ден"]), r["ЖВ_m"]) for _, r in dnes.iterrows()))
    try:
        grafiki(df)
    except Exception as e:
        print(" [Проверка всички] графиките не се получиха: %s" % str(e)[:120])


if __name__ == "__main__":
    main()
