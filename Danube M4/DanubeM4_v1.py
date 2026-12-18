# -*- coding: utf-8 -*-
"""
DanubeM4_v1 - оперативна прогноза за котата на Дунав при Козлодуй (1..14 дни).

Как е построена (обосновка: PROGRESS.md, тестове в tools/):
  - Дни 1-6: прогнозата на DanubeM_3 без промяна (стъпва на бюлетина на ИАППД, най-добрата проверена).
  - Дни 7-14: смесване ПО ПРИРАСТИ след 6-ия ден:
        M4(h) = M3(6) + 0.5 x [ (M3(h) - M3(6)) + (ядро(h) - ядро(6)) ]
    Така вълната, която бюлетинът вижда до ден 6, се запазва изцяло, а се смесва само
    по-нататъшното изменение. Ядрото ползва само ПРОМЕНИ: тренда на водомера Козлодуй и промяната
    на оттока при Базиаш (DanubeHIS). Обучено е на 11.2024-12.2025 (Лом), с реалното закъснение на Базиаш.
    Проверка върху 2026 при закъснение 2 дни (tools/core_v1_increment.py): средна абсолютна грешка
    ден 8: 15.0 срещу 16.1 см за M3, ден 10: 18.8 срещу 21.8, ден 12: 21.0 срещу 26.9, ден 14: 26.8 срещу 36.2.
    Простото средно 50/50 беше отхвърлено: при идваща вълна сваляше дни 10-14 с половин метър.
  - Поясът 95% е този на M3, преместен около новата стойност.

Пускане: първо DanubeM_3.py (в "Danube 3"), после  python3 DanubeM4_v1.py
Чете (без да променя): прогнозата на M3 от днес и кеша на водомера в "Danube 3".
Пише само в "Danube M4": data/upstream/bazias_live.csv, data/m4v1_forecast_log.csv, output/.
Аргументи: --date ГГГГ-ММ-ДД (пускане за минала дата, само за проверка), --offline (без интернет).
"""
import os, re, sys, glob, json, datetime as dt, urllib.request
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
D3 = os.path.join(os.path.dirname(BASE), "Danube 3")
UP = os.path.join(BASE, "data", "upstream")
LOG = os.path.join(BASE, "data", "m4v1_forecast_log.csv")
OUT = os.path.join(BASE, "output")
BAZ_LIVE = os.path.join(UP, "bazias_live.csv")
BULL = os.path.join(BASE, "data", "bulletin_iappd.csv")   # архив на бюлетина на ИАППД (всички станции)
STATIONS = {"ново село": "Ново село", "лом": "Лом", "оряхово": "Оряхово", "никопол": "Никопол",
            "свищов": "Свищов", "русе": "Русе", "силистра": "Силистра", "козлодуй": "Козлодуй"}
H_BASE = 6                  # последен ден, взет изцяло от M3
H_COMB = range(H_BASE, 15)  # ядрото се смята за тези дни (6 е опорният)
RIDGE = 1.0


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


TODAY = dt.date.fromisoformat(arg("--date")) if arg("--date") else dt.date.today()


# ---------------------------------------------------------------- данни
def fetch_bazias():
    """Последната стойност за Базиаш от danubehis.org/latest-results/Q (без вход). (дата, Q) или None."""
    raw = None
    for opit in (1, 2):   # при временна грешка на сайта: втори опит след 30 s
        try:
            rq = urllib.request.Request("https://www.danubehis.org/latest-results/Q",
                                        headers={"User-Agent": "Mozilla/5.0 (DanubeM4)"})
            raw = urllib.request.urlopen(rq, timeout=60).read().decode("utf-8", "replace")
            break
        except Exception as e:
            print(" [Базиаш] Страницата не се отваря (опит %d): %s" % (opit, str(e)[:100]))
            if opit == 1:
                import time
                time.sleep(30)
    if raw is None:
        return None
    txt = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), raw).replace("\\/", "/")
    m = re.search(r"RO42001_HYDRO<br />.{0,400}?(\d{4}-\d{2}-\d{2}) \d{2}:\d{2}<br /><strong>([\d,\.]+) m", txt, re.S)
    if not m:
        print(" [Базиаш] Стойността не е намерена на страницата (форматът може да се е сменил).")
        return None
    return dt.date.fromisoformat(m.group(1)), float(m.group(2).replace(",", ""))


def bazias_series():
    s = pd.read_csv(os.path.join(UP, "upstream_daily.csv"), index_col=0, parse_dates=True)["Q_Bazias"].dropna()
    if os.path.exists(BAZ_LIVE):
        lv = pd.read_csv(BAZ_LIVE, parse_dates=["date"]).set_index("date")["Q"]
        s = lv.combine_first(s)
    return s.sort_index()


def koz_series():
    lc = pd.read_csv(os.path.join(D3, "output", "SysArchCashe", "live_anchor_cache.csv"), index_col=0, parse_dates=True)
    return lc["koz"].dropna().astype(float)


def m3_today():
    """Последното пускане на M3 за деня: [(дата, кота, долна, горна, делта_см)]."""
    tag = TODAY.strftime("%d.%m.%Y")
    files = [f for f in glob.glob(os.path.join(D3, "output", "ResArchive", "**", "prognoza_kozloduy - %s - *.xlsx" % tag), recursive=True)
             if not os.path.basename(f).startswith("~$")]
    if not files:
        return None, None
    f = sorted(files, key=lambda x: os.path.basename(x).split(" - ")[-1])[-1]
    from openpyxl import load_workbook
    ws = load_workbook(f, read_only=True)["Прогноза"]
    lines = [str(r[0]) for r in ws.iter_rows(values_only=True) if r and r[0]]
    s = next((i for i, l in enumerate(lines) if "14-ДНЕВНА ПРОГНОЗА" in l), None)
    num = r"(-?\d+(?:\.\d+)?)"
    rx = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(\d+)\s+" + r"\s+".join([num] * 4))
    rows = []
    for l in lines[s + 1:] if s is not None else []:
        m = rx.match(l)
        if m:
            rows.append((dt.date.fromisoformat(m.group(1)), float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6))))
        elif rows:
            break
    return (rows if len(rows) == 14 else None), f


# ---------------------------------------------------------------- ядро
def core_features(L, lb, s_bazias=True):
    f = pd.DataFrame(index=L.index)
    f["dL1"] = L.diff()
    f["dL3"] = L.diff(3) / 3
    if s_bazias:
        b = lb.reindex(L.index)
        f["b1"], f["b2"], f["b3"] = b.diff(1), b.diff(2), b.diff(3)
    return f


def core_forecast(koz, baz, lag, s_bazias=True):
    """Промяна на котата (см) за h = 10..14 от ядрото. Обучение: Лом 11.2024-12.2025, Базиаш със същото закъснение."""
    bg = pd.read_csv(os.path.join(BASE, "data", "bg_levels.csv"), index_col=0, parse_dates=True).asfreq("D")
    # липсващ ден на Базиаш (например 25.11.2026 при грешка 404 на DanubeHIS): попълва се по права
    # между съседните дни, най-много 2 поредни липсващи дни
    lb = np.log(baz).asfreq("D").interpolate(limit=2, limit_area="inside")
    lb = lb.reindex(pd.date_range(lb.index[0], pd.Timestamp(TODAY), freq="D")).shift(lag)
    Ltr = bg.lom.loc["2024-11-18":"2025-12-31"].astype(float)
    Ftr = core_features(Ltr, lb, s_bazias)
    K = koz.asfreq("D")
    Fk = core_features(K, lb, s_bazias)
    t = pd.Timestamp(TODAY)
    if t not in Fk.index or pd.isna(K.get(t)):
        return None
    row = Fk.loc[t].copy()
    # Липсващ ден във водомера (например 14.11): трендът се взима като устойчив наклон
    # (Тейл-Сен) от наличните дни, вместо точната разлика.
    def _ts(days):
        pts = [(-k, K.get(t - pd.Timedelta(days=k))) for k in range(0, days + 1)]
        pts = [(x, y) for x, y in pts if y is not None and y == y]
        if len(pts) < 2:
            return None
        return float(np.median([(b[1] - a[1]) / (b[0] - a[0]) for i, a in enumerate(pts) for b in pts[i + 1:]]))
    if pd.isna(row["dL1"]):
        row["dL1"] = _ts(2)
    if pd.isna(row["dL3"]):
        row["dL3"] = _ts(4)
    if row.isna().any():
        return None
    x = row.values.astype(float)
    out = {}
    cols = list(Ftr.columns)
    for h in H_COMB:
        a = pd.concat([Ftr, (Ltr.shift(-h) - Ltr).rename("y")], axis=1).dropna()
        X = a[cols].values
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - mu) / sd
        w = np.linalg.solve(Xs.T @ Xs + RIDGE * np.eye(len(cols)), Xs.T @ (a.y.values - a.y.mean()))
        out[h] = float(((x - mu) / sd) @ w + a.y.mean())
    return out


def archive_bulletin():
    """Запазва целия бюлетин на ИАППД (appd-bg.org/forecasts): станция, дата, max, прогноза, min (см).
    Разчитането е същото като в стария DanubeM_4.py, проверено на живо на 17.11.2026.
    Годината на всяка дата се избира най-близо до днес (без грешка около Нова година)."""
    try:
        import requests
        from bs4 import BeautifulSoup
        r = requests.get("https://appd-bg.org/forecasts", headers={"User-Agent": "Mozilla/5.0 (DanubeM4)"}, timeout=30)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or "utf-8"
        text = BeautifulSoup(r.text, "html.parser").get_text("\n", strip=True)
    except Exception as e:
        print(" [Бюлетин] Страницата на ИАППД не се отваря: %s" % str(e)[:100])
        return
    low = text.lower()
    pos = sorted((low.find(n), n) for n in STATIONS if low.find(n) >= 0)
    rows = []
    for i, (p0, n) in enumerate(pos):
        seg = text[p0:(pos[i + 1][0] if i + 1 < len(pos) else len(text))]
        dates = re.findall(r"(\d{2})\.(\d{2})", seg)
        def _row(a, b):
            mm = re.search(r"(?is)\b" + a + r"\b(.*?)(?:\b" + b + r"\b|$)", seg)
            return [int(v) for v in re.findall(r"-?\d+", mm.group(1))] if mm else []
        mx, fc, mn = _row("max", "прогноза"), _row("прогноза", "min"), _row("min", "zzz")
        for k, (dd, mo) in enumerate(dates):
            if k >= len(fc):
                break
            cands = []
            for yr in (TODAY.year - 1, TODAY.year, TODAY.year + 1):
                try:
                    cands.append(dt.date(yr, int(mo), int(dd)))
                except ValueError:
                    pass
            if cands:
                d = min(cands, key=lambda x: abs((x - TODAY).days))
                rows.append({"issue": TODAY.isoformat(), "station": STATIONS[n], "date": d.isoformat(),
                             "max": mx[k] if k < len(mx) else None, "fc": fc[k], "min": mn[k] if k < len(mn) else None})
    if not rows:
        print(" [Бюлетин] Не е разчетена нито една станция (форматът на страницата може да се е сменил).")
        return
    df = pd.DataFrame(rows)
    if os.path.exists(BULL):
        df = pd.concat([pd.read_csv(BULL).astype(str), df.astype(str)])
    df = df.astype(str).drop_duplicates(["issue", "station", "date"], keep="last")
    df.to_csv(BULL, index=False)
    print(" [Бюлетин] Архивиран: %s." % ", ".join(sorted({r["station"] for r in rows})))


# ---------------------------------------------------------------- проверка срещу реалността
def real_levels():
    """Реалната кота Козлодуй (m) по дни: калибрирана нула + водомер/100, както в M3 (само чете кеша му)."""
    lc = pd.read_csv(os.path.join(D3, "output", "SysArchCashe", "live_anchor_cache.csv"), index_col=0, parse_dates=True)
    pr = lc[["E", "koz"]].dropna()
    if len(pr) < 15 or float((pr.E - pr.koz / 100).std()) > 0.10:
        return pd.Series(dtype=float)
    kz = float((pr.E - pr.koz / 100).median())
    return (kz + lc.koz.dropna() / 100.0).sort_index()


def _stats_line(name, f, real):
    e = (f - real).dropna() * 100
    if not len(e):
        return "%s: още няма реални отчети." % name
    return "%s: дни %d | средна грешка %+.1f см | средна абсолютна %.1f см | най-голямо %+.1f см" % (
        name, len(e), e.mean(), e.abs().mean(), e.loc[e.abs().idxmax()])


def _empty_figure(path, title, msg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 4), dpi=120)
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12, color="#16324f")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def check_figure(horizon, stamp):
    """Прогнозата на M4v1, издадена преди `horizon` дни (последното пускане за деня, при липса - най-близкия
    по-ранен ден до 7 дни назад), срещу реалната кота. M3 от същия ден - за сравнение."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.dates as mdates
    png = os.path.join(OUT, "proverka_M4v1_%ddni - %s.png" % (horizon, stamp))
    title = "Проверка на %d-дневната прогноза на DanubeM4_v1: прогнозирано срещу реално" % horizon
    target = TODAY - dt.timedelta(days=horizon)
    lg = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=["issue"])
    issue = None
    for back in range(0, 8):
        d = (target - dt.timedelta(days=back)).isoformat()
        if (lg["issue"].astype(str) == d).any():
            issue = d
            break
    if issue is None:
        first = dt.date.fromisoformat(str(lg["issue"].min())) if len(lg) else None
        when = ("на " + (first + dt.timedelta(days=horizon)).strftime("%d.%m.%Y")) if first else "%d дни след първото пускане на M4v1" % horizon
        msg = ("Архивът на M4v1 още не съдържа прогноза отпреди %d дни.\nПървата проверка ще е възможна %s." % (horizon, when))
        _empty_figure(png, title, msg)
        print(" [Проверка %d дни] %s" % (horizon, msg.replace("\n", " ")))
        return png
    sub = lg[(lg["issue"].astype(str) == issue) & (lg["h"] <= horizon)].sort_values("h")
    dates = pd.to_datetime(sub["date"])
    real = real_levels()
    iss = pd.Timestamp(issue)
    span = pd.date_range(iss, dates.max(), freq="D")
    rv = real.reindex(span)
    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
    ax.fill_between(dates, sub.lo95_m, sub.hi95_m, color="#1b3a5b", alpha=0.10, label="Пояс 95% на M4v1")
    ax.plot(dates, sub.m4v1_m, color="#1b3a5b", lw=2.6, marker="o", ms=5, label="M4v1, издадена на %s" % iss.strftime("%d.%m.%Y"))
    ax.plot(dates, sub.m3_m, color="#d1701a", lw=2, ls="--", marker="s", ms=4, label="M3, издадена на %s" % iss.strftime("%d.%m.%Y"))
    if rv.notna().any():
        ax.plot(span, rv.values, color="#2e7d32", lw=2.6, marker="D", ms=5, label="Реална кота Козлодуй")
    ax.axvline(iss, color="#555", ls=":", lw=1.2)
    r_at = real.reindex(dates).values
    m4s = pd.Series(sub.m4v1_m.values, index=dates); m3s = pd.Series(sub.m3_m.values, index=dates)
    rs = pd.Series(r_at, index=dates)
    hits = int(((rs >= pd.Series(sub.lo95_m.values, index=dates)) & (rs <= pd.Series(sub.hi95_m.values, index=dates))).sum())
    lines = [_stats_line("M4v1", m4s, rs) + " | в 95%% пояс %d от %d" % (hits, int(rs.notna().sum())), _stats_line("M3", m3s, rs)]
    note = "" if issue == target.isoformat() else "\nЗа %s няма архив - използвана е най-близката по-ранна прогноза." % target.strftime("%d.%m.%Y")
    ax.set_title(title + note, fontsize=10)
    ax.set_ylabel("Кота, m (Балтийска скала)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", framealpha=0.4)
    for k, t in enumerate(lines):
        fig.text(0.5, 0.045 - 0.03 * k, t, ha="center", fontsize=8.5, color="#16324f")
    fig.subplots_adjust(bottom=0.16)
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    for t in lines:
        print(" [Проверка %d дни] %s" % (horizon, t))
    return png


def stats_figure(stamp):
    """Натрупана статистика: средна абсолютна грешка по ден напред за M4v1, M3 и 'без промяна',
    по всички архивни прогнози, за които вече има реален отчет."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    png = os.path.join(OUT, "statistika_M4v1 - %s.png" % stamp)
    title = "Натрупана статистика: средна абсолютна грешка по ден напред (DanubeM4_v1, DanubeM_3, без промяна)"
    if not os.path.exists(LOG):
        _empty_figure(png, title, "Архивът на M4v1 още е празен.")
        return png
    lg = pd.read_csv(LOG)
    real = real_levels()
    lg["real"] = real.reindex(pd.to_datetime(lg["date"])).values
    lg["real0"] = real.reindex(pd.to_datetime(lg["issue"])).values
    ok = lg.dropna(subset=["real", "real0"])
    if not len(ok):
        _empty_figure(png, title, "Още няма прогнози с реален отчет.\nСтатистиката започва от деня след първото пускане.")
        print(" [Статистика] Още няма прогнози с реален отчет.")
        return png
    g = ok.assign(e4=(ok.m4v1_m - ok.real).abs() * 100, e3=(ok.m3_m - ok.real).abs() * 100,
                  e0=(ok.real0 - ok.real).abs() * 100).groupby("h").agg(n=("e4", "size"), m4=("e4", "mean"),
                                                                             m3=("e3", "mean"), p=("e0", "mean"))
    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
    ax.plot(g.index, g.m4, color="#1b3a5b", lw=2.6, marker="o", label="DanubeM4_v1")
    ax.plot(g.index, g.m3, color="#d1701a", lw=2, ls="--", marker="s", label="DanubeM_3")
    ax.plot(g.index, g.p, color="#777777", lw=1.6, ls=":", marker="x", label="Без промяна")
    for h, r in g.iterrows():
        ax.annotate("n=%d" % r.n, (h, max(r.m4, r.m3, r.p)), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color="#555")
    ax.set_xticks(range(1, 15))
    ax.set_xlabel("Ден напред")
    ax.set_ylabel("Средна абсолютна грешка, см")
    ax.set_title(title + "\nИздадени прогнози: %s .. %s. n = брой сравнени прогнози за деня." % (
        str(ok.issue.min()), str(ok.issue.max())), fontsize=10)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", framealpha=0.4)
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(" [Статистика] " + " | ".join("ден %d: M4v1 %.1f, M3 %.1f, без пром. %.1f (n=%d)" % (h, r.m4, r.m3, r.p, r.n)
                                         for h, r in g.iterrows() if h in (1, 3, 7, 10, 14)))
    return png


# ---------------------------------------------------------------- главна
def main():
    print("\nDanubeM4_v1 - %s" % TODAY.strftime("%d.%m.%Y"))
    m3, f3 = m3_today()
    if m3 is None:
        print(" [СТОП] Няма прогноза на DanubeM_3 от днес. Пуснете първо DanubeM_3.py.")
        return
    print(" M3: %s" % os.path.basename(f3))

    if "--offline" not in sys.argv and "--date" not in sys.argv:
        archive_bulletin()
    if "--offline" not in sys.argv:
        got = fetch_bazias()
        if got:
            d, q = got
            df = pd.DataFrame([{"date": d.isoformat(), "Q": q}])
            if os.path.exists(BAZ_LIVE):
                df = pd.concat([pd.read_csv(BAZ_LIVE).astype({"date": str}), df]).drop_duplicates("date", keep="last")
            df.sort_values("date").to_csv(BAZ_LIVE, index=False)
            print(" [Базиаш] %s: %.0f m3/s (архивирано)" % (d.strftime("%d.%m.%Y"), q))
    baz = bazias_series()
    baz = baz[baz.index <= pd.Timestamp(TODAY)]
    lag = (TODAY - baz.index[-1].date()).days
    print(" [Базиаш] последна стойност от %s, закъснение %d %s" % (baz.index[-1].strftime("%d.%m.%Y"), lag, "ден" if lag == 1 else "дни"))

    koz = koz_series()
    koz = koz[koz.index <= pd.Timestamp(TODAY)]
    # ПОПРАВКА 16.12.2026 (одобрена): при Базиаш по-стар от 4 дни ядрото работи само с тренда на
    # Козлодуй, без члена за Базиаш (проверка назад 09-12.2026, 74 издавания: дни 7-10 34.4 и 34.4 см,
    # дни 11-14 55.7 срещу 55.6 см с Базиаш, M3 34.1 и 57.9 см).
    s_baz = lag <= 4
    core = core_forecast(koz, baz, lag, s_baz)
    # ПОПРАВКА 18.12.2026 (одобрена): ако членовете за Базиаш са празни (дупка в архива, например
    # 13-16.12.2026), ядрото минава само на тренда на Козлодуй, както при закъснение над 4 дни.
    baz_dupka = False
    if core is None and s_baz:
        core = core_forecast(koz, baz, lag, False)
        baz_dupka = core is not None
    if core is None:
        print(" [Ядро] Няма достатъчно данни (водомер Козлодуй за днес и 3 дни назад) - M4v1 = M3.")
    elif baz_dupka:
        print(" [Ядро] Липсват дни на Базиаш в последните 3 дни - ядрото е само по тренда на водомера Козлодуй.")
    elif not s_baz:
        print(" [Ядро] Базиаш е по-стар от 4 дни - ядрото е само по тренда на водомера Козлодуй.")

    E0 = m3[0][1] - m3[0][4] / 100.0          # днешната кота, от която тръгва M3
    rows = []
    for h, (d, lvl, lo, hi, _) in enumerate(m3, start=1):
        c = (E0 + core[h] / 100.0) if (core and h in core) else None
        if core and h > H_BASE:
            m3b = m3[H_BASE - 1][1]
            new = m3b + 0.5 * ((lvl - m3b) + (core[h] - core[H_BASE]) / 100.0)
        else:
            new = lvl
        sh = new - lvl
        rows.append({"issue": TODAY.isoformat(), "h": h, "date": d.isoformat(), "m3_m": round(lvl, 3),
                     "core_m": (round(c, 3) if c is not None else None), "m4v1_m": round(new, 3),
                     "lo95_m": round(lo + sh, 3), "hi95_m": round(hi + sh, 3),
                     "bazias_date": baz.index[-1].date().isoformat(), "bazias_lag": lag})
    tab = pd.DataFrame(rows)

    print("\n  Дата        Ден   M3 (m)   M4v1 (m)   Долна 95%   Горна 95%   Ядро: изменение след ден 6 (см)")
    for r in rows:
        ci = ("%+6.1f" % (core[r["h"]] - core[H_BASE])) if (core and r["h"] > H_BASE) else "     -"
        print("  %s  %3d   %6.3f   %6.3f     %6.3f      %6.3f      %s" % (
            r["date"], r["h"], r["m3_m"], r["m4v1_m"], r["lo95_m"], r["hi95_m"], ci))
    print("\n Дни 1-6 = M3. Дни 7-14 = M3 до ден 6 + средно от по-нататъшните изменения на M3 и ядрото. Пояс = на M3, преместен.")

    if "--date" not in sys.argv:
        old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame()
        pd.concat([old, tab]).drop_duplicates(["issue", "h"], keep="last").to_csv(LOG, index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt, matplotlib.dates as mdates
        dd = [TODAY] + [dt.date.fromisoformat(r["date"]) for r in rows]
        fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
        ax.fill_between(dd, [E0] + [r["lo95_m"] for r in rows], [E0] + [r["hi95_m"] for r in rows],
                        color="#1b3a5b", alpha=0.10, label="Пояс 95% (на M3, преместен)")
        ax.plot(dd, [E0] + [r["m3_m"] for r in rows], color="#d1701a", ls="--", lw=2, marker="s", ms=4, label="DanubeM_3")
        ax.plot(dd, [E0] + [r["m4v1_m"] for r in rows], color="#1b3a5b", lw=2.6, marker="o", ms=5, label="DanubeM4_v1")
        if core:
            ax.axvspan(TODAY + dt.timedelta(days=H_BASE, hours=12), TODAY + dt.timedelta(days=14, hours=12),
                       color="#2e7d32", alpha=0.06, label="Дни със смесване (7-14)")
        ax.set_title("Прогноза за котата на Дунав при Козлодуй - DanubeM4_v1 (%s)\nДни 1-6 = M3, дни 7-14 = смесване по прирасти с ядрото. "
                     "Базиаш от %s (закъснение %d %s)." % (TODAY.strftime("%d.%m.%Y"), baz.index[-1].strftime("%d.%m.%Y"), lag, "ден" if lag == 1 else "дни"), fontsize=10)
        ax.set_ylabel("Кота, m (Балтийска скала)")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="upper left", framealpha=0.4)
        os.makedirs(OUT, exist_ok=True)
        pref = ("proba_za_%s_" % TODAY.strftime("%d.%m.%Y")) if "--date" in sys.argv else ""   # пускане за минала дата - само проверка
        png = os.path.join(OUT, pref + "prognoza_M4v1 - %s.png" % dt.datetime.now().strftime("%d.%m.%Y - %H∶%M∶%S"))
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(" Графика: %s" % png)
    except Exception as e:
        print(" [Графика] неуспешна: %s" % str(e)[:150])

    # --- проверка срещу реалността и натрупана статистика (само при истинско пускане) ---
    if "--date" not in sys.argv:
        stamp = dt.datetime.now().strftime("%d.%m.%Y - %H\u2236%M\u2236%S")
        for fn, a in ((check_figure, (7, stamp)), (check_figure, (14, stamp)), (stats_figure, (stamp,))):
            try:
                pth = fn(*a)
                print(" Графика: %s" % pth)
            except Exception as e:
                print(" [Проверка] неуспешна: %s" % str(e)[:150])


if __name__ == "__main__":
    main()
