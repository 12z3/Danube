# -*- coding: utf-8 -*-
"""
DanubeM_4 - прогноза за котата на Дунав при Козлодуй за 1..14 дни (РАЗРАБОТКА).

Работи успоредно с DanubeM_3 и не пипа неговите файлове. Пише в output/SysArchCashe/m4_*.csv
и в output/ResArchive/prognoza4_kozloduy_*.png. Докато не бъде проверен с reforecast,
официалната прогноза остава тази на DanubeM_3.

ЛОГИКА (всяка стъпка е обоснована с данни, виж бележките при константите):
 1. Дни, покрити от официалния бюлетин на ИАППД за Оряхово:
        промяна Козлодуй(h) = K_ORY x официална промяна Оряхово(h).
 2. Дни след края на бюлетина: към промяната на последния бюлетинен ден се добавя
        W_Q[h] x S_Q x (ln Q(h) - ln Q(края на бюлетина)),
    където Q е прогнозният отток на GloFAS (Open-Meteo Flood API) за Козлодуй.
    Ползва се само ПРОМЯНАТА на оттока, не абсолютната му стойност.
 3. Ако няма бюлетин: дни 1..3 от регресия по тренда на Козлодуй и Ново село (обучена
    върху 2020-2024 при всяко пускане), после като т. 2 от днешния ден.
 4. Режим (застой, покачване, спад, преход) - от очакваната промяна за 3 дни и
    наблюдавания тренд, с праг от историята при подобно ниво. Не потиска прогнозата.
 5. Всеки ден архивира целия бюлетин (всички станции, max/прогноза/min), прогнозния
    отток и собствената си прогноза - за честна проверка по-късно.
"""
import os, sys, re, math, datetime as dt, importlib.util
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("DanubeM_3", os.path.join(BASE, "DanubeM_3.py"))
m3 = importlib.util.module_from_spec(_spec)
_argv = sys.argv
sys.argv = [sys.argv[0]]          # M3 чете аргументите при зареждане - подаваме празни
_spec.loader.exec_module(m3)
sys.argv = _argv

SYS = m3.SYS_ARCH_DIR
RES = m3.RES_ARCHIVE_DIR
M4_LIVE = os.path.join(SYS, "m4_live.csv")            # дневни живи нива (Козлодуй, Лом, Оряхово, Ново село)
M4_BULL = os.path.join(SYS, "m4_bulletin.csv")        # архив на бюлетина на ИАППД
M4_QFC = os.path.join(SYS, "m4_qforecast.csv")        # архив на прогнозния отток
M4_LOG = os.path.join(SYS, "m4_forecast_log.csv")     # архив на прогнозите на M4

# --- Константи с произход ---
# Козлодуй се мени колкото Оряхово: наклон 1.02, корелация 0.97-0.98 (2020-2024, 3 и 6 дни).
K_ORY = 1.02
# Промяна на котата (см) за единица промяна на ln(отток), от промените за 7 дни 2020-2024
# при ниво под 23.0 m (наклон 233, r=0.85). Изчислено от историята, не по живите дни.
S_Q = 233.0
# Тегло на сигнала от прогнозния отток по ден напред. ВРЕМЕННО 1.0 за всички дни.
# Ще се определи от архива на минали прогнози (reforecast 2020-2022).
W_Q = {h: 1.0 for h in range(1, 15)}
# Временни σ (см) по ден напред - от публикуваните грешки на M3 върху живия архив.
# Ще се заменят с калибровка от reforecast и от архива на бюлетина.
SIG_CM = {1: 2.3, 2: 3.9, 3: 5.8, 4: 7.7, 5: 9.8, 6: 12.1, 7: 13.4, 8: 14.7, 9: 16.1,
          10: 17.5, 11: 19.7, 12: 21.3, 13: 23.1, 14: 25.5}
STEP_MAX_CM = 80   # над историческия максимум на дневна промяна в Оряхово (78 см)
H = 14
# Имената на станциите за показване и за архива (вътрешните ключове са с малки букви).
STATION_NAMES = {"ново село": "Ново село", "лом": "Лом", "козлодуй": "Козлодуй", "оряхово": "Оряхово",
                 "никопол": "Никопол", "свищов": "Свищов", "русе": "Русе", "силистра": "Силистра"}


def disp(n):
    """Име на станция с главна буква."""
    return STATION_NAMES.get(n, n[:1].upper() + n[1:])


# =============================================================================
# ДАННИ
# =============================================================================
def fetch_bulletin():
    """Целият бюлетин на ИАППД: {станция: {дата: (max, прогноза, min)}} в см. {} при неуспех."""
    if not m3._NET_OK:
        return {}
    try:
        html = m3._http_text("https://appd-bg.org/forecasts")
        text = m3.BeautifulSoup(html, "html.parser").get_text("\n", strip=True)
    except Exception:
        return {}
    low = text.lower()
    names = m3._APPD_FC_STATIONS
    pos = sorted((low.find(n), n) for n in names if low.find(n) >= 0)
    today = dt.date.today()
    out = {}
    for i, (p, n) in enumerate(pos):
        seg = text[p:(pos[i + 1][0] if i + 1 < len(pos) else len(text))]
        dates = re.findall(r"(\d{2})\.(\d{2})", seg)
        def _row(a, b):
            mm = re.search(r"(?is)\b" + a + r"\b(.*?)(?:\b" + b + r"\b|$)", seg)
            return [int(v) for v in re.findall(r"-?\d+", mm.group(1))] if mm else []
        mx, fc, mn = _row("max", "прогноза"), _row("прогноза", "min"), _row("min", "zzz")
        st = {}
        for k, (dd, mo) in enumerate(dates):
            if k >= len(fc):
                break
            cands = []
            for yr in (today.year - 1, today.year, today.year + 1):
                try:
                    cands.append(dt.date(yr, int(mo), int(dd)))
                except ValueError:
                    pass
            if cands:
                d = min(cands, key=lambda x: abs((x - today).days))
                st[d] = (mx[k] if k < len(mx) else None, fc[k], mn[k] if k < len(mn) else None)
        if st:
            out[n] = st
    return out


def fetch_qforecast():
    """Отток (m3/s) за Козлодуй от Open-Meteo Flood API: 92 дни назад + 16 напред. {} при неуспех."""
    import json, urllib.parse, urllib.request
    try:
        pp = {"latitude": 43.79, "longitude": 23.77, "daily": "river_discharge",
              "forecast_days": 16, "past_days": 92}
        url = "https://flood-api.open-meteo.com/v1/flood?" + urllib.parse.urlencode(pp)
        rq = urllib.request.Request(url, headers={"User-Agent": "danube-model"})
        with urllib.request.urlopen(rq, timeout=30) as r:
            dj = json.loads(r.read().decode("utf-8"))
        dd = dj.get("daily", {})
        return {dt.date.fromisoformat(t): float(q) for t, q in zip(dd.get("time", []), dd.get("river_discharge", []))
                if q is not None and q > 0}
    except Exception:
        return {}


def _append_csv(path, df, keys):
    """Добавя редове към CSV. При повторение на ключа остава последният запис."""
    try:
        if os.path.exists(path):
            df = pd.concat([pd.read_csv(path), df.astype({k: str for k in keys})], ignore_index=True)
        df = df.astype({k: str for k in keys}).drop_duplicates(keys, keep="last")
        df.to_csv(path, index=False)
    except Exception as e:
        print(" [Архив] Неуспешен запис в %s: %s" % (os.path.basename(path), str(e)[:100]))


def koz_zero_from_m3():
    """Калибрираната нула на водомера Козлодуй - по същия начин като M3 (само чете кеша му)."""
    lc = m3.read_live_cache()
    pairs = [(v["E"], v["koz"]) for v in lc.values() if v.get("E") == v.get("E") and v.get("koz") == v.get("koz")]
    if len(pairs) >= m3.MIN_ANCHOR_DAYS:
        d = np.array([e - k / 100.0 for e, k in pairs])
        if float(np.std(d, ddof=1)) <= m3.ANCHOR_MAX_SD:
            return float(np.median(d))
    return None


# =============================================================================
# ИСТОРИЯ (за резервния модел дни 1..3 и за прага на режима)
# =============================================================================
def load_history():
    km_L, kL, sL = m3.load_station("Лом")
    km_O, kO, sO = m3.load_station("Оряхово")
    ns = m3.try_load_station("Ново село")
    wO = (km_L - m3.KM_KOZLODUY) / (km_L - km_O)
    idx = pd.date_range(min(sL), max(sL), freq="D")
    df = pd.DataFrame(index=idx)
    df["lom"] = pd.Series({pd.Timestamp(d): v for d, v in sL.items()})
    df["ory"] = pd.Series({pd.Timestamp(d): v for d, v in sO.items()})
    df["ns"] = pd.Series({pd.Timestamp(d): v for d, v in ns[2].items()}) if ns else np.nan
    df["E"] = (1 - wO) * (kL + df.lom / 100) + wO * (kO + df.ory / 100)
    return df, dict(kL=kL, kO=kO, wO=wO)


def fit_near(hist, with_ns):
    """Линейна регресия за промяната след h=1..3 дни: тренд на Козлодуй (+ Ново село)."""
    E = hist.E * 100
    F = pd.DataFrame({"dE1": E.diff(), "dE3": E.diff(3) / 3})
    if with_ns:
        F["dN1"] = hist.ns.diff()
        F["dN2"] = hist.ns.diff(2) / 2
    coefs = {}
    for h in (1, 2, 3):
        Z = pd.concat([F, (E.shift(-h) - E).rename("y")], axis=1).dropna()
        A = np.c_[np.ones(len(Z)), Z[F.columns].values]
        coefs[h] = (list(F.columns), np.linalg.lstsq(A, Z.y.values, rcond=None)[0])
    return coefs


def regime_threshold(hist, level_m):
    """Праг (см/ден) за 'застой': 30-ти перцентил на средната дневна промяна за 3 дни
    в историята при ниво в рамките на +-0.5 m от днешното (поне 60 дни)."""
    c3 = (hist.E.shift(-3) - hist.E).abs() * 100 / 3
    sel = c3[(hist.E - level_m).abs() <= 0.5].dropna()
    if len(sel) < 60:
        sel = c3[(hist.E - level_m).abs() <= 1.0].dropna()
    return float(np.quantile(sel, 0.30)) if len(sel) else 2.0


def forecast_core(d0, E0, kz, lc, ory_now, ory_fc, Q, hist, nsv, verbose=False):
    """Ядрото на M4. Връща (промени в см по ден, източник по ден, последен ден с бюлетин или тренд,
    функция за наблюдавания тренд). Ползва САМО подадените данни - затова служи и за възстановяване
    на прогноза към минала дата (тогава lc и nsv съдържат само дни до d0, а Q е прогнозата от d0)."""
    delta, src = {}, {}
    # 1. бюлетин за Оряхово
    H_off = 0
    for h in range(1, H + 1):
        d = d0 + dt.timedelta(days=h)
        if d in ory_fc and H_off == h - 1 and ory_now is not None:
            delta[h] = K_ORY * (ory_fc[d] - ory_now)
            src[h] = "бюлетин"
            H_off = h

    def _E(d):
        r = lc.get(d.isoformat())
        if r and r.get("koz") == r.get("koz") and kz is not None:
            return (kz + r["koz"] / 100.0) * 100
        return None

    def _trend(days):
        # Устойчив наклон (см/ден) по метода на Тейл-Сен за последните `days` дни,
        # от наличните дни в кеша на M3 плюс d0. Липсващ ден не пречи. None при < 3 точки.
        pts = [(0, E0 * 100)] + [(-k, _E(d0 - dt.timedelta(days=k))) for k in range(1, days + 1)]
        pts = [(x, y) for x, y in pts if y is not None]
        if len(pts) < 3:
            return None
        sl = [(b[1] - a[1]) / (b[0] - a[0]) for i, a in enumerate(pts) for b in pts[i + 1:] if b[0] != a[0]]
        return float(np.median(sl))

    # 3. без бюлетин: дни 1..3 от тренда (+ Ново село, ако има три поредни дни)
    if H_off == 0:
        e0 = E0 * 100
        t1, t3 = _trend(2), _trend(4)
        if t1 is not None and t3 is not None:
            n0, n1, n2 = (nsv.get((d0 - dt.timedelta(days=k)).isoformat()) for k in (0, 1, 2))
            use_ns = all(x is not None and x == x for x in (n0, n1, n2))
            co = fit_near(hist, use_ns)
            feat = {"dE1": t1, "dE3": t3}
            if use_ns:
                feat.update(dN1=n0 - n1, dN2=(n0 - n2) / 2)
            for h in (1, 2, 3):
                cols, b = co[h]
                delta[h] = float(b[0] + sum(b[i + 1] * feat[c] for i, c in enumerate(cols)))
                src[h] = "тренд" + (" + Ново село" if use_ns else "")
            H_off = 3
            if verbose:
                print(" [Без бюлетин] Дни 1-3 от тренда%s." % (" и Ново село" if use_ns else ""))

    # 2. след бюлетина (или тренда): промяна на прогнозния отток
    q_base = Q.get(d0 + dt.timedelta(days=H_off))
    for h in range(H_off + 1, H + 1):
        d = d0 + dt.timedelta(days=h)
        b = delta.get(H_off, 0.0)
        if q_base and Q.get(d):
            delta[h] = b + W_Q[h] * S_Q * (math.log(Q[d]) - math.log(q_base))
            src[h] = "отток"
        else:
            delta[h] = b
            src[h] = "задържане (няма отток)"
    return delta, src, H_off, _trend



# =============================================================================
# ПРОГНОЗА
# =============================================================================
def main():
    d_now = dt.date.today()
    print("\nDanubeM_4 (разработка) - %s" % d_now.strftime("%d.%m.%Y"))
    hist, kk = load_history()

    # --- живи данни ---
    live = m3.fetch_iappd_live() or {}
    lv = {k: (live.get(k) or {}).get("level") for k in ("Козлодуй", "Лом", "Оряхово", "Ново село")}
    for k, v in m3.LIVE_OVERRIDE.items():
        if v is not None:
            lv[k] = v
    print(" Живи нива (см): " + ", ".join("%s=%s" % (k, v) for k, v in lv.items()))
    _append_csv(M4_LIVE, pd.DataFrame([{"date": d_now.isoformat(), **{k: lv[k] for k in lv}}]), ["date"])

    bull = fetch_bulletin()
    if bull:
        rows = [{"issue": d_now.isoformat(), "station": disp(st), "date": d.isoformat(), "max": v[0], "fc": v[1], "min": v[2]}
                for st, ser in bull.items() for d, v in ser.items()]
        _append_csv(M4_BULL, pd.DataFrame(rows), ["issue", "station", "date"])
        print(" [Бюлетин] Станции: %s. Архивиран." % ", ".join(disp(x) for x in bull))
    Q = fetch_qforecast()
    if Q:
        _append_csv(M4_QFC, pd.DataFrame([{"issue": d_now.isoformat(), "date": d.isoformat(), "Q": q}
                                          for d, q in Q.items() if d >= d_now]), ["issue", "date"])
        print(" [Отток] Прогнозен отток за %d дни напред. Архивиран." % sum(1 for d in Q if d > d_now))

    # --- днешна кота ---
    kz = koz_zero_from_m3()
    if kz is not None and lv["Козлодуй"] is not None:
        E_now = kz + lv["Козлодуй"] / 100.0
        anchor = "водомер Козлодуй (нула %.2f m)" % kz
    elif lv["Лом"] is not None and lv["Оряхово"] is not None:
        E_now = (1 - kk["wO"]) * (kk["kL"] + lv["Лом"] / 100) + kk["wO"] * (kk["kO"] + lv["Оряхово"] / 100)
        anchor = "реконструкция Лом-Оряхово"
    else:
        print(" [СТОП] Няма живи нива - прогноза не може да се направи.")
        return
    print(" Днешна кота: %.3f m (%s)" % (E_now, anchor))

    # --- 1. бюлетин за Оряхово ---
    ory_fc = {}
    ory = bull.get("оряхово", {})
    ory_now = lv["Оряхово"]
    if ory and ory_now is not None:
        vals = [ory[d][1] for d in sorted(ory)]
        ok = (abs(vals[0] - ory_now) <= STEP_MAX_CM and
              all(abs(b - a) <= STEP_MAX_CM for a, b in zip(vals, vals[1:])))
        if ok:
            ory_fc = {d: v[1] for d, v in ory.items()}
        else:
            print(" [Бюлетин] Прогнозата за Оряхово е физически несъвместима - не се ползва.")
    lc = m3.read_live_cache()
    mlog = pd.read_csv(M4_LIVE) if os.path.exists(M4_LIVE) else pd.DataFrame()
    nsv = {r["date"]: r.get("Ново село") for _, r in mlog.iterrows()} if len(mlog) else {}
    delta, src, H_off, _trend = forecast_core(d_now, E_now, kz, lc, ory_now, ory_fc, Q, hist, nsv, verbose=True)

    # --- 4. режим ---
    T = regime_threshold(hist, E_now)
    fwd = delta.get(3, 0.0) / 3.0
    trend = _trend(4)
    trend = trend if trend is not None else 0.0
    if abs(fwd) < T and abs(trend) < T:
        regime = "ЗАСТОЙ"
    elif abs(fwd) >= T and abs(trend) >= T and np.sign(fwd) != np.sign(trend):
        regime = "ПРЕХОД"
    elif abs(fwd) >= T:
        regime = "ПОКАЧВАНЕ" if fwd > 0 else "СПАД"
    else:
        regime = "ЗАТИХВАНЕ (трендът не продължава)"
    print(" Режим: %s  (очаквано %+.1f см/ден за 3 дни, наблюдавано %+.1f см/ден, праг %.1f см/ден)"
          % (regime, fwd, trend, T))

    # --- таблица ---
    rows = []
    for h in range(1, H + 1):
        d = d_now + dt.timedelta(days=h)
        lvl = E_now + delta[h] / 100.0
        s = SIG_CM[h] / 100.0
        rows.append({"issue": d_now.isoformat(), "h": h, "date": d.isoformat(), "level_m": round(lvl, 3),
                     "lo95_m": round(lvl - 1.96 * s, 3), "hi95_m": round(lvl + 1.96 * s, 3),
                     "delta_cm": round(delta[h], 1), "source": src[h], "regime": regime})
    tab = pd.DataFrame(rows)
    print("\n  Дата        Ден   Кота (m)   Долна 95%  Горна 95%   Промяна (см)   Източник")
    for r in rows:
        print("  %s  %3d   %7.3f    %7.3f    %7.3f      %+7.1f      %s" % (
            r["date"], r["h"], r["level_m"], r["lo95_m"], r["hi95_m"], r["delta_cm"], r["source"]))
    print("\n Поясът е ВРЕМЕНЕН (от грешките на M3). Теглото на оттока е ВРЕМЕННО 1.0 - до проверката с reforecast.")
    _append_csv(M4_LOG, tab, ["issue", "h"])

    # --- графика: M4 срещу последната прогноза на M3 от днес ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt, matplotlib.dates as mdates, glob
        fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
        dd = [d_now] + [dt.date.fromisoformat(r["date"]) for r in rows]
        ax.plot(dd, [E_now] + [r["level_m"] for r in rows], color="#1b3a5b", lw=2.6, marker="o", ms=5, label="DanubeM_4 (разработка)")
        ax.fill_between(dd, [E_now] + [r["lo95_m"] for r in rows], [E_now] + [r["hi95_m"] for r in rows],
                        color="#1b3a5b", alpha=0.10, label="Пояс 95% (временен)")
        f3 = sorted(glob.glob(os.path.join(RES, "**", "prognoza_kozloduy - %s - *.xlsx" % d_now.strftime("%d.%m.%Y")), recursive=True))
        if f3:
            from openpyxl import load_workbook
            ws = load_workbook(f3[-1], read_only=True)["Прогноза"]
            lines = [str(r[0]) for r in ws.iter_rows(values_only=True) if r and r[0]]
            s = next((i for i, l in enumerate(lines) if "14-ДНЕВНА ПРОГНОЗА" in l), None)
            if s is not None:
                pts = [(dt.date.fromisoformat(m.group(1)), float(m.group(2))) for l in lines[s + 1:s + 17]
                       for m in [re.match(r"^\s*(\d{4}-\d{2}-\d{2})\s+\d+\s+(-?\d+\.\d+)", l)] if m]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#d1701a", lw=2.0, ls="--", marker="s", ms=4,
                            label="DanubeM_3 (днес)")
        if H_off and src.get(1) == "бюлетин":
            ax.axvline(d_now + dt.timedelta(days=H_off), color="#777", ls=":", lw=1.2, label="Край на бюлетина")
        ax.set_title("Прогноза за котата на Дунав при Козлодуй - DanubeM_4 (разработка) срещу DanubeM_3\n"
                     "Режим: %s. Пояс и тегло на оттока - временни до проверката с reforecast." % regime, fontsize=10)
        ax.set_ylabel("Кота, m (Балтийска скала)")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="upper left", framealpha=0.4)
        os.makedirs(RES, exist_ok=True)
        png = os.path.join(RES, "prognoza4_kozloduy - %s.png" % dt.datetime.now().strftime("%d.%m.%Y - %H∶%M∶%S"))
        fig.savefig(png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(" Графика: %s" % png)
    except Exception as e:
        print(" [Графика] неуспешна: %s" % str(e)[:150])

    # --- проверка: прогнозираното отпреди 7 и 14 дни срещу реалното ---
    for hh in (7, 14):
        try:
            pc = make_check_figure4(d_now, hh, kz, hist)
            if pc:
                print(" Проверка %d дни: %s" % (hh, pc))
        except Exception as e:
            print(" [Проверка %d дни] неуспешна: %s" % (hh, str(e)[:150]))


# =============================================================================
# ПРОВЕРКА: ПРОГНОЗАТА ОТПРЕДИ 7 / 14 ДНИ СРЕЩУ РЕАЛНОСТТА (M4 и M3 на една графика)
# =============================================================================
def _m4_archived(target, horizon, max_back=7):
    """Прогнозата на M4, издадена на target (или най-близкия по-ранен ден до max_back).
    Връща (дата на издаване, [(дата, кота, долна, горна)]) или (None, None)."""
    if not os.path.exists(M4_LOG):
        return None, None
    lg = pd.read_csv(M4_LOG)
    for back in range(0, max_back + 1):
        iss = (target - dt.timedelta(days=back)).isoformat()
        sub = lg[(lg["issue"].astype(str) == iss) & (lg["h"] <= horizon)].sort_values("h")
        if len(sub):
            return (dt.date.fromisoformat(iss),
                    [(dt.date.fromisoformat(str(r.date)), r.level_m, r.lo95_m, r.hi95_m) for r in sub.itertuples()])
    return None, None


def hindcast_m4(issue, horizon, kz, hist):
    """ВЪЗСТАНОВЯВАНЕ: какво би дал M4 на минала дата `issue` само с данните, налични тогава -
    котата и тренда от кеша на M3 до тази дата и прогнозния отток, издаден същия ден
    (колони phys_q0..14 в дневника на M3). Бюлетинът за минали дати не е архивиран, затова
    възстановяването е по режима без бюлетин. Връща [(дата, кота, долна, горна)] или None."""
    lc = {k: v for k, v in m3.read_live_cache().items() if k <= issue.isoformat()}
    r0 = lc.get(issue.isoformat())
    if kz is None or not r0 or r0.get("koz") != r0.get("koz"):
        return None
    E0 = kz + r0["koz"] / 100.0
    Q = {}
    try:
        fl = pd.read_csv(m3.FORECAST_LOG)
        row = fl[fl["date"].astype(str) == issue.isoformat()]
        if len(row):
            row = row.iloc[-1]
            for h in range(0, H + 1):
                v = row.get("phys_q%d" % h)
                if v == v and v is not None:
                    Q[issue + dt.timedelta(days=h)] = float(v)
    except Exception:
        Q = {}
    nsv = {}
    if os.path.exists(M4_LIVE):
        ml = pd.read_csv(M4_LIVE)
        nsv = {str(r["date"]): r.get("Ново село") for _, r in ml.iterrows() if str(r["date"]) <= issue.isoformat()}
    delta, src, H_off, _t = forecast_core(issue, E0, kz, lc, None, {}, Q, hist, nsv)
    out = []
    for h in range(1, horizon + 1):
        lvl = E0 + delta[h] / 100.0
        s = SIG_CM[h] / 100.0
        out.append((issue + dt.timedelta(days=h), lvl, lvl - 1.96 * s, lvl + 1.96 * s))
    return out


def _stats(name, rows, real):
    pairs = [(f, real[d], lo, hi) for d, f, lo, hi in rows if d in real]
    if not pairs:
        return "%s: още няма реални отчети за прогнозните дни." % name
    e = [(f - r) * 100 for f, r, lo, hi in pairs]
    hit = sum(1 for f, r, lo, hi in pairs if lo <= r <= hi)
    return ("%s: дни %d от %d | средна грешка %+.1f см | средна абсолютна %.1f см | най-голямо %+.1f см | в 95%% пояс %d от %d"
            % (name, len(pairs), len(rows), sum(e) / len(e), sum(abs(x) for x in e) / len(e), max(e, key=abs), hit, len(pairs)))


def make_check_figure4(d_now, horizon, kz, hist=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.dates as mdates
    target = d_now - dt.timedelta(days=horizon)
    i4, r4 = _m4_archived(target, horizon)
    rec = False
    if not r4 and hist is not None:
        p3_, i3_ = m3._find_archived_xlsx(target)
        cand = i3_ if i3_ is not None else target
        r4 = hindcast_m4(cand, horizon, kz, hist)
        if r4:
            i4, rec = cand, True
    p3, i3 = m3._find_archived_xlsx(target)
    r3 = m3._parse_archived_forecast(p3, horizon) if p3 else None
    if not r4 and not r3:
        print(" [Проверка %d дни] Няма архивна прогноза нито от M4, нито от M3 за %s." % (horizon, target.strftime("%d.%m.%Y")))
        return None
    real = m3._real_levels(kz)
    issued = min(x for x in (i4, i3) if x is not None)
    last = max(rr[-1][0] for rr in (r4, r3) if rr)
    days = [issued + dt.timedelta(days=k) for k in range((last - issued).days + 1)]
    rE = [real.get(d, float("nan")) for d in days]

    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
    lines = []
    if r4:
        lab = ("M4 ВЪЗСТАНОВЕНА към %s (без бюлетин - не е архивиран)" if rec else "M4, издадена на %s") % i4.strftime("%d.%m.%Y")
        ax.plot([x[0] for x in r4], [x[1] for x in r4], color="#1b3a5b", lw=2.6, marker="o", ms=5,
                ls=(":" if rec else "-"), label=lab)
        ax.fill_between([x[0] for x in r4], [x[2] for x in r4], [x[3] for x in r4], color="#1b3a5b", alpha=0.10,
                        label="Пояс 95% M4 (временен)")
        lines.append(_stats("M4 възстановена (без бюлетин)" if rec else "M4", r4, real))
    else:
        lines.append("M4: няма архивна прогноза от %s (архивът на M4 започва от 17.11.2026)." % target.strftime("%d.%m.%Y"))
    if r3:
        ax.plot([x[0] for x in r3], [x[1] for x in r3], color="#d1701a", lw=2.0, ls="--", marker="s", ms=4,
                label="M3, издадена на %s" % i3.strftime("%d.%m.%Y"))
        lines.append(_stats("M3", r3, real))
    if any(v == v for v in rE):
        ax.plot(days, rE, color="#2e7d32", lw=2.6, marker="D", ms=5, label="Реална кота Козлодуй")
    ax.axvline(issued, color="#555", ls=":", lw=1.2)
    note = ""
    if (i4 and i4 != target) or (i3 and i3 != target):
        note = "\nЗа %s няма архив - използвана е най-близката по-ранна прогноза." % target.strftime("%d.%m.%Y")
    ax.set_title("Проверка на %d-дневната прогноза за кота Козлодуй: прогнозирано срещу реално%s" % (horizon, note), fontsize=10)
    ax.set_ylabel("Кота, m (Балтийска скала)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", framealpha=0.4)
    for k, t in enumerate(lines):
        fig.text(0.5, 0.045 - 0.03 * k, t, ha="center", fontsize=8.5, color="#16324f")
    fig.subplots_adjust(bottom=0.12 + 0.02 * len(lines))
    png = os.path.join(RES, "proverka4_kozloduy_%ddni - %s.png" % (horizon, dt.datetime.now().strftime("%d.%m.%Y - %H\u2236%M\u2236%S")))
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    for t in lines:
        print(" [Проверка %d дни] %s" % (horizon, t))
    return png


if __name__ == "__main__":
    main()
