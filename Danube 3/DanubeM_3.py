# -*- coding: utf-8 -*-
"""
Реконструкция на нивото на река Дунав при кота Козлодуй (km 703.90)
с 7-дневна и 14-дневна прогноза.

Версия 2 (DanubeM_2):
  - Автоматично сваляне на реалните данни:
      * живи нива от ИАППД (табло https://appd-bg.org/hidrology): реален
        автоматичен водомер на Козлодуй + Лом/Оряхово/Ново село;
      * живи нива/дебити от RHMZ Сърбия (Бездан, Нови Сад) - информативно.
  - Подобрен прогнозен модел: климатология (хармоничен анализ + тренд) плюс
    многомерна ридж-регресия върху прираста, която използва изпреварващата
    информация Лом->Оряхово (и Ново село, ако архивът ѝ присъства в папката).
  - Честен доверителен интервал: σ за всеки хоризонт се взима директно от
    бектеста (реалната извадкова грешка), без изкуствено свиване.

ВАЖНО: цялото оформление на графиките и на терминалния изход е запазено
дословно от оригинала. Променена е само математиката и източниците на данни.
"""

import os
import re
import sys
import glob
import datetime as dt
import numpy as np
import pandas as pd
import matplotlib
import datetime
import time
import shutil
from pathlib import Path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MultipleLocator
import pdfplumber

# =============================================================================
# ПЪТИЩА - единственото място за редактиране на папки и файлове.
# Всички останали части на скрипта ползват само имената от този блок.
# =============================================================================
# Основна папка на проекта. Сега е папката, в която стои самият скрипт.
# При нужда се заменя с абсолютен път, например "/Users/име/Documents/Danube 3".
BASE = os.path.dirname(os.path.abspath(__file__))
# Първият аргумент, който НЕ е флаг (--...), е папката с данните. Така флаговете
# --info / --no-info не се бъркат с пътя.
_pos_args = [a for a in sys.argv[1:] if not a.startswith("-")]
# Папка с PDF архивите на ИАППД (Лом, Оряхово, Ново село).
DATA_DIR = _pos_args[0] if _pos_args else BASE
# Обща папка за всички резултати.
OUT_DIR = os.path.join(BASE, "output")
# Тук се записват графиките (PNG) и таблицата (Excel) за всеки пуск.
RES_ARCHIVE_DIR = os.path.join(OUT_DIR, "ResArchive")
# Системен архив: кешове и дневникът за самообучение.
SYS_ARCH_DIR = os.path.join(OUT_DIR, "SysArchCashe")
# Суровите GloFAS архиви (grib .bin + .idx).
GLOFAS_ARCH_DIR = os.path.join(OUT_DIR, "GloFAS_Arch")
# Файлове в системния архив.
GLOFAS_CACHE = os.path.join(SYS_ARCH_DIR, "glofas_discharge_cache.csv")
LIVE_CACHE = os.path.join(SYS_ARCH_DIR, "live_anchor_cache.csv")
METEO_CACHE = os.path.join(SYS_ARCH_DIR, "meteo_precip_cache.csv")
FORECAST_LOG = os.path.join(SYS_ARCH_DIR, "forecast_log.csv")
# Папка, която пренарежда rearrange_files_and_dir по година и месец.
FROM_PATH = RES_ARCHIVE_DIR
# =============================================================================

try:
    import requests
    from bs4 import BeautifulSoup

    _NET_OK = True
except Exception:
    _NET_OK = False

KM_KOZLODUY = 703.90
N_HARM = 3
BACKTEST_DAYS = 240
Z95 = 1.96
# --- Ниво 1 самообучение: онлайн корекция на систематичното отклонение + жив пояс ---
LEARN_ENABLE = True   # включва обучението от собствения дневник на модела
LEARN_MIN_N = 5       # мин. съвпаднали дни за даден хоризонт, за да се приложи корекция
LEARN_K = 12          # свиване: тегло = n/(n+LEARN_K); при n=12 теглото е 0.5
LEARN_MAX_CM = 25.0   # таван на корекцията по хоризонт (см) - за стабилност при лош период
# --- Дълъг хоризонт: след ден LONG_BLEND_FROM се държи нивото на коригирания ден LONG_BLEND_FROM ---
# и се добавя само LONG_BLEND_LAMBDA дял от коригираната моделна промяна след него. Избрано от
# eval_forecast.py върху 46 дни от дневника: средна грешка дни 7-14 се сваля от 20.6 на 16.1 см
# (без корекцията от дневника е 26.4, прогнозата 'без промяна' е 20.3). Върху малка извадка.
LONG_BLEND_FROM = 6
LONG_BLEND_LAMBDA = 0.25
# --- Калибриране на пояса: в СПОКОЕН режим от ден 2 σ е емпиричната RMSE на публикуваната прогноза ---
# по хоризонт (cm), измерена от eval_forecast.py върху 46 дни от дневника (свиване 0.25), с
# предпазен множител CAL_SIG_MARGIN. Един общ коефициент не върши работа: за дни 6-8 пояс с
# 0.6 от старата σ покриваше само 83-86% вместо 95%. Да се замени с изчисление от pub_c*,
# когато се натрупат поне 10 дни.
CAL_SIG_CM = {2: 3.9, 3: 5.8, 4: 7.7, 5: 9.8, 6: 12.1, 7: 13.4, 8: 14.7, 9: 16.1,
              10: 17.5, 11: 19.7, 12: 21.3, 13: 23.1, 14: 25.5}
CAL_SIG_MARGIN = 1.15
# --- Гладкост на прогнозата по хоризонт (без изкуствени отвеси) ---
WAVE_DECAY = 0.6   # заглъхване на вълновия принос след края на наличния горен отток (на ден)
STEP_Z = 2.5       # таван на дневния моделен прираст = STEP_Z × σ на еднодневния хоризонт
# --- Застой: доверие към GloFAS/вълната срещу реалния наблюдаван моментум ---
EXO_DISAGREE = 0.15  # в застой, при обратен знак спрямо моментума, външният сигнал -> 15% доверие
REV_DISAGREE = 0.15  # доверие към връщането към нормата, когато тегли обратно на реалната посока
MOM_SMOOTH_DAYS = 3  # брой дни за изглаждане на знаковия моментум (посока за далечния хоризонт)
MOM_SCALE = 0.02     # мащаб (m/ден) за плавния портал: над него несъгласието тежи напълно
MOM_DECAY = 0.7      # заглъхване на наблюдавания моментум по хоризонт (следван при маловодие)
RIDGE_LAMBDA = 3.0  # начална стойност; ако CV_RIDGE=True се пре-избира от бектеста

# --- Параметри на подобренията (версия 3+) ---
CV_RIDGE = True  # кросвалидация на ридж-параметъра λ
RIDGE_GRID = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]  # горна граница: над нея λ убива екзогенните двигатели
VOL_CALM = 0.03  # праг (m) за "спокоен" режим (застой/маловодие)
# Поправка 07.12.2026 (одобрена): режимът се определя по водомера Козлодуй и бюлетина, като в M5.
REG_D1_CM = 7.0   # движение, ако промяната за 1 ден е поне толкова (80-и процентил на водомера)
REG_D3_CM = 15.0  # движение, ако промяната за 3 дни е поне толкова (67-и процентил на водомера)
SOFT_ANCHOR_LO, SOFT_ANCHOR_HI = 3.0, 6.0  # мек филтър: между тези отклонения (m) поясът се разширява
SOFT_ANCHOR_INFLATE = 1.6  # коефициент за разширяване на пояса при съмнителна котва
MIN_ANCHOR_DAYS = 15  # мин. съвпадащи дни за калибровка на нулата на Козлодуй
ANCHOR_MAX_SD = 0.10  # макс. разброс (m) на калибровката, за да я приемем
METEO_ENABLE = True  # изпреварващ валеж над водосбора (Open-Meteo, без ключ)
METEO_POINTS = [(43.79, 23.79), (44.05, 22.55), (44.62, 22.62)]  # Козлодуй + горен водосбор
METEO_LAGS = [2, 4, 7]  # прозорци (дни) за натрупан предходен валеж

# Изпреварващи станции нагоре по течението (km), които - ако архивът им е в
# папката - се включват автоматично като регресори с преднина.
UPSTREAM_STATIONS = {
    "Ново село": 834.00,
    "Видин": 790.00,
}

# ---------------------------------------------------------------------------
# РЪЧЕН ФОЛБЕК за днешните нива (в см), ако автоматичното сваляне пропадне.
# Оставете None, за да работи авто-режимът. Попълнете само при нужда.
LIVE_OVERRIDE = {
    "Козлодуй": None,
    "Лом": None,
    "Оряхово": None,
    "Ново село": None,
}
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# GloFAS (Copernicus / EWDS) - цялото поречие на Дунав като изпреварващ сигнал.
# Изисква безплатен акаунт на https://ewds.climate.copernicus.eu и ключ в
# ~/.cdsapirc, както и пакетите: cdsapi, xarray, netcdf4 (или cfgrib за grib2).
GLOFAS_ENABLE = True
KOZLODUY_LAT, KOZLODUY_LON = 43.79, 23.79  # река Дунав при Козлодуй

# ПРОСЛЕДЯВАНЕ НА ВЪЛНАТА. Точки по главното трасе на Дунав НАГОРЕ по течението.
# За всяка се тегли историческият GloFAS отток, намира се реалното време на
# добягване (лаг в дни) до Козлодуй от самите данни, и лагнатата серия влиза
# като ИЗПРЕВАРВАЩ регресор. Така моделът "вижда" вълната, преди тя да дойде.
# (име, lat, lon, приблизителен km по реката)
GLOFAS_POINTS = [
    ("Kozloduy", 43.79, 23.79, 704),  # тук (синхронен отток)
    ("Djerdap", 44.67, 22.53, 943),  # Железни врата (Ђердап) - Сърбия/Румъния
    ("Novisad", 45.25, 19.85, 1255),  # Нови Сад - Сърбия
    ("Budapest", 47.44, 19.05, 1647),  # Будапеща - Унгария
    ("Wien", 48.16, 16.60, 1929),  # Виена - Австрия
]
GLOFAS_WAVE_ENABLE = True  # проследяване на вълната от горните точки
GLOFAS_GAPFILL = True  # дните след края на архива (и бъдещето) се допълват от Open-Meteo Flood API
GLOFAS_MAX_LAG = 12  # макс. търсено време на добягване (дни) до Козлодуй
GLOFAS_MIN_ABSCORR = 0.15  # минимална |корелация|, за да се приеме горна точка
# ---------------------------------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
# Системен архив/кеш: логовете и кешовете живеят тук, за да не претрупват output.
os.makedirs(SYS_ARCH_DIR, exist_ok=True)
# Суровите GloFAS архиви (grib .bin + .idx) отиват в отделна подпапка, за да не
# претрупват output. Свалят се тук при първо пускане и после се четат от кеша.
os.makedirs(GLOFAS_ARCH_DIR, exist_ok=True)
# Дневен кеш на живата котва (за реална 24ч инерция при следващ пуск).
# Кеш на дневния валеж над водосбора (Open-Meteo Archive).
# Дневник за самопроверка на прогнозата Ден 1 срещу реалния водомер на Козлодуй.

# Километри на станциите - за да не се сбърка колоната "km" с колоната "ниво"
# при четене на живото табло (км е положително число 600..850).
STATION_KM = {"козлодуй": 704, "ново село": 834, "лом": 743, "оряхово": 678}

# Архиви на ИАППД (Лом, Оряхово, Ново село). Скриптът ги сваля автоматично в
# папката с данните, ако липсват (при наличен интернет) - пълна автономност.
_APPD = "https://appd-bg.org/documents/enchev/"
ARCHIVE_URLS = [
    _APPD + "01_Apr_2026_09_38_10_Лом_2025_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_38_24_Лом_2024_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_38_44_Лом_2023_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_38_51_Лом_2022_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_38_59_Лом_2021_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_39_04_Лом_2020_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_14_34_25_Оряхово_2024_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_14_34_31_Оряхово_2023_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_14_34_37_Оряхово_2022_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_14_34_44_Оряхово_2021_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_14_34_49_Оряхово_2020_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_37_21_Ново_Село_2025_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_37_29_Ново_Село_2024_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_37_37_Ново_Село_2023_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_37_42_Ново_Село_2022_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_37_49_Ново_Село_2021_инфо_БГ.pdf",
    _APPD + "01_Apr_2026_09_37_55_Ново_Село_2020_инфо_БГ.pdf",
]


def read_pdf_text(path):
    parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            parts.append(page.extract_text() or "")
    return "\n".join(parts)


def parse_station_pdf(path):
    text = read_pdf_text(path)
    flat = re.sub(r"[ \t]+", " ", text)
    flat = re.sub(r"\s*\n\s*", " ", flat)
    first = re.search(r"\d{2}\.\d{2}\.\d{4}", flat)
    head_part = flat[:first.start()] if first else flat
    head_clean = re.sub(r"(?<=\d)\s+(?=[\d.])", "", head_part)
    head_clean = re.sub(r"(?<=\.)\s+(?=\d)", "", head_clean)
    m = re.search(r"km\s+(\d+\.\d+).{0,80}?кота\s+на\s+нулата\s*[-–—]?\s*(\d+\.\d+)\s*m", head_clean, re.I | re.S)
    if not m:
        raise ValueError("Няма km в %s" % os.path.basename(path))
    km, kota0 = float(m.group(1)), float(m.group(2))
    series = {}
    for rm in re.finditer(r"(\d{2}\.\d{2}\.\d{4})\s+(-?\d+)", flat):
        try:
            d = dt.datetime.strptime(rm.group(1), "%d.%m.%Y").date()
            series[d] = int(rm.group(2))
        except ValueError:
            continue
    return km, kota0, series


def _norm(s):
    """Нормализира име: маха разлики между интервал и долна черта, малки букви."""
    return s.lower().replace("_", " ").replace("  ", " ").strip()


def load_station(station):
    key = _norm(station)
    files = sorted(set([f for f in glob.glob(os.path.join(DATA_DIR, "**", "*.pdf"), recursive=True)
                        if key in _norm(os.path.basename(f))]))
    if not files:
        raise FileNotFoundError(f"Липсват PDF файлове за {station}")
    km_vals, kota_vals, merged = [], [], {}
    for f in files:
        km, kota0, ser = parse_station_pdf(f)
        km_vals.append(km)
        kota_vals.append(kota0)
        merged.update(ser)

    if merged:
        min_year = min(d.year for d in merged.keys())
        max_year = max(d.year for d in merged.keys())
        years_span = max_year - min_year + 1
        print("- Успешно са прочетени архивите за %d години назад - локация %s (%d..%d)." %
              (years_span, station, min_year, max_year))
    else:
        print("Няма налични данни за локация %s." % station)

    return float(np.median(km_vals)), float(np.median(kota_vals)), merged


def try_load_station(station):
    """Опитва да зареди станция; връща None ако липсва (без грешка)."""
    try:
        return load_station(station)
    except FileNotFoundError:
        return None


def design_matrix(dates, t0):
    # Чисто СЕЗОННА климатология: средно ниво плюс N_HARM хармоника.
    # БЕЗ линеен тренд - той се екстраполираше десетки месеци напред и надуваше
    # аномалията изкуствено (доказано: +18.5 см/година фалшива основа). Всяко
    # реално текущо отклонение се поема от персистентността, не от тренда.
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    cols = [np.ones_like(doy)]
    for k in range(1, N_HARM + 1):
        cols.append(np.sin(2 * np.pi * k * doy / 365.25))
        cols.append(np.cos(2 * np.pi * k * doy / 365.25))
    return np.column_stack(cols)


def fit_climatology(dates, values, t0):
    X = design_matrix(dates, t0)
    beta, *_ = np.linalg.lstsq(X, values, rcond=None)
    return beta


def clim_predict(dates, beta, t0):
    return design_matrix(dates, t0) @ beta


# ===========================================================================
# АВТОМАТИЧНО СВАЛЯНЕ НА ЖИВИ ДАННИ
# ===========================================================================
_HDRS = {"User-Agent": "Mozilla/5.0 (DanubeM_2 hydrological client)"}


def _http_text(url, timeout=25):
    r = requests.get(url, headers=_HDRS, timeout=timeout)
    r.raise_for_status()
    r.encoding = r.apparent_encoding or "utf-8"
    return r.text


def download_archives(data_dir):
    """
    Сваля липсващите PDF архиви (Ново село) от ИАППД в папката с данните.
    Работи при наличен интернет. Не чупи нищо при неуспех - само пропуска.
    """
    if not _NET_OK:
        return
    for url in ARCHIVE_URLS:
        fn = os.path.join(data_dir, url.rsplit("/", 1)[-1])
        if os.path.exists(fn):
            continue
        try:
            safe = requests.utils.requote_uri(url)
            r = requests.get(safe, headers=_HDRS, timeout=90)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                with open(fn, "wb") as f:
                    f.write(r.content)
        except Exception:
            # тихо пропускане - обобщената линия се печата от load_station
            pass


def read_live_cache():
    """
    Връща {date_str: {'anom','La','Oa','E','koz'}}. Полетата 'E' (реконструирана
    кота, m) и 'koz' (реален водомер Козлодуй, см) може да липсват в стари записи
    (тогава са NaN) - те служат за калибровка на нулата на Козлодуй.
    """
    out = {}
    if os.path.exists(LIVE_CACHE):
        try:
            df = pd.read_csv(LIVE_CACHE)
            for _, r in df.iterrows():
                rec = {"anom": float(r["anom"]), "La": float(r["La"]), "Oa": float(r["Oa"]),
                       "E": float(r["E"]) if "E" in df.columns and pd.notna(r.get("E")) else float("nan"),
                       "koz": float(r["koz"]) if "koz" in df.columns and pd.notna(r.get("koz")) else float("nan")}
                out[str(r["date"])] = rec
        except Exception:
            pass
    return out


def write_live_cache(cache):
    try:
        rows = []
        for k, v in sorted(cache.items()):
            rows.append({"date": k, "anom": v.get("anom"), "La": v.get("La"),
                         "Oa": v.get("Oa"), "E": v.get("E"), "koz": v.get("koz")})
        pd.DataFrame(rows).to_csv(LIVE_CACHE, index=False)
    except Exception:
        pass


def fetch_iappd_live():
    """
    Сваля таблото на ИАППД и връща dict {станция: {'level': см, 'd24': см}}.
    Използва текстов слой + търсене по име на станция, устойчиво на разметка.
    Връща None при неуспех.
    """
    if not _NET_OK:
        return None
    try:
        html = _http_text("https://appd-bg.org/hidrology")
        soup = BeautifulSoup(html, "html.parser")
        out = {}
        # Обхождаме редовете на таблиците; всеки ред съдържа име на станция и числа.
        for tr in soup.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            if not cells:
                continue
            rowname = _norm(cells[0])
            for st in ["Козлодуй", "Ново село", "Лом", "Оряхово"]:
                if _norm(st) == rowname or _norm(st) in rowname:
                    # Нивото (см) е ЦЯЛО число в разумен диапазон. Пропускаме числа
                    # с десетична точка (температура 25.5), дебита (>900 m3/s) и
                    # КИЛОМЕТЪРА на станцията, за да не сбъркаме колоната.
                    km_val = STATION_KM.get(_norm(st))
                    ints = []
                    for c in cells[1:]:
                        for tok in re.findall(r"-?\d+(?:[.,]\d+)?", c.replace(" ", "")):
                            if ("." in tok) or ("," in tok):
                                continue  # температура / десетичен километър
                            v = int(tok)
                            if km_val is not None and abs(v - km_val) <= 2:
                                continue  # това е километърът, не нивото
                            ints.append(v)
                    # нивото е първото цяло в [-900,900]; 24ч промяната е следващото
                    # малко цяло (<=100 см), а дебитът (стотици/хиляди) се прескача.
                    lvl, d24 = None, None
                    for v in ints:
                        if lvl is None and -900 <= v <= 900:
                            lvl = v
                        elif lvl is not None and abs(v) <= 100:
                            d24 = v
                            break
                    if lvl is not None and st not in out:
                        out[st] = {"level": lvl, "d24": d24}
        return out or None
    except Exception:
        return None


_APPD_FC_STATIONS = ["ново село", "лом", "оряхово", "никопол", "свищов", "русе", "силистра", "козлодуй"]


def fetch_appd_forecast(station):
    """
    Официалната ПРОГНОЗА на ИАППД за дадена станция (воден стоеж, см) от
    https://appd-bg.org/forecasts. Връща {date: прогноза_см} или {}. Устойчива.

    Структурата на страницата е ТРАНСПОНИРАНА - за всяка станция има ред "ден" с
    датите и ред "прогноза" със стойностите (плюс "max"/"min"). Затова изолираме
    сегмента на станцията, четем реда с датите и реда "прогноза", и ги сдвояваме.
    """
    if not _NET_OK:
        return {}
    try:
        html = _http_text("https://appd-bg.org/forecasts")
        text = BeautifulSoup(html, "html.parser").get_text("\n", strip=True)
        low = text.lower()
        key = _norm(station)
        start = low.find(key)
        if start < 0:
            return {}
        end = len(text)
        for nm in _APPD_FC_STATIONS:
            if nm == key:
                continue
            p = low.find(nm, start + len(key))
            if p >= 0:
                end = min(end, p)
        seg = text[start:end]
        # Датите (DD.MM) присъстват само в реда "ден"; max/прогноза/min са голи числа.
        dates = re.findall(r"(\d{2})\.(\d{2})", seg)
        # Прогнозните стойности са числата между думата "прогноза" и думата "min".
        mfc = re.search(r"(?is)прогноза(.*?)(?:\bmin\b|$)", seg)
        vals = re.findall(r"-?\d+", mfc.group(1)) if mfc else []
        # Бюлетинът дава само ден и месец. Годината се избира така, че датата да е
        # най-близо до днес. Иначе в края на декември януарските дати ставаха минали.
        today = dt.date.today()
        out = {}
        for (dd, mm), v in zip(dates, vals):
            cands = []
            for yr in (today.year - 1, today.year, today.year + 1):
                try:
                    cands.append(dt.date(yr, int(mm), int(dd)))
                except ValueError:
                    pass
            if cands:
                out[min(cands, key=lambda d: abs((d - today).days))] = int(v)
        return out
    except Exception:
        return {}


def fetch_rhmz_live():
    """
    Сваля станцията на RHMZ (Бездан, Нови Сад) - информативно.
    Връща dict {станция: {'level': см, 'q': m3/s}} или None.
    """
    if not _NET_OK:
        return None
    try:
        html = _http_text("https://www.hidmet.gov.rs/latin/osmotreni/stanje_voda.php")
        soup = BeautifulSoup(html, "html.parser")
        txt = soup.get_text(" ", strip=True)
        out = {}
        for st in ["Bezdan", "Novi Sad"]:
            m = re.search(re.escape(st) + r"\s+(-?\d{1,4})", txt)
            if m:
                out[st] = {"level": int(m.group(1))}
        return out or None
    except Exception:
        return None


# ===========================================================================
# GloFAS - сваляне на дневен отток (m3/s) за речната клетка при Козлодуй
# ===========================================================================
def _glofas_load_cache(path=None):
    path = path or GLOFAS_CACHE
    out = {}
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            for _, r in df.iterrows():
                out[dt.datetime.strptime(str(r["date"]), "%Y-%m-%d").date()] = float(r["Q"])
        except Exception:
            pass
    return out


def _glofas_save_cache(series, path=None):
    path = path or GLOFAS_CACHE
    try:
        df = pd.DataFrame({"date": [d.isoformat() for d in sorted(series)],
                           "Q": [series[d] for d in sorted(series)]})
        df.to_csv(path, index=False)
    except Exception:
        pass


_grib_log_silenced = [False]


def _silence_grib_logs():
    """
    Заглушава техническото предупреждение на cfgrib "Ignoring index file ...
    older than GRIB file" (изписваше се в червено и приличаше на грешка, макар
    да е нормално - индексът просто се пресъздава). Замества го с един спокоен ред.
    НЕ трие никакви файлове.
    """
    if _grib_log_silenced[0]:
        return
    import logging as _lg

    class _GribIdxFilter(_lg.Filter):
        _shown = False

        def filter(self, record):
            msg = record.getMessage()
            if "Ignoring index file" in msg or "older than GRIB" in msg:
                if not _GribIdxFilter._shown:
                    print(" [GloFAS] Индексът на архивните файлове се обновява (нормално при ново сваляне).")
                    _GribIdxFilter._shown = True
                return False
            return True

    flt = _GribIdxFilter()
    for _ln in ("cfgrib", "cfgrib.messages", "cfgrib.dataset", "eccodes", "gribapi"):
        lg = _lg.getLogger(_ln)
        lg.addFilter(flt)
        if lg.level < _lg.ERROR and lg.level != _lg.NOTSET:
            pass
    _grib_log_silenced[0] = True


def _glofas_pick_series(path):
    """Отваря grib/netcdf файл и връща {date: Q} за речната клетка (макс среден отток)."""
    _silence_grib_logs()
    import xarray as xr
    out = {}
    try:
        if path.endswith(".grib"):
            ds = xr.open_dataset(path, engine="cfgrib")
        else:
            ds = xr.open_dataset(path)
    except Exception:
        try:
            ds = xr.open_dataset(path, engine="cfgrib")
        except Exception:
            return out
    try:
        var = next((v for v in ds.data_vars if "dis" in v.lower()), None) or list(ds.data_vars)[0]
        da = ds[var]
        latn = next((d for d in da.dims if str(d).lower() in ("latitude", "lat")), None)
        lonn = next((d for d in da.dims if str(d).lower() in ("longitude", "lon")), None)
        tdim = next((d for d in da.dims if d not in (latn, lonn)), None)
        if latn and lonn and tdim:
            meanmap = da.mean(dim=tdim)
            stacked = meanmap.stack(cell=(latn, lonn))
            best = int(stacked.argmax(dim="cell").item())
            lat_best = float(stacked[latn].values[best])
            lon_best = float(stacked[lonn].values[best])
            ser = da.sel({latn: lat_best, lonn: lon_best}, method="nearest")
            if "valid_time" in ser.coords:
                times = np.atleast_1d(ser["valid_time"].values)
            else:
                times = np.atleast_1d(da[tdim].values)
            vals = np.atleast_1d(ser.values)
            for ts, val in zip(times, vals):
                try:
                    out[pd.Timestamp(ts).date()] = float(val)
                except Exception:
                    continue
    finally:
        ds.close()
    return out


def _glofas_fetch_cds(cal_years, lat=None, lon=None, cache_path=None, point_tag="Kozloduy",
                      refresh_days=10):
    """
    Сваля дневен отток за нужните години (consolidated) + текущата година
    (intermediate) за РЕЧНАТА КЛЕТКА при (lat, lon) и връща {date: Q_m3s}.
    Кешира отделно за всяка точка (cache_path). При липса на cdsapi/ключ/интернет
    връща наличния кеш (или празно).

    Текущата година се дотегля САМО ако кешът ѝ изостава с повече от refresh_days
    дни. Така повторните пускания в рамките на няколко дни НЕ теглят пак нищо -
    четат директно от кеша (край на "Свалям отток" при всяко пускане).
    """
    if not GLOFAS_ENABLE:
        return {}
    lat = KOZLODUY_LAT if lat is None else lat
    lon = KOZLODUY_LON if lon is None else lon
    cache = _glofas_load_cache(cache_path)
    try:
        import cdsapi  # noqa
        import xarray  # noqa
        import cfgrib  # noqa  (нужен за четене на grib2)
    except Exception:
        if point_tag.lower() == "kozloduy":
            print(" [GloFAS] Липсват пакети (cdsapi/xarray/cfgrib) - продължавам от кеша.")
        return cache

    have_years = set(d.year for d in cache)
    cur_year = dt.date.today().year
    cur_max = max((d for d in cache if d.year == cur_year), default=None)
    # Заявката стига само до края на предходния месец (виж max_month по-долу), затова кешът
    # е актуален, щом вече покрива този последен поискан ден. Сравнението с днешната дата
    # (refresh_days) би го обявявало за остарял при всяко пускане след 10-о число.
    _last_req = dt.date.today().replace(day=1) - dt.timedelta(days=1)
    # Copernicus публикува с няколко дни закъснение (напр. на 01.12 данните стигат до 29.11).
    # Затова кешът се смята за актуален, ако стига до GLOFAS_FRESH_TOL_DAYS дни преди
    # последния поискан ден. Иначе M3 би теглил наново при всяко пускане.
    cur_fresh = cur_max is not None and cur_max >= _last_req - dt.timedelta(days=GLOFAS_FRESH_TOL_DAYS)
    # Липсващи стари години + предходната, ако липсва. Текущата - само ако е остаряла.
    todo = [y for y in cal_years if y not in have_years]
    if cur_year in cal_years and not cur_fresh and cur_year not in todo:
        todo.append(cur_year)
    if not todo:
        return cache

    try:
        c = cdsapi.Client(quiet=True, progress=False, retry_max=5, sleep_max=20)
    except Exception as e:
        if point_tag.lower() == "kozloduy":
            print(" [GloFAS] Няма конфигуриран ключ (~/.cdsapirc): %s. Ползвам кеша." % e)
        return cache
    _shown_full = [False]
    _abort = [False]  # твърд отказ от сървъра на Copernicus -> спираме и падаме на кеша

    import calendar

    LAT, LON = lat, lon
    # Формат на area от EWDS формата: [North, West, South, East].
    # Стеснено квадратче около руслото - връща само една-две клетки от мрежата.
    AREA = [round(LAT + 0.05, 2), round(LON - 0.05, 2), round(LAT - 0.05, 2), round(LON + 0.05, 2)]

    def _req(pt, years, months, days):
        # ТОЧНИТЕ имена на ключовете от "Show API request" на EWDS формата.
        return {
            "system_version": ["version_4_0"],
            "hydrological_model": ["lisflood"],
            "product_type": [pt],
            "timespan": ["time_mean"],
            "variable": ["average_river_discharge_in_the_last_24_hours"],
            "year": years,
            "month": months,
            "day": days,
            "data_format": "grib2",
            "download_format": "unarchived",
            "area": AREA,
        }

    def _read_any(path):
        # Ако сваленото е zip (при няколко файла), разархивирай grib-овете.
        try:
            with open(path, "rb") as f:
                head = f.read(4)
        except Exception:
            return {}
        if head[:2] == b"PK":
            import zipfile
            out = {}
            try:
                with zipfile.ZipFile(path) as z:
                    for nm in z.namelist():
                        if nm.lower().endswith((".grib", ".grb", ".grib2")):
                            ep = os.path.join(GLOFAS_ARCH_DIR, "_gf_" + os.path.basename(nm))
                            with z.open(nm) as s, open(ep, "wb") as d:
                                d.write(s.read())
                            out.update(_glofas_pick_series(ep))
            except Exception:
                pass
            return out
        return _glofas_pick_series(path)

    def _fetch(pt, years, months, days, tag):
        tgt = os.path.join(GLOFAS_ARCH_DIR, "glofas_%s_%s.bin" % (point_tag, tag))
        # Ако архивът за тази година вече е свален ДНЕС - чети го от диска,
        # без ново сваляне (повторните пускания в един ден не теглят пак).
        if os.path.exists(tgt) and os.path.getsize(tgt) > 0:
            try:
                if dt.date.fromtimestamp(os.path.getmtime(tgt)) == dt.date.today():
                    r = _read_any(tgt)
                    if r:
                        return r
            except Exception:
                pass
        # Таван на времето за месечното теглене (общ за всички точки в едно пускане).
        # Заявката върви в отделна нишка. Ако не приключи до тавана, спираме чакането
        # и M3 продължава от кеша и Open-Meteo. Следващото пускане опитва отново.
        if _GLOFAS_DEADLINE[0] is None:
            _GLOFAS_DEADLINE[0] = time.time() + GLOFAS_TIME_CAP_MIN * 60
        _left = _GLOFAS_DEADLINE[0] - time.time()
        if _left <= 0:
            raise RuntimeError("GLOFAS_TIME_CAP")
        import threading
        _res = {}

        def _work():
            try:
                c.retrieve("cems-glofas-historical", _req(pt, years, months, days)).download(tgt)
                _res["ok"] = True
            except Exception as _e:
                _res["err"] = _e

        _th = threading.Thread(target=_work, daemon=True)
        _th.start()
        _th.join(_left)
        if _th.is_alive():
            raise RuntimeError("GLOFAS_TIME_CAP")
        if "err" in _res:
            raise _res["err"]
        return _read_any(tgt)

    DAYS_ALL = ["%02d" % d for d in range(1, 32)]  # CDS игнорира несъществуващи дати

    def _is_hard_fail(msg):
        # Твърд отказ от сървъра на Copernicus: провалена задача или лоша заявка.
        # Няма смисъл да въртим consolidated/intermediate/делене - падаме на кеша.
        m = msg.lower()
        return ("job has failed" in m) or ("400" in m) or ("bad request" in m) \
            or ("nameresolutionerror" in m) or ("max retries exceeded" in m)

    def _span(y, m_a, m_b, tag):
        # Събира отток за интервала от месеци от ДВЕТЕ версии и ги слива:
        #   - "consolidated" (финална преработка, но изостава ~5 мес.) за старите месеци,
        #   - "intermediate" (оперативна) за скорошните месеци, до които consolidated не стига.
        # Consolidated има превес при застъпване (по-добро качество), затова се слива последна.
        # Отделни tag-ове за двете версии - иначе дневният кеш на _fetch би върнал файла на
        # първата версия за втората.
        months = ["%02d" % m for m in range(m_a, m_b + 1)]
        merged = {}
        hard = 0
        for pt in ("intermediate", "consolidated"):
            if _abort[0]:
                break
            try:
                r = _fetch(pt, [str(y)], months, DAYS_ALL, "%s_%s" % (pt, tag))
                if r:
                    merged.update(r)
            except Exception as e:
                _msg = str(e)
                if _msg == "GLOFAS_TIME_CAP":
                    _abort[0] = True
                    _GLOFAS_CAPPED[0] = True
                    break
                if not _shown_full[0]:
                    print(" [GloFAS] ПЪЛНА ПЪРВА ГРЕШКА:\n%s\n" % _msg)
                    _shown_full[0] = True
                if _is_hard_fail(_msg):
                    hard += 1
                continue
        # Твърд отказ И от двете версии без никакви данни -> сървърът е недостъпен: спираме
        # бързо, за да не въртим бавни опити (падаме на кеша по-нагоре).
        if hard >= 2 and not merged:
            _abort[0] = True
        return merged

    def _adaptive(y, m_a, m_b, depth=0):
        # Пробва целия интервал наведнъж. Ако не мине (напр. цена над тавана),
        # дели на две и опитва половините. Най-много до четвъртини (depth 2).
        if _abort[0]:
            return {}
        r = _span(y, m_a, m_b, "%d_%02d_%02d" % (y, m_a, m_b))
        if r or depth >= 2 or m_a >= m_b or _abort[0]:
            return r
        mid = (m_a + m_b) // 2
        out = {}
        out.update(_adaptive(y, m_a, mid, depth + 1))
        out.update(_adaptive(y, mid + 1, m_b, depth + 1))
        return out

    print(" [GloFAS] Свалям отток за точка %s (%d г.) - през опашката на Copernicus."
          % (point_tag, len(set(todo))))
    cur_month = dt.date.today().month
    for y in sorted(set(todo)):
        if _abort[0]:
            break
        max_month = (cur_month - 1) if y == cur_year else 12  # без бъдещи месеци
        if max_month < 1:
            continue
        got = _adaptive(y, 1, max_month)
        if got:
            cache.update(got)
            _glofas_save_cache(cache, cache_path)

    if _abort[0] and _GLOFAS_CAPPED[0]:
        _last = max(cache).isoformat() if cache else "н/д"
        print(" [GloFAS] Таванът от %d мин. за теглене от Copernicus е достигнат (точка %s) - "
              "продължавам от кеша до %s и Open-Meteo. Ще опитам отново при следващото пускане."
              % (GLOFAS_TIME_CAP_MIN, point_tag, _last))
    elif _abort[0]:
        _last = max(cache).isoformat() if cache else "н/д"
        print(" [GloFAS] Copernicus отказа заявката (сървърна грешка) - продължавам от наличния кеш до %s." % _last)

    return cache


# Настройки на месечното теглене на GloFAS от Copernicus (виж функцията по-горе).
GLOFAS_FRESH_TOL_DAYS = 5      # допустимо закъснение на данните на Copernicus (дни)
GLOFAS_TIME_CAP_MIN = 10       # таван на времето за теглене в едно пускане (минути)
_GLOFAS_DEADLINE = [None]      # краен момент, задава се при първата заявка
_GLOFAS_CAPPED = [False]       # дали таванът е бил достигнат


def _openmeteo_flood_cells(lat, lon, step=0.05, n=2, past_days=92, forecast_days=16):
    """
    Дневен отток (m3/s) от Open-Meteo Flood API за мрежа от клетки около точката
    (центърът е първи). Връща списък [(lat, lon, {date: Q})]. Една заявка с много
    координати. При грешка в нея се пробва само центърът. Хвърля изключение, ако и това
    не мине.
    """
    import json as _json
    import urllib.parse as _up
    import urllib.request as _ur
    offs = [i * step for i in range(-n, n + 1)]
    cells = [(round(lat, 4), round(lon, 4))]
    for a in offs:
        for b in offs:
            c = (round(lat + a, 4), round(lon + b, 4))
            if c not in cells:
                cells.append(c)

    def _get(cs):
        pp = {"latitude": ",".join(str(c[0]) for c in cs),
              "longitude": ",".join(str(c[1]) for c in cs),
              "daily": "river_discharge", "past_days": past_days,
              "forecast_days": forecast_days}
        url = "https://flood-api.open-meteo.com/v1/flood?" + _up.urlencode(pp)
        rq = _ur.Request(url, headers={"User-Agent": "danube-model"})
        with _ur.urlopen(rq, timeout=30) as r:
            dj = _json.loads(r.read().decode("utf-8"))
        return dj if isinstance(dj, list) else [dj]

    try:
        blocks = _get(cells)
        if len(blocks) != len(cells):
            raise ValueError("неочакван брой отговори")
    except Exception:
        cells = cells[:1]
        blocks = _get(cells)
    out = []
    for c, blk in zip(cells, blocks):
        dd = blk.get("daily", {})
        ser = {}
        for t, q in zip(dd.get("time", []), dd.get("river_discharge", [])):
            try:
                d = dt.date.fromisoformat(t)
            except Exception:
                continue
            if q is not None and q > 0:
                ser[d] = float(q)
        out.append((c[0], c[1], ser))
    return out


def glofas_fetch(cal_years, lat=None, lon=None, cache_path=None, point_tag="Kozloduy",
                 refresh_days=10):
    """
    Архивът на Copernicus (виж _glofas_fetch_cds) стига само до края на предходния месец.
    Тук дните СЛЕД края му, до днес и в бъдещето (16 дни), се допълват от Open-Meteo Flood
    API. API-то връща най-близката клетка, която често е приток, а не реката. Затова се
    искат 25 клетки около точката и се избира тази, която най-добре съвпада с архива върху
    застъпването (последните ~92 дни). Заедно с клетката се определят изместването по дата
    (-1..+1 ден) и мащабът (медиана на архив/API). Условия: корелация поне 0.90 и мащаб
    между 0.5 и 2.0, иначе допълване НЕ се прави. Допълнените дни не се записват в кеша.
    """
    import math
    cache = _glofas_fetch_cds(cal_years, lat, lon, cache_path, point_tag, refresh_days)
    if not GLOFAS_ENABLE or not GLOFAS_GAPFILL or not cache:
        return cache
    plat = KOZLODUY_LAT if lat is None else lat
    plon = KOZLODUY_LON if lon is None else lon
    try:
        cells = _openmeteo_flood_cells(plat, plon)
    except Exception as e:
        print(" [GloFAS] %s: Open-Meteo Flood недостъпен (%s) - без допълване на последните дни."
              % (point_tag, str(e)[:80]))
        return cache
    last = max(cache)
    best = None  # (r, -|ln k|, k, shift, n, cell_lat, cell_lon, ser)
    seen = 0
    for (clat, clon, api) in cells:
        for sh in (-1, 0, 1):
            xs, ys = [], []
            for d, q in api.items():
                dc = d + dt.timedelta(days=sh)
                if dc in cache and dc <= last:
                    xs.append(cache[dc])
                    ys.append(q)
            if len(xs) < 20:
                continue
            seen += 1
            xa, ya = np.array(xs), np.array(ys)
            if np.std(xa) == 0 or np.std(ya) == 0:
                continue
            r = float(np.corrcoef(xa, ya)[0, 1])
            k = float(np.median(xa / ya))
            if not (0.5 <= k <= 2.0):
                continue
            key = (round(r, 4), -abs(math.log(k)))
            if best is None or key > best[0]:
                best = (key, r, k, sh, len(xs), clat, clon, api)
    if best is None:
        print(" [GloFAS] %s: нито една от %d клетки на Open-Meteo не съвпада с архива "
              "(мащаб 0.5..2.0) - без допълване." % (point_tag, len(cells)))
        return cache
    _key, r, k, sh, n, clat, clon, api = best
    if r < 0.90:
        print(" [GloFAS] %s: най-добрата клетка на Open-Meteo има r=%.2f - без допълване."
              % (point_tag, r))
        return cache
    out = dict(cache)
    added = 0
    for d, q in api.items():
        dc = d + dt.timedelta(days=sh)
        if dc > last:
            out[dc] = q * k
            added += 1
    print(" [GloFAS] %s: допълнени %d дни след %s от Open-Meteo, клетка %.2f/%.2f (r=%.2f, мащаб x%.2f, изместване %+d дн., застъпване %d дни)."
          % (point_tag, added, last.isoformat(), clat, clon, r, k, sh, n))
    return out


def fetch_foreign_gauges():
    """
    Живи нива на чуждата верига (информативно): Будапеща (HU), Бездан, Нови Сад,
    Прахово (RS). Връща dict {име: ниво_cm}. Не чупи при неуспех.
    """
    out = {}
    if not _NET_OK:
        return out
    rh = fetch_rhmz_live() or {}
    for k, v in rh.items():
        if v.get("level") is not None:
            out[k] = v["level"]
    # Прахово (RS) - най-близката сръбска станция до България
    try:
        html = _http_text("https://www.hidmet.gov.rs/latin/osmotreni/stanje_voda.php")
        txt = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
        for st in ["Prahovo", "Radujevac"]:
            m = re.search(re.escape(st) + r"\s+(-?\d{1,4})", txt)
            if m:
                out[st] = int(m.group(1))
    except Exception:
        pass
    return out


def fetch_meteo_precip(start_date, end_date):
    """
    Среднодневен валеж (mm) над водосбора от Open-Meteo Archive (без ключ, без такса).
    Осреднява точките METEO_POINTS. Кешира в METEO_CACHE. Устойчиво: при липса на
    мрежа или грешка връща наличния кеш (моделът работи и без метео).
    """
    cache = {}
    if os.path.exists(METEO_CACHE):
        try:
            df = pd.read_csv(METEO_CACHE)
            for _, r in df.iterrows():
                cache[dt.datetime.strptime(str(r["date"]), "%Y-%m-%d").date()] = float(r["p"])
        except Exception:
            pass
    if not (METEO_ENABLE and _NET_OK):
        return cache
    have = set(cache)
    # Ако кешът вече покрива искания диапазон - не тегли пак.
    if have and min(have) <= start_date and max(have) >= end_date - dt.timedelta(days=3):
        return cache
    need_start = min(start_date, min(have)) if have else start_date
    try:
        per_point = []
        for (lat, lon) in METEO_POINTS:
            url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%.3f&longitude=%.3f"
                   "&start_date=%s&end_date=%s&daily=precipitation_sum&timezone=UTC"
                   % (lat, lon, need_start.isoformat(), end_date.isoformat()))
            js = requests.get(url, headers=_HDRS, timeout=60).json()
            d = js.get("daily", {}) or {}
            times, vals = d.get("time", []) or [], d.get("precipitation_sum", []) or []
            pt = {}
            for tstr, v in zip(times, vals):
                if v is None:
                    continue
                try:
                    pt[dt.datetime.strptime(tstr, "%Y-%m-%d").date()] = float(v)
                except Exception:
                    continue
            if pt:
                per_point.append(pt)
        if per_point:
            alld = set().union(*[set(p) for p in per_point])
            for dd in alld:
                xs = [p[dd] for p in per_point if dd in p]
                if xs:
                    cache[dd] = float(np.mean(xs))
            try:
                rows = [{"date": k.isoformat(), "p": cache[k]} for k in sorted(cache)]
                pd.DataFrame(rows).to_csv(METEO_CACHE, index=False)
            except Exception:
                pass
            print(" [Метео]  Валеж над водосбора - %d дни (Open-Meteo Archive)." % len(cache))
    except Exception:
        print(" [Метео]  Няма достъп до Open-Meteo - продължавам без метео сигнал.")
    return cache


def meteo_window_sum(precip, day, lag):
    """Сума на валежа за предходните `lag` дни преди `day` (без самия ден)."""
    s, got = 0.0, 0
    for k in range(1, lag + 1):
        v = precip.get(day - dt.timedelta(days=k))
        if v is not None:
            s += v
            got += 1
    # Ако прозорецът е частично празен, мащабираме към пълния прозорец.
    return (s * lag / got) if got > 0 else np.nan


def learn_from_log(d_now):
    """
    Ниво 1 самообучение. Чете дневника с минали прогнози и реални отчети на водомера
    Козлодуй и смята за всеки хоризонт h три величини:
      - живо систематично отклонение bias[h] = средно(прогноза - реалност) в см,
      - жива грешка sigma[h] = стандартно отклонение на грешката в см,
      - брой съпоставени дни n[h].
    Истината е реалната ПРОМЯНА на водомера (кота_D+h минус кота_D), която не зависи
    от нулата на станцията. Използват се суровите (некоригирани) минали прогнози, за да
    е корекцията стабилна и да не гони собствената си опашка.
    Връща (bias, sigma, n) - речници h->стойност. Празни, ако още няма достатъчно данни.
    """
    bias, sigma, n = {}, {}, {}
    if not (LEARN_ENABLE and os.path.exists(FORECAST_LOG)):
        return bias, sigma, n
    try:
        rows = pd.read_csv(FORECAST_LOG).to_dict("records")
    except Exception:
        return bias, sigma, n
    by_date = {str(r.get("date")): r for r in rows}

    def _bad(v):
        return v is None or (isinstance(v, float) and v != v)  # None или NaN

    for h in range(1, 15):
        col = "pred_c%d" % h
        errs = []
        for ds, r in by_date.items():
            try:
                D = dt.date.fromisoformat(ds)
            except Exception:
                continue
            pc = r.get(col)
            if _bad(pc):
                continue
            tgt = by_date.get((D + dt.timedelta(days=h)).isoformat())
            if not tgt:
                continue
            koz_T, koz_D = tgt.get("koz_cm"), r.get("koz_cm")
            if _bad(koz_T) or _bad(koz_D):
                continue
            real_c = float(koz_T) - float(koz_D)          # реална промяна за h дни
            errs.append(float(pc) - real_c)               # прогнозирана минус реална
        if errs:
            n[h] = len(errs)
            bias[h] = float(np.mean(errs))
            sigma[h] = float(np.std(errs, ddof=1)) if len(errs) >= 2 else float(abs(errs[0]))
    return bias, sigma, n


def score_phys_forecasts(today, phys_q_now, slope_cm):
    """
    Самопроверка на прогнозния отток (Open-Meteo): сравнява оттока, прогнозиран в миналите пускания
    (колони phys_qH в дневника), с оттока от днешното изтегляне за същите дати. Грешката е в
    еквивалент на котата (см), като промяната на ln(отток) се умножава по наклона slope_cm.
    Печата по хоризонт: брой дни, средна грешка на прогнозата и на 'без промяна' (оттокът остава
    равен на деня на издаване). Прогноза, която не бие 'без промяна', не оправдава физическа основа.
    """
    print("\n [Самопроверка на прогнозния отток] (грешка в еквивалент на котата, см, наклон %.0f см на ln)"
          % slope_cm)
    try:
        rows = pd.read_csv(FORECAST_LOG).to_dict("records")
    except Exception:
        print("   още няма дневник.")
        return
    res = {h: ([], []) for h in range(1, 15)}  # h -> (грешки прогноза, грешки без промяна)
    for r in rows:
        try:
            D = dt.date.fromisoformat(str(r.get("date")))
        except Exception:
            continue
        if D >= today:
            continue
        f0 = r.get("phys_q0")
        qD = phys_q_now.get(D)
        if f0 is None or f0 != f0 or not qD or float(f0) <= 0:
            continue
        for h in range(1, 15):
            t = D + dt.timedelta(days=h)
            fh = r.get("phys_q%d" % h)
            qt = phys_q_now.get(t)
            if t >= today or fh is None or fh != fh or not qt or float(fh) <= 0:
                continue
            act = float(np.log(qt) - np.log(qD))
            fc = float(np.log(float(fh)) - np.log(float(f0)))
            res[h][0].append(abs(fc - act) * slope_cm)
            res[h][1].append(abs(act) * slope_cm)
    shown = False
    for h in range(1, 15):
        e, e0 = res[h]
        if len(e) >= 3:
            if not shown:
                print("   %3s  %3s  %9s  %11s" % ("Ден", "n", "прогноза", "без промяна"))
                shown = True
            print("   %3d  %3d  %9.1f  %11.1f" % (h, len(e), float(np.mean(e)), float(np.mean(e0))))
    if not shown:
        print("   още няма достатъчно узрели дни (нужни са поне 3 за хоризонт). Пускайте модела всеки ден.")


def log_and_verify_forecast(d_now, koz_now, pred_delta1_cm, lo_delta_cm, hi_delta_cm, pred_c=None, phys_q=None, pub_c=None):
    """
    Дневник за самопроверка. Записва днешната прогноза за Ден 1 (промяна + пояс) и
    съпоставя миналите прогнози, за които вече има реален отчет на водомера Козлодуй.
    Проверката е по ПРОМЯНАТА (реалната промяна на водомера от вчера за днес спрямо
    прогнозираната вчера за днес), защото тя не зависи от нулата на станцията.
    Печата: брой съпоставени дни, средна грешка на Ден 1, дял попадения в 95% пояс.
    """
    by_date = {}
    if os.path.exists(FORECAST_LOG):
        try:
            for r in pd.read_csv(FORECAST_LOG).to_dict("records"):
                by_date[str(r.get("date"))] = r
        except Exception:
            by_date = {}
    today = d_now.isoformat()
    _row = {"date": today,
            "koz_cm": (float(koz_now) if koz_now is not None else float("nan")),
            "pred_next_delta_cm": round(float(pred_delta1_cm), 1),
            "lo_cm": round(float(lo_delta_cm), 1),
            "hi_cm": round(float(hi_delta_cm), 1)}
    # Ниво 1: пазим СУРОВИЯ вектор на прогнозираната кумулативна промяна (см) по хоризонт,
    # за да може обучението утре да го съпостави с реалната промяна на водомера.
    if pred_c:
        for _h, _v in pred_c.items():
            _row["pred_c%d" % _h] = round(float(_v), 1)
    # Публикуваната (коригирана) кумулативна промяна по хоризонт - за честна оценка на бюлетина по-късно.
    if pub_c:
        for _h, _v in pub_c.items():
            _row["pub_c%d" % _h] = round(float(_v), 1)
    # Прогнозен отток (m3/s) от Open-Meteo по хоризонт - за по-късна проверка дали физическата основа надценява.
    if phys_q:
        for _h, _q in phys_q.items():
            if _q is not None:
                _row["phys_q%d" % _h] = round(float(_q), 1)
    by_date[today] = _row
    errs, hits, n = [], 0, 0
    for ds, r in sorted(by_date.items()):
        try:
            D = dt.date.fromisoformat(ds)
        except Exception:
            continue
        prev = by_date.get((D - dt.timedelta(days=1)).isoformat())
        if not prev:
            continue
        koz_D, koz_p = r.get("koz_cm"), prev.get("koz_cm")
        pred, lo, hi = prev.get("pred_next_delta_cm"), prev.get("lo_cm"), prev.get("hi_cm")
        if any(v != v for v in (koz_D, koz_p, pred)):  # NaN
            continue
        real = koz_D - koz_p
        errs.append(abs(pred - real))
        if lo <= real <= hi:
            hits += 1
        n += 1
    try:
        pd.DataFrame([by_date[k] for k in sorted(by_date)]).to_csv(FORECAST_LOG, index=False)
    except Exception:
        pass
    if n >= 1:
        mae = sum(errs) / n
        print("Дневник за самопроверка: съпоставени дни: %d | средна грешка Ден 1: %.1f см | "
              "попадения в 95%% интервал: %d/%d (%.0f%%)." % (n, mae, hits, n, 100.0 * hits / n))
    else:
        print("Дневник за самопроверка: записан е днешният ред. Реалната проверка започва "
              "от следващия ден (нужни са два поредни дни с реален отчет на Козлодуй).")


def print_model_info():
    info = """
=================================================================================
 Модел за прогноза на нивото на река Дунав при кота Козлодуй (km 703.90)
=================================================================================

1. ИЗТОЧНИЦИ НА ДАННИ (сваляни автоматично).
   Реален автоматичен водомер на ИАППД за Козлодуй, Лом и Оряхово на живо.
   Прогнозата тръгва от днешната реална кота. Архивни годишни бюлетини на ИАППД
   за Лом и Оряхово, от които котата при Козлодуй се реконструира чрез
   пространствена интерполация между двете станции. Официалната прогноза на
   ИАППД за Оряхово, вградена като бъдещ вход за първите дни. Дневен отток на
   цялото поречие на Дунав от GloFAS (Copernicus), сливащ финалната и
   оперативната версия, за да стигне възможно най-близо до днес. Валеж над
   водосбора от Open-Meteo. Чуждите водомери нагоре по веригата за крос-проверка.

2. ПРИНЦИП НА РАБОТА.
   Основата е климатология с три хармоника и линеен тренд, тоест сезонната
   норма за деня. Върху нея се добавя устойчивостта на днешното отклонение от
   нормата (персистентност rho), измерена от архива за всеки хоризонт. Така
   нивото не се връща изкуствено към нормата. Ридж-регресия добавя външните
   двигатели - хидравличния наклон Лом към Оряхово, преднината на горните
   станции, оттока от GloFAS, денонощния моментум и валежа. Отделно се проследява
   вълната от горните точки (Джердап, Нови Сад, Будапеща, Виена) с реалното им
   време на добягване.

3. КОТВА И НЕПРЕКЪСНАТОСТ.
   Докато има официална прогноза за Оряхово, котата на Козлодуй следва хибрид от
   нея и моделната промяна на Лом. След края на официалната прогноза моделът
   продължава от последното закотнено ниво, натрупвайки дневните прирасти, всеки
   ограничен до физичен таван. Така кривата остава непрекъсната и няма отвеси на
   границата. Вълновият принос заглъхва плавно там, където свършва горният отток,
   вместо да пада рязко на нула.

4. РЕЖИМ (СПОКОЕН/БУРЕН).
   Режимът се определя от волатилността - медианата на последните денонощни
   промени. Под прага (3 см) реката е в застой при маловодие. Тогава външните
   двигатели и връщането към нормата се потискат с квадрата на неподвижността,
   защото при застой реката засяда ниско, а поясът на несигурност се стеснява.

5. ДОВЕРИТЕЛЕН ИНТЕРВАЛ.
   Пояс 95% при коефициент 1.96. σ за всеки хоризонт идва директно от бектеста,
   тоест реалната извадкова грешка, без изкуствено свиване. Расте с хоризонта.

6. САМООБУЧЕНИЕ (НИВО 1).
   Моделът пази собствения си дневник и съпоставя миналите прогнози с реалната
   промяна на водомера. От това смята реалното систематично отклонение и реалната
   грешка по хоризонт, изважда отклонението от бъдещите прогнози и вгражда
   реалната грешка в пояса. Корекцията стартира след достатъчно съвпаднали дни,
   прилага се претеглено и с таван, за да е стабилна.

7. ПРОВЕРКА НА ДОСТОВЕРНОСТТА.
   Листът "Инфо" описва всеки параметър - физичен смисъл, функция, нормален
   диапазон и как да се чете. Независим скрипт преизчислява грешката по друг
   метод (разгъващ се прозорец) и я сравнява с наивна персистентност.
================================================================================
"""
    print(info)


def model_info_rows():
    """Описание на всеки параметър за листа 'Инфо' в Excel.
    Ред: (Параметър, Физичен смисъл, Функция, Нормален диапазон, Как да се чете).
    """
    return [
        ("Дата",
         "Календарната дата, за която важи редът.",
         "Обвързва всяка прогноза с конкретен ден напред.",
         "От утре до 14 дни напред.",
         "Всеки ред е самостоятелна прогноза за този ден."),
        ("Ден напред (хоризонт)",
         "Колко дни след днешния е прогнозираният ден.",
         "Определя колко далеч гледа моделът.",
         "От 1 до 14.",
         "Ден 1 е най-точен. Точността намалява с всеки следващ ден."),
        ("Прогноза кота (m)",
         "Очакваното ниво над морето (Балтийска система) в метри.",
         "Основната стойност на прогнозата за деня.",
         "При Козлодуй около 20 до 26 м според маловодие или пълноводие.",
         "Абсолютното ниво. При маловодие клони към долния край."),
        ("Долна 95% (m)",
         "Долната граница на 95% доверителен пояс.",
         "Показва колко ниско реалистично може да падне нивото.",
         "Под прогнозната кота с 1.96·σ.",
         "С 95% вероятност реалната кота е над тази стойност."),
        ("Горна 95% (m)",
         "Горната граница на 95% доверителен пояс.",
         "Показва колко високо реалистично може да се качи нивото.",
         "Над прогнозната кота с 1.96·σ.",
         "С 95% вероятност реалната кота е под тази стойност."),
        ("∆ см",
         "Промяната на нивото спрямо предходния ден, в сантиметри.",
         "Показва посоката и скоростта на изменението ден по ден.",
         "В застой няколко см, в пълноводие десетки см.",
         "Плюс е покачване, минус е спад. В застой стойностите са малки."),
        ("± изм.",
         "Несигурността на самата дневна промяна, в см.",
         "Казва колко надеждна е стойността в колоната ∆ см.",
         "От няколко до няколко десетки см според хоризонта.",
         "∆ см плюс-минус тази стойност е обхватът на дневната промяна."),
        ("∆σ см",
         "Стандартната грешка на прогнозата за нивото на този ден, в см.",
         "Взета от бектеста. Строи 95% пояс по формулата плюс-минус 1.96·σ.",
         "Расте от няколко см на Ден 1 до около метър на Ден 14.",
         "Колкото по-голяма, толкова по-широк поясът и по-несигурна прогнозата."),
        ("Климатология (дрейф)",
         "Приносът на сезонната норма и дългосрочния тренд, в см.",
         "Дава сезонния фон - как реката се движи типично по това време.",
         "Обикновено под 1 см на ден.",
         "Малка стойност. Само насочва бавния сезонен ход."),
        ("Връщане към нормата",
         "Каква част от днешното отклонение изчезва до този ден, в см.",
         "Реката бавно се връща към нормата с историческа скорост. В застой се потиска.",
         "Няколко см при нормални води, близо до нула в дълбок застой.",
         "Плюс когато реката е под нормата и се очаква покачване."),
        ("Наклон Лом-Оряхово",
         "Приносът на хидравличния наклон между двете котвени станции, в см.",
         "Разликата в аномалиите им подсказва дали вълна пътува надолу.",
         "Обикновено няколко см.",
         "Плюс подсказва идващо покачване отгоре."),
        ("Моментум 24ч",
         "Приносът на денонощната инерция на нивото, в см.",
         "Продължава наблюдаваната посока от последното денонощие.",
         "Няколко см.",
         "Плюс ако реката вече се качва, минус ако пада."),
        ("Горна станция",
         "Приносът на изпреварващите станции от архива (напр. Ново село), в см.",
         "Нивото по-нагоре предсказва нивото тук след времето на добягване.",
         "Няколко см.",
         "Плюс когато горе е високо."),
        ("GloFAS (тук)",
         "Приносът на моделирания отток на Copernicus за самата точка, в см.",
         "Независим сигнал за оттока на цялото поречие.",
         "Няколко см.",
         "Плюс при по-висок от нормалния отток."),
        ("Метео (валеж)",
         "Приносът на валежа над водосбора (Open-Meteo), в см.",
         "Валежите нагоре по течението вдигат нивото след време.",
         "Обикновено малък, до няколко см.",
         "Плюс след значими валежи в басейна."),
        ("ВЪЛНА (отгоре)",
         "Приносът на проследената вълна от горните точки, в см.",
         "Оттокът им отпреди дни стига тук след добягването. Отвъд данните заглъхва плавно.",
         "Няколко см, повече при пълноводие.",
         "Плюс когато нагоре по веригата има висока вода на път насам."),
        ("Константа",
         "Постоянното отместване на регресията, в см.",
         "Коригира систематичното ниво на екзогенната част.",
         "Близо до нула.",
         "Обикновено пренебрежимо малка."),
        ("Екзоген (сбор) и ограничител",
         "Сборът на всички външни двигатели, преди и след ограничителя, в см.",
         "Общият външен принос. Ограничителят го спира да не надхвърли физичен таван.",
         "Няколко до десетки см, до плюс-минус 2.5·σ.",
         "Ако 'след ограничител' е по-малко от 'сбор', таванът е сработил срещу надут вход."),
        ("Котва",
         "Отправната точка, от която тръгва прогнозата.",
         "Реален водомер на Козлодуй (ако нулата е калибрирана) или реконструкция от Лом и Оряхово.",
         "Реконструкция или реален водомер.",
         "Показва на какво стъпва абсолютната кота днес."),
        ("Моментум Козлодуй",
         "Наблюдаваната денонощна промяна на реалния водомер, в см.",
         "Измерва текущата инерция на самата станция.",
         "Няколко см.",
         "Знакът показва посоката на реката в момента."),
        ("Волатилност (медиана)",
         "Медианата на последните денонощни промени, в см.",
         "Определя режима - спокоен или бурен.",
         "Под 3 см е застой, над това е бурно.",
         "Малка стойност значи неподвижна река (маловодие)."),
        ("Режим",
         "Дали реката е в застой (спокоен) или в движение (бурен).",
         "В спокоен режим двигателите и връщането се потискат, поясът се стеснява.",
         "Праг 3 см волатилност.",
         "СПОКОЕН при маловодие, БУРЕН при пълноводие."),
        ("ОБЩО Ден 1",
         "Сумарната прогнозирана промяна за първия ден, в см.",
         "Сборът на всички фактори за Ден 1.",
         "В застой няколко см.",
         "Плюс покачване, минус спад за утре."),
        ("Корекция (обучение)",
         "Реалната корекция на систематичното отклонение от Ниво 1, в см.",
         "Изважда от прогнозата средната грешка, научена от дневника.",
         "След 5 съвпаднали дни, таван плюс-минус 25 см.",
         "Показва с колко моделът се самокоригира на база миналия си опит."),
        ("Тегла (Лом/Оряхово)",
         "Дяловете, с които двете съседни станции определят котата на Козлодуй.",
         "Пространствена интерполация по разстоянието по реката.",
         "Лом около 0.40, Оряхово около 0.60.",
         "Оряхово тежи повече, защото е по-близо до Козлодуй."),
        ("AR(1) персистентност rho",
         "Колко устойчиво е днешното отклонение от нормата.",
         "Определя скоростта на връщане към нормата.",
         "Между 0.95 и 0.99.",
         "Близо до 1 значи бавно връщане - отклонението се задържа дълго."),
        ("Ридж-параметър λ",
         "Силата на регуляризацията на регресията.",
         "Спира коефициентите да реагират прекомерно на шум.",
         "Избран от крос-валидация, обикновено между 3 и 10.",
         "По-голям λ значи по-предпазлив модел."),
        ("Калибрирана нула Козлодуй",
         "Оценената нула на непубликувания водомер на Козлодуй, в метри.",
         "Свързва отчета на водомера с абсолютната кота.",
         "Около 23 м.",
         "Появява се само след достатъчно съвпаднали дни, иначе н/д."),
        ("Официална прогноза ИАППД Оряхово",
         "Официалната прогноза на агенцията за Оряхово, вградена като бъдещ вход.",
         "Дава котвата за първите дни, докато я има.",
         "Обикновено 6 дни напред.",
         "Първите дни следват официалната прогноза, после моделът продължава сам."),
        ("Доверителен коефициент (95%)",
         "Множителят, който превръща σ в граници на пояса.",
         "Строи 95% доверителен интервал.",
         "1.96.",
         "Пояс = прогноза плюс-минус 1.96·σ."),
        ("Бектест RMSE",
         "Средноквадратичната грешка от историческата проверка, в см.",
         "Мери типичната големина на грешката по хоризонт.",
         "Расте с хоризонта, от няколко см до около метър.",
         "По-малко е по-добре. Дава реалната точност."),
        ("Бектест MAE",
         "Средната абсолютна грешка от проверката, в см.",
         "По-устойчива на единични отклонения мярка за грешката.",
         "По-малка от RMSE.",
         "По-малко е по-добре."),
        ("Бектест NSE",
         "Коефициент на ефективност (Nash-Sutcliffe).",
         "Сравнява модела с наивното 'нищо не се променя'.",
         "Между 0 и 1, близо до 1 е отлично.",
         "Над 0 значи по-добър от наивния, близо до 1 значи много точен."),
        ("Праг за спокоен режим",
         "Границата на волатилността между застой и движение, в см.",
         "Превключва режима и потискането на двигателите.",
         "3 см.",
         "Под него реката се смята за неподвижна."),
        ("Таван на екзогена",
         "Максималният външен принос в стандартни отклонения.",
         "Пази срещу надут жив вход (напр. скок в GloFAS).",
         "2.5 σ.",
         "Ако входът е по-голям, се реже до тавана."),
        ("Заглъхване на вълната",
         "Колко бързо заглъхва вълновият принос отвъд наличния горен отток.",
         "Плавна рецесия вместо рязък отвес на прогнозата.",
         "0.6 на ден.",
         "По-малка стойност значи по-бързо изчезване на сигнала."),
        ("Таван на дневния прираст",
         "Максималната дневна промяна на модела в стандартни отклонения.",
         "Пази срещу нефизични отвеси между съседни хоризонти.",
         "2.5 σ на еднодневния хоризонт.",
         "Ограничава колко може да отскочи прогнозата за един ден."),
        ("Ниво 1 самообучение",
         "Онлайн корекция на отклонението плюс жив пояс от дневника.",
         "Учи от разликата между минали прогнози и реалния водомер.",
         "Старт при 5 дни, свиване K=12, таван 25 см.",
         "Колкото повече дни се натрупат, толкова по-силна е корекцията."),
        ("Дневник за самопроверка",
         "Съпоставя миналите прогнози за Ден 1 с реалната промяна на водомера.",
         "Мери живата точност и покритието на пояса.",
         "Средна грешка няколко см, покритие около 95%.",
         "Малка грешка и покритие близо до 95% значи здрав модел."),
    ]


def make_figure_separated(plot_dates, fE, flo, fhi, d_now, src, hist_years, hist_values, horizon_days):
    fig, (ax_main, ax_hist) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={'width_ratios': [3.8, 1]}, dpi=150)
    fig.patch.set_facecolor("white")
    ax_main.set_facecolor("white")
    ax_hist.set_facecolor("#f8f9fa")

    speed_cm_day = ((fE[-1] - fE[0]) * 100.0) / horizon_days
    speed_val_str = f"{speed_cm_day:+.2f} см/ден"

    ax_main.plot(plot_dates, fE, color="#d1701a", lw=2.8, marker="o", ms=5, label=f"{horizon_days}-дневна прогноза")
    ax_main.fill_between(plot_dates, flo, fhi, color="#d1701a", alpha=0.12, label="Доверителен интервал 95%")
    ax_main.axvline(d_now, color="#555555", lw=1.2, ls="--", alpha=0.8, label=f"Днес ({d_now.strftime('%d.%m.%Y')})")

    line1 = f"Прогноза за нивото на река Дунав при кота Козлодуй ({horizon_days} дни)"
    line2 = f"Средна скорост на изменение на нивото за {horizon_days} дни = {speed_val_str}"
    line3 = "Доверителен интервал 95%: Вероятността нивото на кота Козлодуй да е между тези две стойности."

    title_text = f"{line1}\n{line2}\n{line3}"

    ax_main.set_title(title_text, fontsize=9.5, pad=10, linespacing=1.25, loc='center')

    ax_main.set_xlabel("Дата", fontsize=10)
    ax_main.set_ylabel("Кота на водната повърхност, m (Балтийска скала)", fontsize=10)

    y_min = min(flo) - 0.05
    y_max = max(fhi) + 0.05
    ax_main.set_ylim(y_min, y_max)

    # Адаптивна Y-ос: избираме "хубава" стъпка за етикетите така, че да има
    # около 8-11 числа за целия диапазон (иначе при широк диапазон осите се
    # претрупват). Числа стоят на major, а на всяко междинно деление има само
    # минорна отметка на грида (без число).
    _span = y_max - y_min
    _major = 2.0
    for _step in (0.05, 0.10, 0.20, 0.25, 0.50, 1.0, 2.0):
        if _span / _step <= 11:
            _major = _step
            break
    ax_main.yaxis.set_major_locator(MultipleLocator(_major))
    ax_main.yaxis.set_minor_locator(MultipleLocator(_major / 2.0))

    ax_main.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax_main.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax_main.xaxis.set_minor_locator(mdates.HourLocator(byhour=[0, 12]))

    ax_main.tick_params(axis='y', which='both', labelsize=8.5)

    ax_main.grid(True, which="major", color="black", linestyle=":", linewidth=0.6, alpha=0.5)
    ax_main.grid(True, which="minor", color="black", linestyle=":", linewidth=0.4, alpha=0.3)

    for s in ("top", "right"):
        ax_main.spines[s].set_visible(False)
    # Легендата винаги е ВЪТРЕ в графиката, в свободния ъгъл откъм днешния ден,
    # където доверителният пояс е тесен: при покачване горе-ляво, при спад долу-ляво.
    _leg_loc = "upper left" if fE[-1] >= fE[0] else "lower left"
    _leg = ax_main.legend(loc=_leg_loc, frameon=True, borderaxespad=1.0)
    # Прозрачност директно върху рамката, за да прозират данните под менюто.
    _leg_frame = _leg.get_frame()
    _leg_frame.set_facecolor("white")
    _leg_frame.set_alpha(0.35)

    bars = ax_hist.bar([str(y) for y in hist_years], hist_values, color="#1b3a5b", alpha=0.85, width=0.55)
    if len(bars) > 0:
        bars[-1].set_color("#d1701a")

    ax_hist.set_title(f"Ниво на {d_now.strftime('%d.%m')}\n(5г. назад)", fontsize=10, fontweight="bold",
                      color="#16324f")
    ax_hist.tick_params(axis='both', which='major', labelsize=8)
    ax_hist.yaxis.tick_right()

    if len(hist_values) > 0:
        ax_hist.set_ylim(min(hist_values) - 0.10, max(hist_values) + 0.10)

    ax_hist.yaxis.set_major_locator(MultipleLocator(0.50))
    ax_hist.yaxis.set_minor_locator(MultipleLocator(0.25))

    ax_hist.grid(True, which="major", color="black", linestyle=":", linewidth=0.6, alpha=0.5)
    ax_hist.grid(True, which="minor", color="black", linestyle=":", linewidth=0.4, alpha=0.3)

    for s in ("top", "left"):
        ax_hist.spines[s].set_visible(False)

    fig.text(0.5, 0.01, f"Източник: {src}", ha="center", fontsize=8.5, color="#5a636b")
    fig.subplots_adjust(left=0.07, right=0.95, top=0.84, bottom=0.15, wspace=0.02)

    OUT_RES_DIR = RES_ARCHIVE_DIR
    os.makedirs(OUT_RES_DIR, exist_ok=True)
    date = datetime.datetime.now().strftime("%d.%m.%Y - %H\u2236%M\u2236%S")
    filename = f"prognoza_kozloduy_{horizon_days}dni - {date}.png"
    png = os.path.join(OUT_RES_DIR, filename)
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return png


# =============================================================================
# ПРОВЕРКА НА МИНАЛА ПРОГНОЗА СРЕЩУ РЕАЛНОСТТА
# Взима издадената преди 7 (или 14) дни прогноза от архива ResArchive (xlsx) и я
# нанася върху реално измерената кота Козлодуй за същите дни. Нищо не се
# преизчислява - сравнява се точно прогнозата, която е била издадена.
# =============================================================================
CHECK_MAX_BACK_DAYS = 7  # колко дни назад да търси, ако за точния ден няма архив


def _find_archived_xlsx(target_date, max_back=CHECK_MAX_BACK_DAYS):
    """
    Търси в ResArchive (с всички подпапки) xlsx файла с прогнозата за target_date.
    При няколко пускания в един ден взима ПОСЛЕДНОТО (по часа в името).
    Ако за деня няма файл, взима най-близкия по-ранен ден (до max_back дни назад).
    Връща (път, реална дата на издаване) или (None, None).
    """
    for back in range(0, max_back + 1):
        d = target_date - dt.timedelta(days=back)
        tag = d.strftime("%d.%m.%Y")
        patt = os.path.join(RES_ARCHIVE_DIR, "**", "prognoza_kozloduy - %s - *.xlsx" % tag)
        cands = [f for f in glob.glob(patt, recursive=True)
                 if not os.path.basename(f).startswith("~$")]
        if cands:
            cands.sort(key=lambda f: os.path.basename(f).split(" - ")[-1])
            return cands[-1], d
    return None, None


def _parse_archived_forecast(path, horizon_days):
    """
    Чете таблицата "--- N-ДНЕВНА ПРОГНОЗА ---" от архивния xlsx (лист "Прогноза").
    Връща списък от (дата, прогноза m, долна 95% m, горна 95% m) или None.
    """
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb["Прогноза"] if "Прогноза" in wb.sheetnames else wb.active
    lines = [str(r[0]) for r in ws.iter_rows(values_only=True) if r and r[0] is not None]
    wb.close()
    marker = "--- %d-ДНЕВНА ПРОГНОЗА ---" % horizon_days
    start = next((i for i, ln in enumerate(lines) if marker in ln), None)
    if start is None:
        return None
    num = r"(-?\d+(?:\.\d+)?)"
    rx = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(\d+)\s+" + num + r"\s+" + num + r"\s+" + num)
    rows = []
    for ln in lines[start + 1:]:
        m = rx.match(ln)
        if m:
            rows.append((dt.date.fromisoformat(m.group(1)), float(m.group(3)),
                         float(m.group(4)), float(m.group(5))))
        elif rows:
            break  # таблицата свърши
    return rows if rows else None


def _real_levels(koz_zero):
    """
    Реалната кота Козлодуй по дни от кеша на живата котва.
    При калибрирана нула: кота = нула + водомер/100 (същото, с което моделът котви).
    Без калибрирана нула: реконструкцията Лом-Оряхово от същия кеш.
    Ден без отчет остава празен - нищо не се допълва.
    """
    out = {}
    for ds, v in read_live_cache().items():
        k, E = v.get("koz"), v.get("E")
        try:
            d = dt.date.fromisoformat(ds)
        except Exception:
            continue
        if koz_zero is not None:
            if k == k:
                out[d] = koz_zero + k / 100.0
        elif E == E:
            out[d] = E
    return out


def make_check_figure(d_now, horizon_days, koz_zero):
    """
    Графика "прогноза отпреди N дни срещу реалната кота за тези N дни".
    Записва PNG в ResArchive с име proverka_kozloduy_Ndni - <дата и час>.png.
    Връща пътя или None (с обяснение в конзолата), ако няма данни.
    """
    target = d_now - dt.timedelta(days=horizon_days)
    path, issued = _find_archived_xlsx(target)
    if path is None:
        print(" [Проверка %d дни] Няма архивна прогноза от %s до %d дни по-рано. Графика не е направена."
              % (horizon_days, target.strftime("%d.%m.%Y"), CHECK_MAX_BACK_DAYS))
        return None
    rows = _parse_archived_forecast(path, horizon_days)
    if not rows:
        print(" [Проверка %d дни] Във файла %s няма %d-дневна таблица. Графика не е направена."
              % (horizon_days, os.path.basename(path), horizon_days))
        return None

    real = _real_levels(koz_zero)
    f_dates = [r[0] for r in rows]
    fE = [r[1] for r in rows]
    flo = [r[2] for r in rows]
    fhi = [r[3] for r in rows]
    # Реалната линия: от деня на издаване до последния прогнозен ден, само дни с отчет.
    # Ден без отчет е NaN, за да остане празнина в линията (без измислена права черта).
    r_dates = [issued + dt.timedelta(days=i) for i in range((f_dates[-1] - issued).days + 1)]
    rE = [real.get(d, float("nan")) for d in r_dates]
    if all(v != v for v in rE):
        r_dates, rE = [], []

    # Грешки (прогноза минус реалност, см) само за дните с реален отчет.
    pairs = [(fE[i], real[d], flo[i], fhi[i]) for i, d in enumerate(f_dates) if d in real]
    n = len(pairs)
    if n:
        errs = [(p - r) * 100.0 for (p, r, lo, hi) in pairs]
        bias = sum(errs) / n
        mae = sum(abs(e) for e in errs) / n
        emax = max(errs, key=abs)
        hits = sum(1 for (p, r, lo, hi) in pairs if lo <= r <= hi)
        stats = ("Съпоставени дни: %d от %d  |  Средна грешка (прогноза − реалност): %+.1f см  |  "
                 "Средна абсолютна грешка: %.1f см  |  Най-голямо отклонение: %+.1f см  |  "
                 "В 95%% пояс: %d от %d" % (n, len(f_dates), bias, mae, emax, hits, n))
    else:
        stats = "Още няма реални отчети за прогнозните дни."

    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(f_dates, fE, color="#d1701a", lw=2.8, marker="o", ms=5,
            label="Прогноза, издадена на %s" % issued.strftime("%d.%m.%Y"))
    ax.fill_between(f_dates, flo, fhi, color="#d1701a", alpha=0.12, label="Доверителен интервал 95% на прогнозата")
    if r_dates:
        ax.plot(r_dates, rE, color="#1b3a5b", lw=2.4, marker="s", ms=5, label="Реална кота Козлодуй")
    ax.axvline(issued, color="#555555", lw=1.2, ls="--", alpha=0.8,
               label="Издаване на прогнозата (%s)" % issued.strftime("%d.%m.%Y"))

    _run = os.path.basename(path).split(" - ")[-1].replace(".xlsx", "").replace("∶", ":")
    line1 = "Проверка на %d-дневната прогноза за кота Козлодуй срещу реалната кота" % horizon_days
    line2 = "Прогноза от %s, пускане в %s, за %s – %s" % (
        issued.strftime("%d.%m.%Y"), _run, f_dates[0].strftime("%d.%m.%Y"), f_dates[-1].strftime("%d.%m.%Y"))
    if issued != target:
        line2 += "\nЗа %s няма архивна прогноза. Използвана е най-близката по-ранна." % target.strftime("%d.%m.%Y")
    ax.set_title(line1 + "\n" + line2, fontsize=9.5, pad=10, linespacing=1.25, loc="center")
    ax.set_xlabel("Дата", fontsize=10)
    ax.set_ylabel("Кота на водната повърхност, m (Балтийска скала)", fontsize=10)

    all_y = flo + fhi + [v for v in rE if v == v]
    y_min, y_max = min(all_y) - 0.05, max(all_y) + 0.05
    ax.set_ylim(y_min, y_max)
    _span = y_max - y_min
    _major = 2.0
    for _step in (0.05, 0.10, 0.20, 0.25, 0.50, 1.0, 2.0):
        if _span / _step <= 11:
            _major = _step
            break
    ax.yaxis.set_major_locator(MultipleLocator(_major))
    ax.yaxis.set_minor_locator(MultipleLocator(_major / 2.0))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.tick_params(axis="y", which="both", labelsize=8.5)
    ax.grid(True, which="major", color="black", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.grid(True, which="minor", color="black", linestyle=":", linewidth=0.4, alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _leg = ax.legend(loc="upper left" if fE[-1] >= fE[0] else "lower left", frameon=True, borderaxespad=1.0)
    _leg.get_frame().set_facecolor("white")
    _leg.get_frame().set_alpha(0.35)

    _src = ("Реална кота = калибрирана нула %.2f m + водомер Козлодуй / 100" % koz_zero
            if koz_zero is not None else "Реална кота = реконструкция Лом-Оряхово (нулата на Козлодуй не е калибрирана)")
    fig.text(0.5, 0.045, stats, ha="center", fontsize=8.5, color="#16324f")
    fig.text(0.5, 0.01, "Източник: архив %s  |  %s" % (os.path.basename(path), _src),
             ha="center", fontsize=8.0, color="#5a636b")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.18)

    os.makedirs(RES_ARCHIVE_DIR, exist_ok=True)
    date = datetime.datetime.now().strftime("%d.%m.%Y - %H∶%M∶%S")
    png = os.path.join(RES_ARCHIVE_DIR, f"proverka_kozloduy_{horizon_days}dni - {date}.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(" [Проверка %d дни] %s" % (horizon_days, stats))
    return png


def _delta_col(fE):
    """Дневната промяна в см. Нормализира -0.0 до 0.0 за чисто подравняване."""
    d = np.round(np.diff(np.array(fE)) * 100, 1)
    d[d == 0] = 0.0
    return d


def _delta_err_col(sig_list):
    """
    Грешка на ДНЕВНОТО изменение (см) за всеки хоризонт. Изменението за ден h е
    разликата на прогнозите между h и h-1, а инкременталната несигурност на самата
    стъпка е sqrt(σ_h² - σ_{h-1}²), със σ_0 = 0.

    ФИЗИЧНА ДОЛНА ГРАНИЦА: когато грешката на нивото σ платира (спре да расте на
    далечните хоризонти), инкременталната формула връща 0. Това не значи "нулева
    грешка" - една дневна стъпка не може да е по-сигурна от еднодневна прогноза.
    Затова долната граница е σ на еднодневния хоризонт (базовата дневна грешка).
    """
    out, prev = [], 0.0
    floor = sig_list[0] if sig_list else 0.0  # базова грешка на еднодневна стъпка
    for s in sig_list:
        inc = (max(0.0, s * s - prev * prev)) ** 0.5
        out.append(round(max(inc, floor) * 100, 1))
        prev = s
    return out


def _fmt_delta_pm(deltas, errs):
    """Обединена, подравнена колона: '+5.6 ± 12.3' (фиксирана ширина за чиста подредба)."""
    return ["%+5.1f ± %4.1f" % (d, e) for d, e in zip(deltas, errs)]


def format_centered_table(df):
    cols = list(df.columns)
    col_widths = []

    str_data = []
    for _, row in df.iterrows():
        str_data.append([str(val) for val in row])

    def _is_num(s):
        try:
            float(s)
            return True
        except (TypeError, ValueError):
            return False

    # Числовите колони се подравняват отдясно в еднаква ширина, за да съвпаднат
    # десетичните точки (иначе минусът разваля подравняването). Текстовите
    # колони остават центрирани, както преди.
    for i, col_name in enumerate(cols):
        numeric = len(str_data) > 0 and all(_is_num(row[i]) for row in str_data)
        field_w = max((len(row[i]) for row in str_data), default=0)
        if numeric:
            for row in str_data:
                row[i] = row[i].rjust(field_w)
        max_len = max(len(col_name), field_w)
        col_widths.append(max_len + 4)

    header_line = "".join([cols[i].center(col_widths[i]) for i in range(len(cols))])

    data_lines = []
    for row in str_data:
        line = "".join([row[i].center(col_widths[i]) for i in range(len(row))])
        data_lines.append(line)

    full_table = header_line + "\n" + "\n".join(data_lines)
    table_width = len(header_line)

    return full_table, table_width


class _Tee:
    """Дублира изхода към терминала И към буфер, за да запишем терминалния изход 1:1."""
    def __init__(self, real):
        self._real = real
        self._parts = []

    def write(self, s):
        self._real.write(s)
        self._parts.append(s)
        return len(s)

    def flush(self):
        self._real.flush()

    def getvalue(self):
        return "".join(self._parts)


def write_xlsx(report_text, out_path):
    # Записва ТЕРМИНАЛНИЯ изход (разбивка на Ден 1 + 7- и 14-дневната таблица + редовете
    # отдолу) в ЕДИН лист, ред по ред, с равноширок шрифт - за да изглежда точно както
    # в конзолата (подравняването на колоните се пази от моноширинния шрифт).
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment
    wb = Workbook()
    ws = wb.active
    ws.title = "Прогноза"
    mono = Font(name="Consolas", size=10)
    lines = report_text.replace("\r\n", "\n").split("\n")
    for i, ln in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=ln)
        c.font = mono
        c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=False)
    ws.column_dimensions["A"].width = 135
    try:
        ws.sheet_view.showGridLines = False
    except Exception:
        pass

    # --- Втори лист "Инфо": описание на всеки параметър ---
    from openpyxl.styles import PatternFill, Border, Side
    ws2 = wb.create_sheet("Инфо")
    headers = ["Параметър", "Физичен смисъл", "Функция",
               "Нормален диапазон", "Как да се чете правилно"]
    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    cell_font = Font(name="Calibri", size=10)
    # Настройки на подравняване за целия лист "Инфо":
    #   хоризонтално "Center Across Selection" (centerContinuous), вертикално Center,
    #   с включен пренос на текста (Wrap text).
    info_align = Alignment(horizontal="centerContinuous", vertical="center", wrap_text=True)
    thin = Side(style="thin", color="BBBBBB")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for j, h in enumerate(headers, start=1):
        c = ws2.cell(row=1, column=j, value=h)
        c.font = hdr_font
        c.fill = hdr_fill
        c.alignment = info_align
        c.border = border
    for i, row in enumerate(model_info_rows(), start=2):
        for j, val in enumerate(row, start=1):
            c = ws2.cell(row=i, column=j, value=val)
            c.font = cell_font
            c.alignment = info_align
            c.border = border
    widths = [26, 42, 42, 32, 44]
    for j, w in enumerate(widths, start=1):
        ws2.column_dimensions[chr(64 + j)].width = w
    ws2.freeze_panes = "A2"
    try:
        ws2.sheet_view.showGridLines = False
    except Exception:
        pass

    wb.save(out_path)
    return out_path


# ===========================================================================
# ПРОГНОЗЕН МОДЕЛ (многомерна ридж-регресия върху прираста)
# ===========================================================================
def _ridge(X, y, lam):
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def build_features(i, anom, La, Oa, up_anoms, gf=None):
    """Признаци в момент i, налични и в архива, и на живо (снимков отчет + 24ч промяна)."""
    f = [
        1.0,
        anom[i],
        La[i],
        Oa[i],
        La[i] - Oa[i],  # хидравличен наклон (аномален)
        (anom[i] - anom[i - 1]) if i >= 1 else 0.0,  # инерция на Козлодуй за 24ч
        (La[i] - La[i - 1]) if i >= 1 else 0.0,  # инерция Лом за 24ч
        (Oa[i] - Oa[i - 1]) if i >= 1 else 0.0,  # инерция Оряхово за 24ч
    ]
    for ua in up_anoms:  # изпреварващи станции (ако има)
        f.append(ua[i])
    if gf is not None:  # GloFAS отток (стандартизирана аномалия)
        f.append(gf[i])
        f.append((gf[i] - gf[i - 1]) if i >= 1 else 0.0)
    return f


def build_features_exog(i, anom, La, Oa, up_anoms, gf=None, meteo=None, wave=None, h=0):
    """
    Признаци САМО за екзогенните двигатели (без нивото на аномалията).
    Собствената персистентност на аномалията се поема отделно от rho_h, за да
    няма изкуствена реверсия към нормата. Тук влизат само диференциали и
    преднини, които не корелират с нивото на маловодието:
      - хидравличен наклон Лом-Оряхово,
      - денонощен моментум на Козлодуй, Лом и Оряхово,
      - ИЗПРЕВАРВАЩА аномалия на Лом и Оряхово (двете са нагоре по течението -
        днешното им отклонение предсказва движението при Козлодуй след добягване),
      - преднина на горните станции (колко ПОВЕЧЕ аномалия има нагоре),
      - GloFAS отток (физическият двигател на потока) и неговата промяна,
      - натрупан валеж над водосбора за няколко прозореца (изпреварващ сигнал).
    ВАЖНО: редът на признаците тук ТРЯБВА да съвпада с feat_today в main().
    """
    f = [
        1.0,
        La[i] - Oa[i],  # хидравличен наклон (диференциал)
        (anom[i] - anom[i - 1]) if i >= 1 else 0.0,  # моментум Козлодуй 24ч
        (La[i] - La[i - 1]) if i >= 1 else 0.0,  # моментум Лом 24ч
        (Oa[i] - Oa[i - 1]) if i >= 1 else 0.0,  # моментум Оряхово 24ч
    ]
    for ua in up_anoms:  # преднина: аномалия горе минус тук
        f.append(ua[i] - anom[i])
    if gf is not None:
        f.append(gf[i])
        f.append((gf[i] - gf[i - 1]) if i >= 1 else 0.0)
    if meteo is not None:
        for ch in meteo:  # по един канал за всеки прозорец валеж
            f.append(ch[i])
    if wave is not None:
        # ПРОСЛЕДЯВАНЕ ПО ХОРИЗОНТ: за прогноза h дни напред ползваме оттока на горната
        # точка отпреди (T - h) дни, тоест водата, която ще стигне Козлодуй точно тогава.
        # За h >= T това е днешен или по-скорошен отток (реален изпреварващ сигнал).
        for (arr, T) in wave:
            j = i + h - T
            f.append(arr[j] if 0 <= j < len(arr) else 0.0)
    return f


def main():
    # ---------------- Автоматично сваляне на липсващите архиви ----------------
    download_archives(DATA_DIR)

    # ---------------- Реконструкция от Лом и Оряхово ----------------
    km_L, kota_L, ser_L = load_station("Лом")
    km_O, kota_O, ser_O = load_station("Оряхово")

    wO = (km_L - KM_KOZLODUY) / (km_L - km_O)
    wL = 1.0 - wO

    # ---------------- Изпреварващи станции (авто-откриване) ----------------
    upstream = {}
    for name in UPSTREAM_STATIONS:
        res = try_load_station(name)
        if res is not None and res[2]:
            upstream[name] = res  # (km, kota0, series)

    # Теглата се печатат СЛЕД зареждането на всички станции, за да са трите реда
    # "Успешно прочетени" (Лом, Оряхово, Ново село) един под друг.
    print("\nТегла за интерполация - Лом=%.3f  Оряхово=%.3f" % (wL, wO))

    # Общи дати за всички станции (Лом, Оряхово + наличните изпреварващи)
    sets = [set(ser_L), set(ser_O)] + [set(r[2]) for r in upstream.values()]
    common = sorted(set.intersection(*sets))
    if len(common) < 400:
        # ако някоя изпреварваща станция реже прекалено реда, я изключваме
        upstream = {}
        common = sorted(set(ser_L) & set(ser_O))

    rows = [(d, wL * (kota_L + ser_L[d] / 100.0) + wO * (kota_O + ser_O[d] / 100.0),
             (ser_L[d] - ser_O[d]) / 100.0) for d in common]
    df = pd.DataFrame(rows, columns=["date", "E_K", "slope"]).sort_values("date").reset_index(drop=True)
    dates, E, slopes, t0 = list(df["date"]), df["E_K"].to_numpy(), df["slope"].to_numpy(), df["date"][0]
    print("Реконструиран ред - %d дни, %s .. %s" % (len(dates), dates[0], dates[-1]))
    if upstream:
        print("Изпреварващи станции в модела: %s" % ", ".join(upstream.keys()))

    # Абсолютни коти Лом/Оряхово по общите дати + техните климатологии (за аномалии)
    L_abs = np.array([kota_L + ser_L[d] / 100.0 for d in dates])
    O_abs = np.array([kota_O + ser_O[d] / 100.0 for d in dates])
    beta = fit_climatology(dates, E, t0)
    clim = clim_predict(dates, beta, t0)
    anom = E - clim
    betaL = fit_climatology(dates, L_abs, t0)
    betaO = fit_climatology(dates, O_abs, t0)
    La = L_abs - clim_predict(dates, betaL, t0)
    Oa = O_abs - clim_predict(dates, betaO, t0)

    # Аномалии на изпреварващите станции + техните климатологии (за днешната прогноза)
    up_anoms, up_meta = [], []
    for name, (km_u, kota_u, ser_u) in upstream.items():
        U_abs = np.array([kota_u + ser_u[d] / 100.0 for d in dates])
        betaU = fit_climatology(dates, U_abs, t0)
        Ua = U_abs - clim_predict(dates, betaU, t0)
        up_anoms.append(Ua)
        up_meta.append((name, kota_u, ser_u, betaU))

    # ---------- GloFAS отток: при Козлодуй + ПРОСЛЕДЯВАНЕ НА ВЪЛНАТА отгоре ----------
    # За всяка точка нагоре по течението се строи стандартизирана отточна аномалия,
    # намира се реалното време на добягване до Козлодуй (лагът с максимална корелация)
    # и лагнатата серия влиза като изпреварващ регресор. Така моделът вижда вълната,
    # преди тя да е стигнала кота Козлодуй - точно динамиката от промпта.
    def _std_anom(series):
        if not series or len(set(series) & set(dates)) < int(0.5 * len(dates)):
            return None, None
        Q = np.array([series.get(d, np.nan) for d in dates], dtype=float)
        ok = ~np.isnan(Q)
        if ok.sum() < 0.5 * len(Q):
            return None, None
        xi = np.arange(len(Q));
        Q = np.interp(xi, xi[ok], Q[ok])
        doyv = np.array([d.timetuple().tm_yday for d in dates])
        dmean = {}
        for dd in range(1, 367):
            sel = Q[doyv == dd]
            if len(sel):
                dmean[dd] = float(np.mean(sel))
        qm = float(np.mean(Q))
        base = np.array([dmean.get(int(x), qm) for x in doyv])
        ga = Q - base
        sd = float(np.std(ga, ddof=1)) or 1.0
        return ga / sd, (series, dmean, qm, sd)

    gf = None
    gf_ctx = None
    wave = None  # списък лагнати upstream серии (изпреварващи регресори)
    wave_ctx = []  # [(name, T, series, dmean, qm, sd)] - за живата прогноза
    if GLOFAS_ENABLE:
        cur_year = dt.date.today().year
        need_years = sorted(set(d.year for d in dates) | {cur_year, cur_year - 1})
        pts = GLOFAS_POINTS if GLOFAS_WAVE_ENABLE else [("Kozloduy", KOZLODUY_LAT, KOZLODUY_LON, 704)]
        wave_list = []
        for (name, plat, plon, pkm) in pts:
            cpath = GLOFAS_CACHE if name.lower() == "kozloduy" else os.path.join(SYS_ARCH_DIR, "glofas_%s.csv" % name)
            series = glofas_fetch(need_years, plat, plon, cpath, name)
            anomZ, ctx = _std_anom(series)
            if anomZ is None:
                continue
            if name.lower() == "kozloduy":
                gf = anomZ
                gf_ctx = ctx
                print(" [GloFAS] Козлодуй (синхронен отток) - включен, %d дни." % len(series))
            else:
                n0 = len(anomZ)
                bestL, bestC = 0, 0.0
                for L in range(1, GLOFAS_MAX_LAG + 1):
                    a = anomZ[:n0 - L];
                    b = anom[L:]
                    if len(a) < 60:
                        continue
                    c = float(np.corrcoef(a, b)[0, 1])
                    if abs(c) > abs(bestC):
                        bestC, bestL = c, L
                if bestL >= 1 and abs(bestC) >= GLOFAS_MIN_ABSCORR:
                    # Пазим СУРОВАТА аномалия + времето на добягване T. Лагът се прилага
                    # по хоризонт в build_features_exog (arr[i+h-T]), не предварително.
                    wave_list.append((anomZ, bestL))
                    s0, dm0, qm0, sd0 = ctx
                    wave_ctx.append((name, bestL, s0, dm0, qm0, sd0))
                    print(" [Вълна]  %s km %d: Време на добягване %2d дни, корелация %+.2f"
                          % (name, pkm, bestL, bestC))
        if wave_list:
            wave = wave_list
        if gf is None and not wave:
            print(" [GloFAS] Недостатъчно данни - без отток и без проследяване на вълната.")

    # ---------------- Метео валеж над водосбора (изпреварващ сигнал) ----------------
    meteo = None
    meteo_ctx = None
    if METEO_ENABLE:
        precip = fetch_meteo_precip(dates[0] - dt.timedelta(days=max(METEO_LAGS) + 1),
                                    dt.date.today())
        if precip and len(set(precip) & set(dates)) >= int(0.3 * len(dates)):
            chans, ctx = [], []
            for lag in METEO_LAGS:
                raw = np.array([meteo_window_sum(precip, d, lag) for d in dates], dtype=float)
                ok = ~np.isnan(raw)
                if ok.sum() < 0.3 * len(raw):
                    continue
                mu = float(np.nanmean(raw))
                raw[~ok] = mu  # липсващите -> неутрални
                sd = float(np.nanstd(raw, ddof=1)) or 1.0
                chans.append((raw - mu) / sd)
                ctx.append((lag, mu, sd))
            if chans:
                meteo = chans
                meteo_ctx = (precip, ctx)
                print(" [Метео]  Включен като регресор - %d канала валеж." % len(chans))
        if meteo is None:
            print(" [Метео]  Недостатъчно данни - продължавам без метео регресор.")

    # ---------------- Кросвалидация на ридж-параметъра λ ----------------
    # Избираме λ с минимален среден out-of-sample RMSE по хоризонти 1..7 върху
    # бектеста, вместо ръчната константа. Персистентността rho се фиксира отделно.
    global RIDGE_LAMBDA
    if CV_RIDGE:
        idx0 = {d: i for i, d in enumerate(dates)}
        n0 = len(dates)
        split0 = max(1, n0 - BACKTEST_DAYS)

        def _persist0(a_from, a_to):
            den = float(np.dot(a_from, a_from))
            return float(np.dot(a_to, a_from) / den) if den > 0 else 0.0

        best_lam, best_score = RIDGE_LAMBDA, None
        for lam in RIDGE_GRID:
            sq, cnt = 0.0, 0
            for h in range(1, 8):
                tr = [i for i in range(1, split0) if dates[i] + dt.timedelta(days=h) in idx0]
                if len(tr) < 20:
                    continue
                a_i = np.array([anom[i] for i in tr])
                a_ih = np.array([anom[idx0[dates[i] + dt.timedelta(days=h)]] for i in tr])
                rb = _persist0(a_i, a_ih)
                Xtr = np.array([build_features_exog(i, anom, La, Oa, up_anoms, gf, meteo, wave, h) for i in tr])
                ytr = a_ih - rb * a_i
                cf = _ridge(Xtr, ytr, lam)
                for i in range(split0, n0):
                    dd = dates[i] + dt.timedelta(days=h)
                    if dd in idx0:
                        ah = rb * anom[i] + np.array(
                            build_features_exog(i, anom, La, Oa, up_anoms, gf, meteo, wave, h)) @ cf
                        r = anom[idx0[dd]] - ah
                        sq += r * r
                        cnt += 1
            if cnt:
                score = (sq / cnt) ** 0.5
                if best_score is None or score < best_score:
                    best_score, best_lam = score, lam
        RIDGE_LAMBDA = best_lam
        print(" [CV]     Избран ридж-параметър λ=%.2f (среден RMSE H1..7=%.1f см)."
              % (RIDGE_LAMBDA, (best_score or 0) * 100))

    # AR(1) - за информация в мета-данните
    a0, a1 = anom[:-1], anom[1:]
    rho = float(np.corrcoef(a0, a1)[0, 1])
    print("AR(1) Персистентност rho=%.3f" % rho)

    idx = {d: i for i, d in enumerate(dates)}
    n = len(dates)
    split = max(1, n - BACKTEST_DAYS)

    # ---------------- Обучение по хоризонт + честен бектест ----------------
    coef_full = {}  # коефициенти върху ЦЕЛИЯ ред (за реалната прогноза)
    sigma_h = {}  # σ от бектеста върху ВСИЧКИ дни (средногодишно)
    sigma_h_calm = {}  # σ само в спокоен режим (застой/маловодие - като сега)
    bias_calm = {}  # средна склонност (над/под-предсказване) в спокоен режим
    metrics = []
    errs = {h: [] for h in range(1, 15)}
    var_obs = np.var(E[split:], ddof=1)

    # Дневна волатилност: стандартно откл. на последните 5 денонощни промени (в m).
    _dchg = np.full(n, np.nan)
    for i in range(1, n):
        if (dates[i] - dates[i - 1]).days == 1:
            _dchg[i] = E[i] - E[i - 1]
    volat = np.full(n, np.nan)
    for i in range(5, n):
        w = _dchg[i - 4:i + 1]
        if not np.isnan(w).any():
            volat[i] = float(np.std(w))
    # VOL_CALM е глобална константа (виж горе) - прагът за "спокоен" режим.

    rho_h_full = {}  # измерена персистентност на аномалията за всеки хоризонт
    exo_sd = {}  # стандартно откл. на екзогенния член (за физически предпазител)

    def _persist(a_from, a_to):
        # LS наклон през нулата: каква част от аномалията остава след h дни.
        denom = float(np.dot(a_from, a_from))
        return float(np.dot(a_to, a_from) / denom) if denom > 0 else 0.0

    for h in range(1, 15):
        # обучаваща извадка (само преди сплита) за честен out-of-sample бектест
        tr = [i for i in range(1, split) if dates[i] + dt.timedelta(days=h) in idx]
        a_i = np.array([anom[i] for i in tr])
        a_ih = np.array([anom[idx[dates[i] + dt.timedelta(days=h)]] for i in tr])
        rho_bt = _persist(a_i, a_ih)  # собствена персистентност
        Xtr = np.array([build_features_exog(i, anom, La, Oa, up_anoms, gf, meteo, wave, h) for i in tr])
        ytr = a_ih - rho_bt * a_i  # цел: само екзогенният остатък
        coef_bt = _ridge(Xtr, ytr, RIDGE_LAMBDA)

        # бектест върху последните BACKTEST_DAYS дни (общо и само в спокоен режим)
        e, e_calm = [], []
        for i in range(split, n):
            dd = dates[i] + dt.timedelta(days=h)
            if dd in idx:
                a_hat = rho_bt * anom[i] + np.array(
                    build_features_exog(i, anom, La, Oa, up_anoms, gf, meteo, wave, h)) @ coef_bt
                r = anom[idx[dd]] - a_hat  # грешка по кота (климатологията се съкращава)
                e.append(r)
                if not np.isnan(volat[i]) and volat[i] <= VOL_CALM:
                    e_calm.append(r)
        e = np.array(e)
        errs[h] = e
        sigma_h[h] = float(np.std(e, ddof=1))
        sigma_h_calm[h] = float(np.std(e_calm, ddof=1)) if len(e_calm) >= 10 else sigma_h[h]
        # средна склонность в спокоен режим (r = реално - прогноза); ако е
        # отрицателна, моделът над-предсказва и я ползваме за корекция на Ден 1.
        bias_calm[h] = float(np.mean(e_calm)) if len(e_calm) >= 10 else 0.0

        # персистентност + коефициенти върху целия ред за реалната прогноза
        trf = [i for i in range(1, n) if dates[i] + dt.timedelta(days=h) in idx]
        a_if = np.array([anom[i] for i in trf])
        a_ihf = np.array([anom[idx[dates[i] + dt.timedelta(days=h)]] for i in trf])
        rho_h_full[h] = _persist(a_if, a_ihf)
        Xf = np.array([build_features_exog(i, anom, La, Oa, up_anoms, gf, meteo, wave, h) for i in trf])
        yf = a_ihf - rho_h_full[h] * a_if
        coef_full[h] = _ridge(Xf, yf, RIDGE_LAMBDA)
        # разпределение на екзогенния член върху архива - за доверителна област
        exo_arch = Xf @ coef_full[h]
        exo_sd[h] = float(np.std(exo_arch, ddof=1)) if len(exo_arch) > 2 else 0.0

    print("\nБектест по хоризонт (1..14 дни):")
    for h in range(1, 15):
        e = errs[h]
        rmse = float(np.sqrt(np.mean(e ** 2)))
        mae = float(np.mean(np.abs(e)))
        nse = float(1 - np.mean(e ** 2) / var_obs)
        metrics.append((h, round(rmse * 100, 1), round(mae * 100, 1), round(nse, 3)))
        print("   H+%-2d   RMSE=%5.1f cm   MAE=%5.1f cm   NSE=%5.3f" % (h, rmse * 100, mae * 100, nse))
    # Запис на вече изчислените числа за надзорника M5 (долна граница на пояса). Само запис,
    # изчисленията на модела не се променят.
    try:
        pd.DataFrame(metrics, columns=["h", "rmse_cm", "mae_cm", "nse"]).assign(
            zapisano=dt.datetime.now().strftime("%Y-%m-%d %H:%M")).to_csv(
            os.path.join(SYS_ARCH_DIR, "m3_bektest_rmse.csv"), index=False)
    except Exception as _e:
        print(" [Бектест] Неуспешен запис на m3_bektest_rmse.csv: %s" % _e)

    print(" Само в СПОКОЕН режим (застой/маловодие): Ден 1: σ ≈ %.1fсм, Ден 3: σ ≈ %.1fсм."
          % (sigma_h_calm[1] * 100, sigma_h_calm[3] * 100))

    d_now = dt.date.today()

    # ---------------- Хистограма 5 години назад (както преди) ----------------
    hist_years, hist_values = [], []
    date_map = dict(zip(dates, E))
    available_years = sorted(list(set(d.year for d in dates)))[-5:]
    for y in available_years:
        match_date = dt.date(y, d_now.month, d_now.day)
        if match_date in date_map:
            hist_years.append(y)
            hist_values.append(date_map[match_date])

    # ---------------- Автоматично сваляне на ДНЕШНИТЕ реални нива ----------------
    live = fetch_iappd_live() or {}
    rhmz = fetch_rhmz_live() or {}

    def live_level(name):
        if LIVE_OVERRIDE.get(name) is not None:
            return LIVE_OVERRIDE[name]
        if name in live and live[name].get("level") is not None:
            return live[name]["level"]
        return None

    src_mode = "автоматично (живи Лом+Оряхово, ИАППД)"
    Lc_now = clim_predict([d_now], betaL, t0)[0]
    Oc_now = clim_predict([d_now], betaO, t0)[0]
    Ec_now = clim_predict([d_now], beta, t0)[0]

    lom_now = live_level("Лом")
    ory_now = live_level("Оряхово")
    koz_now = live_level("Козлодуй")  # само за информация/крос-проверка

    E_hist_min, E_hist_max = float(np.min(E)), float(np.max(E))

    def _plausible_cm(v):
        return isinstance(v, (int, float)) and -600 <= v <= 900

    # Котвата е на СЪЩИЯ датум като историята - реконструкция от живите Лом+Оряхово.
    # Реалният водомер на Козлодуй е на друга (непубликувана) нула. Затова нулата му
    # се КАЛИБРИРА от натрупани съвпадащи дни: koz_zero = median(E_реконструкция - koz/100).
    # Докато няма достатъчно дни (MIN_ANCHOR_DAYS) с малък разброс, абсолютната кота
    # остава реконструкцията, а реалният водомер храни само режима и моментума (те
    # НЕ зависят от нулата). Така не въвеждаме непроверено отместване на котата.
    E_now = None
    live_ok = False
    anchor_inflate = 1.0
    anchor_mode = "Реконструкция Лом-Оряхово"
    _E_recon = None

    koz_zero = None
    _lc_cal = read_live_cache()
    _pairs = [(v["E"], v["koz"]) for v in _lc_cal.values()
              if v.get("E") == v.get("E") and v.get("koz") == v.get("koz")]
    if len(_pairs) >= MIN_ANCHOR_DAYS:
        _diffs = np.array([Ei - ki / 100.0 for (Ei, ki) in _pairs])
        if float(np.std(_diffs, ddof=1)) <= ANCHOR_MAX_SD:
            koz_zero = float(np.median(_diffs))

    if _plausible_cm(lom_now) and _plausible_cm(ory_now):
        cand = wL * (kota_L + lom_now / 100.0) + wO * (kota_O + ory_now / 100.0)
        dev = abs(cand - Ec_now)
        # Мек филтър: приемаме, стига да е в историческия диапазон. При голямо
        # отклонение от климатологията НЕ отхвърляме към нормата (това криеше
        # екстремумите), а разширяваме доверителния пояс за деня.
        if E_hist_min - 1.5 <= cand <= E_hist_max + 1.5:
            if dev > SOFT_ANCHOR_HI:
                anchor_inflate = SOFT_ANCHOR_INFLATE ** 2
            elif dev > SOFT_ANCHOR_LO:
                anchor_inflate = SOFT_ANCHOR_INFLATE
            E_now = cand
            _E_recon = cand
            La_now = (kota_L + lom_now / 100.0) - Lc_now
            Oa_now = (kota_O + ory_now / 100.0) - Oc_now
            live_ok = True
            # Калибрирана абсолютна котва по реалния водомер - само ако нулата е
            # надеждно калибрирана И има днешен реален отчет на Козлодуй.
            if koz_zero is not None and _plausible_cm(koz_now):
                E_koz = koz_zero + koz_now / 100.0
                if E_hist_min - 1.5 <= E_koz <= E_hist_max + 1.5:
                    E_now = E_koz
                    anchor_mode = "Реален водомер Козлодуй (калибрирана нула %.2f m)" % koz_zero

    if E_now is None:
        # ПОПРАВКА 19.12.2026 (одобрена): без живи нива M3 спира с грешка, вместо да ползва
        # климатологията (на 19.12 даде 24.55 m при реални около 22.6 m). run_all.py спира всичко,
        # затова в дневниците не влиза невалидна прогноза.
        print("\n [СТОП] Няма валидни живи нива за Лом/Оряхово (ИАППД не отговаря или няма данни).")
        print("        Прогнозата НЕ е изчислена и НЕ е записана в дневниците. Пуснете отново по-късно.")
        print("        Ръчно: въведете днешните Лом и Оряхово (см) в LIVE_OVERRIDE.")
        sys.exit(2)

    anom_now = E_now - Ec_now

    # днешни аномалии на изпреварващите станции. Признакът е ДНЕШЕН - ако няма
    # жива стойност за днес, той е неутрален (0), а НЕ стара архивна стойност
    # (иначе екзогенният двигател лъже с остарял сигнал).
    up_now = []
    for (name, kota_u, ser_u, betaU) in up_meta:
        lvl = live_level(name)
        if lvl is not None:
            Uc_now = clim_predict([d_now], betaU, t0)[0]
            up_now.append((kota_u + lvl / 100.0) - Uc_now)
        else:
            up_now.append(0.0)

    # днешна стойност на GloFAS оттока - само ако е близка до днес (до 3 дни).
    # По-стара стойност не отразява днешното състояние, затова е неутрална.
    gf_now_terms = []
    if gf is not None and gf_ctx is not None:
        gf_series_c, doy_mean_c, qmean_c, gstd_c = gf_ctx
        recent = [d for d in gf_series_c if d <= d_now]
        if recent and (d_now - max(recent)).days <= 3:
            dd = max(recent)
            base_now = doy_mean_c.get(d_now.timetuple().tm_yday, qmean_c)
            gf_now_terms = [(gf_series_c[dd] - base_now) / gstd_c, 0.0]
        else:
            gf_now_terms = [0.0, 0.0]

    # 24ч инерция на живо: от дневния кеш (вчерашния пуск). Ако има вчерашен
    # запис - реална промяна; иначе 0 (само при първия пуск). Пишем днешния запис.
    # Денонощен моментум на живо. Приоритет: реалният водомер на Козлодуй (пряко
    # измерена промяна, инвариантна на нулата на станцията). Ако липсва - реконструкция
    # от 24ч промените на Лом/Оряхово, а като резерва - разлика спрямо вчерашния кеш.
    mom = [0.0, 0.0, 0.0]
    recent_dchg = []
    if live_ok:
        d24L = live.get("Лом", {}).get("d24") if isinstance(live.get("Лом"), dict) else None
        d24O = live.get("Оряхово", {}).get("d24") if isinstance(live.get("Оряхово"), dict) else None
        koz_d24 = live.get("Козлодуй", {}).get("d24") if isinstance(live.get("Козлодуй"), dict) else None
        if d24L is not None and d24O is not None:
            dLa, dOa = d24L / 100.0, d24O / 100.0  # 24ч промяна от таблото
            raw = [wL * dLa + wO * dOa, dLa, dOa]
            if max(abs(x) for x in raw) <= 0.6:
                mom = raw
        else:
            _lc = read_live_cache()  # резерва: вчерашния пуск
            yst = (d_now - dt.timedelta(days=1)).isoformat()
            if yst in _lc and _lc[yst].get("anom") == _lc[yst].get("anom"):
                p = _lc[yst]
                raw = [anom_now - p["anom"], La_now - p["La"], Oa_now - p["Oa"]]
                if max(abs(x) for x in raw) <= 0.5:
                    mom = raw
        # Реалният водомер на Козлодуй има предимство за собствения му моментум (Ден 1),
        # защото е пряко измерване на самата кота Козлодуй, не реконструкция.
        if koz_d24 is not None and abs(koz_d24) <= 60:
            mom[0] = koz_d24 / 100.0
        # Устойчив режим: събираме наличните денонощни промени (кеш + днес).
        _lc2 = read_live_cache()
        _Es = [_lc2[k]["E"] for k in sorted(_lc2.keys()) if _lc2[k].get("E") == _lc2[k].get("E")]
        for a_, b_ in zip(_Es[:-1], _Es[1:]):
            recent_dchg.append(abs(b_ - a_))
        if abs(mom[0]) > 1e-9:
            recent_dchg.append(abs(mom[0]))
        # Запис на днешния ред (реконструкция + реален водомер) за бъдеща калибровка на нулата.
        _lc2[d_now.isoformat()] = {"anom": float(anom_now), "La": float(La_now), "Oa": float(Oa_now),
                                   "E": float(_E_recon) if _E_recon is not None else float("nan"),
                                   "koz": float(koz_now) if _plausible_cm(koz_now) else float("nan")}
        write_live_cache(_lc2)

    # Метео стойности за днес (натрупан валеж за всеки прозорец, стандартизиран).
    meteo_now_terms = []
    if meteo is not None and meteo_ctx is not None:
        precip_c, ctx_c = meteo_ctx
        for (lag, mu, sd) in ctx_c:
            rawm = meteo_window_sum(precip_c, d_now, lag)
            meteo_now_terms.append(((rawm - mu) / sd) if rawm == rawm else 0.0)

    # Стойностите на ВЪЛНАТА се смятат ПО ХОРИЗОНТ (виж _wave_now_vec по-долу), затова
    # тук феат_today е само СТАТИЧНАТА част (без вълната). Вълновата част се долепя в _exo.
    # Последната налична дата за всяка горна точка (край на оттока ѝ) - за плавно
    # заглъхване отвъд нея, вместо рязък отвес до нула.
    _wave_last = [max(s0) if s0 else None for (_n, _T, s0, _dm, _qm, _sd) in wave_ctx]

    def _wave_now_vec(hh):
        v = []
        for i, (name, T, s0, dm0, qm0, sd0) in enumerate(wave_ctx):
            dtarget = d_now + dt.timedelta(days=hh - T)  # отток, който ще стигне тук на ден hh
            val = 0.0
            if s0:
                cand = [d for d in s0 if abs((d - dtarget).days) <= 3]
                if cand:
                    dd = min(cand, key=lambda d: abs((d - dtarget).days))
                    base = dm0.get(dtarget.timetuple().tm_yday, qm0)
                    val = (s0[dd] - base) / sd0
                else:
                    # Няма отток за целевата дата. Ако тя е СЛЕД края на наличните данни
                    # (нямаме бъдещ отток за тази горна точка), не режем рязко до нула -
                    # това прави изкуствен отвес в прогнозата. Вместо това последната
                    # известна аномалия заглъхва плавно (рецесия) към нулата.
                    last_d = _wave_last[i]
                    if last_d is not None and dtarget > last_d:
                        base = dm0.get(last_d.timetuple().tm_yday, qm0)
                        last_anom = (s0[last_d] - base) / sd0
                        val = last_anom * (WAVE_DECAY ** (dtarget - last_d).days)
            v.append(val)
        return np.array(v, dtype=float)

    # Днешни СТАТИЧНИ екзогенни признаци (в СЪЩИЯ ред като build_features_exog, без вълната).
    up_lead_now = [u - anom_now for u in up_now]
    feat_static = np.array([1.0, La_now - Oa_now] + mom
                           + up_lead_now + gf_now_terms + meteo_now_terms)

    # Режим СЕГА: устойчив - по МЕДИАНАТА на наличните денонощни промени (не по едно
    # число). Реалният водомер на Козлодуй и живият кеш дават физическото измерване.
    if recent_dchg:
        vol_now = float(np.median(recent_dchg))
    elif any(abs(x) > 1e-9 for x in mom):
        vol_now = abs(mom[0])
    else:
        vol_now = None
    calm_now = (vol_now is not None and vol_now <= VOL_CALM)
    # ПОПРАВКА 07.12.2026 (одобрена): старото правило ползваше медианата на всички денонощни
    # промени в кеша (над 3 месеца), затова почти винаги излизаше „спокойно“, дори при -34 см
    # за ден. Сега режимът е по водомера Козлодуй: движение при поне REG_D1_CM за 1 ден или
    # поне REG_D3_CM за 3 дни. При движение двигателите на модела не се потискат.
    _rk = read_live_cache() if live_ok else {}
    _k0 = koz_now if (live_ok and _plausible_cm(koz_now)) else float("nan")
    _k3 = _rk.get((d_now - dt.timedelta(days=3)).isoformat(), {}).get("koz", float("nan"))
    # ПОПРАВКА 13.12.2026 (одобрена): ако денят преди 3 дни липсва в кеша (пропуснато пускане),
    # се попълва по права линия между съседните два дни, както в M4v2. Само за един липсващ ден.
    if not (_k3 == _k3):
        _ka = _rk.get((d_now - dt.timedelta(days=4)).isoformat(), {}).get("koz", float("nan"))
        _kb = _rk.get((d_now - dt.timedelta(days=2)).isoformat(), {}).get("koz", float("nan"))
        if _ka == _ka and _kb == _kb:
            _k3 = 0.5 * (_ka + _kb)
    # ПОПРАВКА 12.12.2026 (одобрена): еднодневната промяна е по водомера (днес минус вчера от
    # кеша), а не по моментума на модела. Моментумът остава само резервен вариант, ако липсва вчера.
    _k1 = _rk.get((d_now - dt.timedelta(days=1)).isoformat(), {}).get("koz", float("nan"))
    if _k0 == _k0 and _k1 == _k1:
        reg_d1 = _k0 - _k1
    else:
        reg_d1 = mom[0] * 100.0 if abs(mom[0]) > 1e-9 else 0.0
    reg_d3 = (_k0 - _k3) if (_k0 == _k0 and _k3 == _k3) else float("nan")
    calm_now = (abs(reg_d1) < REG_D1_CM) and not (reg_d3 == reg_d3 and abs(reg_d3) >= REG_D3_CM)
    if not calm_now and vol_now is not None:
        vol_now = max(vol_now, VOL_CALM)
    # Ефективно σ: базовото (спокоен/бурен режим) × коефициент за съмнителна котва (мек филтър).
    _base_sig = sigma_h_calm if calm_now else sigma_h
    sig_h = {h: _base_sig[h] * anchor_inflate for h in range(1, 15)}
    if calm_now:
        print("\n - Режим: Спокойно (ЗАСТОЙ/МАЛОВОДИЕ) - доверителният интервал е стеснен за този режим.")
    if anchor_inflate > 1.0:
        print(" [Котва]  Живата кота се отклонява силно от климатологията - поясът е разширен ×%.2f." % anchor_inflate)

    src_header = f"Бюлетин ИАППД ({d_now.strftime('%d.%m.%Y')})"
    src = f"Бюлетин ИАППД ({d_now.strftime('%d.%m.%Y')}) - bNN'{d_now.strftime('%y')}"

    hist_years.append(d_now.year)
    hist_values.append(E_now)

    # Точкова прогноза (една логика за двата режима):
    #   кота(h) = климатология(h) + rho_h · днешна_аномалия + регресия_на_двигателите(h)
    # rho_h идва от архива (колко от отклонението остава), затова няма фалшива
    # реверсия към нормата; регресията добавя реалния екзогенен сигнал.
    # Физически предпазител: екзогенният член се ограничава до EXO_CAP стандартни
    # отклонения от архивното си разпределение, за да не може надут жив вход
    # (напр. скок в GloFAS) да отвлече прогнозата.
    EXO_CAP = 2.5

    def _feat_h(h):
        # Пълният днешен вектор за хоризонт h: статична част + вълнова част по хоризонт.
        return np.concatenate([feat_static, _wave_now_vec(h)]) if wave_ctx else feat_static

    # Наблюдаван моментум на реалния водомер (м/ден). В застой моделът го следва,
    # защото при екстремно маловодие GloFAS/вълната често надценяват водата.
    _m_obs = float(mom[0]) if (mom is not None and len(mom) > 0) else 0.0
    # ИЗГЛАДЕН ЗНАКОВ МОМЕНТУМ (точка 1). Посоката за далечния хоризонт се взема от
    # плавния многодневен наклон, а не от едно денонощие. Едно денонощие е шумно и обръща
    # цялата прогноза при колебание от два сантиметра. Тук е средното на знаковите дневни
    # промени на реконструираната кота от последните MOM_SMOOTH_DAYS дни, в метри на ден.
    _m_smooth = _m_obs
    try:
        _lc_s = read_live_cache()
        _Eseq = [_lc_s[k]["E"] for k in sorted(_lc_s.keys()) if _lc_s[k].get("E") == _lc_s[k].get("E")]
        _sdiffs = [b_ - a_ for a_, b_ in zip(_Eseq[:-1], _Eseq[1:])]
        if len(_sdiffs) >= 2:
            _m_smooth = float(np.mean(_sdiffs[-MOM_SMOOTH_DAYS:]))
    except Exception:
        _m_smooth = _m_obs

    def _exo(h):
        val = float(_feat_h(h) @ coef_full[h])
        # РЕЖИМНО ДОВЕРИЕ (плавно, точка 2). Множителят действа ВИНАГИ и е 1.0 при
        # раздвижена река, затова няма скок на границата на режима. При застой пада с
        # квадрата на неподвижността и приносът на външните двигатели клони към нула.
        if vol_now is not None:
            s = (min(1.0, vol_now / VOL_CALM)) ** 2
            val *= s
            # ПЛАВЕН ГЕЙТ ЗА НЕСЪГЛАСИЕ (точка 1): само при потиснат режим (застой), ако външният
            # сигнал сочи обратно на ИЗГЛАДЕНИЯ наклон на реката, доверието му спада непрекъснато
            # от 1 при нулев наклон до EXO_DISAGREE при силно несъгласие. През нулата няма скок.
            if s < 1.0 and (val * _m_smooth) < 0.0:
                w = EXO_DISAGREE + (1.0 - EXO_DISAGREE) * float(np.exp(-abs(_m_smooth) / MOM_SCALE))
                val *= w
        cap = EXO_CAP * exo_sd[h]
        if cap > 0:
            val = max(-cap, min(cap, val))
        return val

    # ОФИЦИАЛНА ПРОГНОЗА НА ИАППД за Оряхово (една от двете котвени станции). Тя
    # определя 60% от котата на Козлодуй (теглото ѝ) и идва от самата агенция, затова
    # където е налична, заменя собствената екстраполация на модела за частта на Оряхово.
    ory_fc = fetch_appd_forecast("Оряхово") if live_ok else {}
    # САНИТАРНА ПРОВЕРКА на прочетената официална прогноза. Четенето на чужда HTML
    # страница е крехко и може да върне разбъркани числа (друга колона/станция).
    # Приемаме прогнозата само ако е физически правдоподобна: първата стойност е
    # близо до живата Оряхово и поредицата е гладка (реката не скача с метър за ден).
    if ory_fc and _plausible_cm(ory_now):
        _vals = [ory_fc[d] for d in sorted(ory_fc)]
        # Допустима разлика: 40 см + 2 x днешната промяна на водомера Козлодуй за денонощие.
        # Преди 07:00 живото ниво на Оряхово е от предния ден, а бюлетинът започва от утре.
        # При бърза вълна двата дни разлика законно надхвърлят 40 см (22.11.2026: +32 см/ден).
        # Козлодуй е автоматична станция (през 15 минути), затова промяната му е прясна.
        _kd = None
        try:
            _kl = live.get("Козлодуй")
            _kd = _kl.get("d24") if isinstance(_kl, dict) else None
            if _kd is None and _plausible_cm(koz_now):
                _prev = read_live_cache().get((d_now - dt.timedelta(days=1)).isoformat(), {}).get("koz")
                if _prev is not None and _prev == _prev:
                    _kd = koz_now - _prev
        except Exception:
            _kd = None
        _tol = 40.0 + 2.0 * min(abs(_kd), 60.0) if (_kd is not None and _kd == _kd) else 40.0
        _near = abs(_vals[0] - ory_now) <= _tol
        # Праг 80 см/ден: над историческия максимум на дневна промяна в Оряхово (78 см, 2020-2024).
        # Старият праг 25 см изхвърляше официалната прогноза точно при идваща вълна.
        _smooth = all(abs(_vals[i + 1] - _vals[i]) <= 80 for i in range(len(_vals) - 1))
        _inrange = all(-900 <= v <= 900 for v in _vals)
        if not (_near and _smooth and _inrange):
            print(" [ИАППД]  Прочетената прогноза за Оряхово е несъвместима с живото ниво -")
            print("          първа стойност %s см, живо ниво %s см, допустима разлика %.0f см." % (_vals[0], ory_now, _tol))
            print("          пренебрегвам я (вероятно грешно разчитане на страницата).")
            ory_fc = {}
    if ory_fc:
        print(" [ИАППД] Официална прогноза за Оряхово за %d дни напред." % len(ory_fc))
        # Очакван режим по бюлетина (поправка 07.12): промяна за Оряхово от ден 1 до ден 4.
        _bd = sorted(ory_fc)
        if calm_now and len(_bd) >= 4 and abs(ory_fc[_bd[3]] - ory_fc[_bd[0]]) >= REG_D3_CM:
            calm_now = False
            if vol_now is not None:
                vol_now = max(vol_now, VOL_CALM)
            sig_h = {h: sigma_h[h] * anchor_inflate for h in range(1, 15)}
            print(" [Режим]  Бюлетинът очаква %+.0f см за 3 дни при Оряхово - режимът е ДВИЖЕНИЕ."
                  % (ory_fc[_bd[3]] - ory_fc[_bd[0]]))
    _L_now_abs = (kota_L + lom_now / 100.0) if (live_ok and _plausible_cm(lom_now)) else None
    _O_now_abs = (kota_O + ory_now / 100.0) if (live_ok and _plausible_cm(ory_now)) else None
    _climL0 = clim_predict([d_now], betaL, t0)[0]

    # Последен хоризонт, покрит от официалната прогноза на Оряхово.
    _h_off_max = 0
    if ory_fc and _O_now_abs is not None and _L_now_abs is not None:
        _covered = [hh for hh in range(1, 15)
                    if (d_now + dt.timedelta(days=hh)) in ory_fc]
        _h_off_max = max(_covered) if _covered else 0

    # ---------------- ФИЗИЧЕСКА ОСНОВА ЗА ДАЛЕЧНИЯ ХОРИЗОНТ (Open-Meteo Flood, GloFAS) ----------------
    # За дните СЛЕД официалната котва основата вече е ПРОГНОЗНИЯТ отток за Козлодуй,
    # превърнат в промяна на котата през връзка кота = a + b*ln(отток). b се калибрира
    # върху общите минали дни, минал прогнозен отток срещу реалната кота от живия кеш.
    # Това е физическа основа, водата която идва, вместо сляпа рецесия към нормата.
    # Защитено: при грешка в тегленето или R2 под праг, физиката тихо се изключва.
    PHYS_R2_MIN = 0.40
    PHYS_OK = False
    PHYS_A = 0.0
    PHYS_B = 0.0
    PHYS_R2 = 0.0
    PHYS_Q = {}
    _today = d_now.date() if isinstance(d_now, dt.datetime) else d_now
    try:
        import json as _json
        import urllib.parse as _uparse
        import urllib.request as _ureq
        _pp = {"latitude": 43.79, "longitude": 23.77,
               "daily": "river_discharge", "forecast_days": 16, "past_days": 92}
        _url = "https://flood-api.open-meteo.com/v1/flood?" + _uparse.urlencode(_pp)
        _rq = _ureq.Request(_url, headers={"User-Agent": "danube-model"})
        with _ureq.urlopen(_rq, timeout=30) as _r:
            _dj = _json.loads(_r.read().decode("utf-8"))
        _dd_ = _dj.get("daily", {})
        for _t, _q in zip(_dd_.get("time", []), _dd_.get("river_discharge", [])):
            try:
                _dk = dt.date.fromisoformat(_t)
            except Exception:
                _dk = None
            if _dk is not None and _q is not None and _q > 0:
                PHYS_Q[_dk] = float(_q)
        _pairs = []
        try:
            import csv as _csv
            with open(LIVE_CACHE, newline="", encoding="utf-8") as _f:
                _rows = [r for r in _csv.reader(_f) if r]
            _hdr = _rows[0]
            _i_date = _hdr.index("date") if "date" in _hdr else 0
            _i_koz = _hdr.index("koz") if "koz" in _hdr else (len(_hdr) - 1)
            for _r in _rows[1:]:
                if _i_date >= len(_r) or _i_koz >= len(_r):
                    continue
                _s = str(_r[_i_date]).strip()[:10]
                _dk = None
                for _fmt in ("%Y-%m-%d", "%d.%m.%Y", "%Y/%m/%d"):
                    try:
                        _dk = dt.datetime.strptime(_s, _fmt).date()
                        break
                    except Exception:
                        pass
                try:
                    _kz = float(str(_r[_i_koz]).replace(",", "."))
                except Exception:
                    _kz = None
                if _dk is not None and _kz is not None and _dk in PHYS_Q:
                    _pairs.append((float(np.log(PHYS_Q[_dk])), _kz))
        except Exception:
            _pairs = []
        if len(_pairs) >= 20:
            _n = len(_pairs)
            _mx = sum(x for x, _ in _pairs) / _n
            _my = sum(y for _, y in _pairs) / _n
            _sxx = sum((x - _mx) ** 2 for x, _ in _pairs)
            _sxy = sum((x - _mx) * (y - _my) for x, y in _pairs)
            if _sxx > 0:
                PHYS_B = _sxy / _sxx
                _a = _my - PHYS_B * _mx
                _ssres = sum((y - (_a + PHYS_B * x)) ** 2 for x, y in _pairs)
                _sstot = sum((y - _my) ** 2 for _, y in _pairs)
                _r2 = (1.0 - _ssres / _sstot) if _sstot > 0 else 0.0
                if _r2 >= PHYS_R2_MIN and (_today in PHYS_Q):
                    PHYS_OK = True
                    PHYS_A = _a
                    PHYS_R2 = _r2
                    print(" [Физика] Прогнозен отток (Open-Meteo): кота = a + %.2f*ln(отток), R2 = %.3f, %d дни."
                          % (PHYS_B, _r2, _n))
                    print("          Основа за далечния хоризонт: реалната идваща вода, не рецесия.")
                else:
                    print(" [Физика] ИЗКЛЮЧЕНА: R2 = %.3f под праг %.2f или липсва днешен отток." % (_r2, PHYS_R2_MIN))
            else:
                print(" [Физика] ИЗКЛЮЧЕНА: няма промяна в оттока за калибровка.")
        else:
            print(" [Физика] ИЗКЛЮЧЕНА: само %d съвпаднали дни, трябват поне 20." % len(_pairs))
    except Exception as _e:
        print(" [Физика] Прогнозният отток е недостъпен (%s) - връщам предишното поведение." % type(_e).__name__)

    def _phys_delta_m(h_from, h_to):
        # Физическа промяна на котата в МЕТРИ между два хоризонта, от прогнозния отток.
        _q1 = PHYS_Q.get(_today + dt.timedelta(days=h_from))
        _q2 = PHYS_Q.get(_today + dt.timedelta(days=h_to))
        if not _q1 or not _q2 or _q1 <= 0 or _q2 <= 0:
            return None
        return (PHYS_B / 100.0) * float(np.log(_q2) - np.log(_q1))

    _em_cache = {}

    def _emodel(h):
        # Чисто моделна кота: климатология + аномалия + връщане към нормата +
        # външни фактори. Връщането се потиска в спокоен режим (застой/маловодие),
        # защото тогава реката засяда ниско, вместо да пълзи нагоре с историческата
        # скорост. Кешира се - вика се многократно от тавана на дневния прираст.
        if h in _em_cache:
            return _em_cache[h]
        clim_fut = clim_predict([d_now + dt.timedelta(days=h)], beta, t0)[0]
        # ПЛАВНО ПОТИСКАНЕ (точка 2): множителят е 1.0 при раздвижена река и клони към
        # нула при пълен застой. Действа ВИНАГИ, без твърд праг, затова няма скок на
        # границата ден 6 -> ден 7, където официалната котва отстъпва на модела.
        s_rev = (min(1.0, vol_now / VOL_CALM)) ** 2 if vol_now is not None else 1.0
        # ФАЗА 1: ВРЪЩАНЕТО КЪМ НОРМАТА Е ПРЕМАХНАТО ОТ ДАЛЕЧНИЯ ХОРИЗОНТ. То е генеративно
        # погрешно при устойчиво маловодие - дърпаше котата нагоре към сезонната норма точно на
        # границата, където официалната прогноза свършва, и правеше фалшивия пик на 7-ия ден.
        # Горният отток от GloFAS изостава с около месец и не оправдава покачване. Затова
        # далечният хоризонт вече е персистентност плюс рецесия по изгладения наклон плюс реалния
        # външен сигнал, без пълзене към нормата.
        mom_term = 0.0
        if _m_smooth != 0.0 and vol_now is not None and s_rev < 1.0:
            mom_term = _m_smooth * (1.0 - MOM_DECAY ** h) / (1.0 - MOM_DECAY) * s_rev
        out = clim_fut + anom_now + mom_term + _exo(h)
        _em_cache[h] = out
        return out

    def _step_cap():
        # Таван на дневния моделен прираст = STEP_Z × σ на еднодневния хоризонт.
        # σ отразява режима (спокоен/бурен), затова таванът е тесен при застой и
        # широк при бурна вода. Пази срещу изкуствени отвеси между съседни хоризонти
        # (вълна, която се включва/изключва, или скок в коефициентите по хоризонт).
        return STEP_Z * sig_h[1]

    def _emx(k):
        # Моделната кота за хоризонт k, с уговорка _emx(0) = днешната кота E_now,
        # за да е дефиниран и първият дневен прираст.
        return E_now if k <= 0 else _emodel(k)

    def _model_from(base_level, h_start, h):
        # Изгражда моделната кота за хоризонт h, като тръгва от base_level на h_start
        # и натрупва ДНЕВНИТЕ моделни прирасти, всеки ограничен до тавана. Така никой
        # ден не може да отскочи абсурдно, а формата на изменението се запазва.
        cap = _step_cap()
        v = base_level
        for k in range(h_start + 1, h + 1):
            inc = _emx(k) - _emx(k - 1)
            v += max(-cap, min(cap, inc))
        return v

    def _anchored(h):
        # Хибрид с официалната прогноза на Оряхово: котата на Козлодуй = котва + 60%
        # официална промяна на Оряхово + 40% моделна промяна на Лом. Валиден само за
        # дните, покрити от официалната прогноза.
        dtar = d_now + dt.timedelta(days=h)
        cs = 1.0
        if calm_now and vol_now is not None:
            cs = (min(1.0, vol_now / VOL_CALM)) ** 2
        dO = (kota_O + ory_fc[dtar] / 100.0) - _O_now_abs
        climL_fut = clim_predict([dtar], betaL, t0)[0]
        dL = (climL_fut - _climL0) + (rho_h_full[h] - 1.0) * La_now * cs
        return E_now + wO * dO + wL * dL

    def _pe(h):
        dtar = d_now + dt.timedelta(days=h)
        # 1) В обхвата на официалната прогноза - връщаме закотнената кота.
        if _h_off_max > 0 and dtar in ory_fc:
            return _anchored(h)
        # 2) След края на официалната прогноза - ФИЗИЧЕСКА ОСНОВА: закотваме на границата
        #    и добавяме физическата промяна от прогнозния отток. При липса на физика -
        #    старото поведение (натрупани моделни прирасти с таван).
        if _h_off_max > 0:
            if PHYS_OK:
                _pd = _phys_delta_m(_h_off_max, h)
                if _pd is not None:
                    return _anchored(_h_off_max) + _pd
            return _model_from(_anchored(_h_off_max), _h_off_max, h)
        # 3) Няма официална прогноза изобщо - физическа основа от днешната кота, иначе модел.
        if PHYS_OK:
            _pd = _phys_delta_m(0, h)
            if _pd is not None:
                return E_now + _pd
        return _model_from(E_now, 0, h)

    # ---------------- Ниво 1: самообучение от дневника ----------------
    # Чете миналите прогнози срещу реалните отчети на водомера и смята живо отклонение и
    # жива грешка по хоризонт. Корекцията се прилага само след достатъчно съвпаднали дни,
    # претеглено по броя им и с таван - за да не разбие модела при кратък лош период.
    bias_live, sigma_live, n_live = learn_from_log(d_now)

    def _learn_w(h):
        nb = n_live.get(h, 0)
        return (nb / (nb + LEARN_K)) if nb >= LEARN_MIN_N else 0.0

    def _pe_corr_base(h):
        """Прогнозна кота след онлайн корекция на систематичното отклонение."""
        raw = _pe(h)
        w = _learn_w(h)
        if w > 0.0 and h in bias_live:
            corr = max(-LEARN_MAX_CM, min(LEARN_MAX_CM, bias_live[h])) * w
            return raw - corr / 100.0
        return raw

    def _pe_corr(h):
        """Публикуваната кота. До LONG_BLEND_FROM ден е коригираната от _pe_corr_base. След него се
        държи нивото на деня LONG_BLEND_FROM плюс малък дял от коригираната моделна промяна."""
        if h <= LONG_BLEND_FROM:
            return _pe_corr_base(h)
        b0 = _pe_corr_base(LONG_BLEND_FROM)
        return b0 + LONG_BLEND_LAMBDA * (_pe_corr_base(h) - b0)

    def _sig_used(h):
        if calm_now and h in CAL_SIG_CM:
            return CAL_SIG_CM[h] * CAL_SIG_MARGIN / 100.0
        return _sig_used_base(h)

    def _sig_used_base(h):
        """Пояс: смесва архивната σ с живата грешка, претеглено по броя живи дни."""
        base = sig_h[h]
        w = _learn_w(h)
        if w > 0.0 and h in sigma_live:
            live = max(sigma_live[h] / 100.0, 0.0)
            return ((1.0 - w) * base * base + w * live * live) ** 0.5
        return base

    # Суровият (некоригиран) вектор на прогнозите - записва се в дневника за обучение утре.
    pred_c_raw = {h: (_pe(h) - E_now) * 100.0 for h in range(1, 15)}

    # Прихващане на терминалния изход за Excel (сегмент 1: разбивка + обучение).
    _rep_real = sys.stdout
    _rep_tee = _Tee(_rep_real)
    sys.stdout = _rep_tee

    # ---- Разбивка на Ден 1: кой фактор колко см дава (само при живи данни) ----
    if live_ok:
        nu = len(up_now)
        n_gf = len(gf_now_terms)
        n_met = len(meteo_now_terms)
        n_wav = len(wave_ctx)
        contrib = _feat_h(1) * coef_full[1]
        i_up = 5
        i_gf = i_up + nu
        i_met = i_gf + n_gf
        i_wav = i_met + n_met
        c_slope = contrib[1] * 100
        c_mom = float(np.sum(contrib[2:5])) * 100
        c_up = float(np.sum(contrib[i_up:i_up + nu])) * 100
        c_gf = float(np.sum(contrib[i_gf:i_gf + n_gf])) * 100
        c_meteo = float(np.sum(contrib[i_met:i_met + n_met])) * 100
        c_wave = float(np.sum(contrib[i_wav:i_wav + n_wav])) * 100
        c_const = contrib[0] * 100
        clim_drift1 = (clim_predict([d_now + dt.timedelta(days=1)], beta, t0)[0] - Ec_now) * 100
        c_pers = (rho_h_full[1] - 1.0) * anom_now * 100
        exo_raw = float(_feat_h(1) @ coef_full[1]) * 100
        exo_capped = _exo(1) * 100
        # Коефициент на потискане (точка 2): действа винаги, 1.0 при раздвижена река.
        cs1 = (min(1.0, vol_now / VOL_CALM)) ** 2 if (vol_now is not None) else 1.0
        rev_supp = c_pers * cs1                              # връщане след плавно потискане
        # Плавен портал по изгладения наклон (точка 1): непрекъснато свиване при несъгласие.
        if (rev_supp * _m_smooth) < 0.0:
            _w1 = REV_DISAGREE + (1.0 - REV_DISAGREE) * float(np.exp(-abs(_m_smooth) / MOM_SCALE))
            rev_supp *= _w1
        # Следван изгладен наклон в застой (за Ден 1 множителят по хоризонт е 1).
        mom_supp = (_m_smooth * 100.0 * cs1) if (vol_now is not None and cs1 < 1.0 and _m_smooth != 0.0) else 0.0
        self_pred = clim_drift1 + rev_supp + mom_supp + exo_capped   # собствена прогноза

        print("\nДен 1 - принос по фактор, см:")
        print("  А) Собствени двигатели на модела (справочно, без официалната котва):")
        print("   Климатология(дрейф): %+6.2f" % clim_drift1)
        print("   Връщане към нормата: %+6.2f  ->  потиснато в застой: %+6.2f   (rho1=%.3f, аномалия=%+.2f м)"
              % (c_pers, rev_supp, rho_h_full[1], anom_now))
        print("   Следван моментум:    %+6.2f   (реален наблюдаван моментум, следван в застой)" % mom_supp)
        print("   Наклон Лом-Оряхово:  %+6.2f" % c_slope)
        print("   Моментум 24ч:        %+6.2f" % c_mom)
        print("   Горна станция:       %+6.2f" % c_up)
        print("   GloFAS (тук):        %+6.2f" % c_gf)
        print("   Метео (валеж):       %+6.2f" % c_meteo)
        print("   ВЪЛНА (отгоре):      %+6.2f" % c_wave)
        print("   Константа:           %+6.2f" % c_const)
        print("   Екзоген (сбор):      %+6.2f  ->  След потискане/гейт: %+6.2f  (таван=±%.1f)"
              % (exo_raw, exo_capped, EXO_CAP * exo_sd[1] * 100))
        print("   -------------------------------------")
        print("   %-34s %+6.2f см" % ("Собствена прогноза (само модел):", self_pred))

        _mom_cm = mom[0] * 100
        _vol_cm = (vol_now * 100) if vol_now is not None else float("nan")
        print("\n  Б) Формиране на ОБЩО Ден 1:")
        print("   Котва:               %s" % anchor_mode)
        print("   Моментум Козлодуй:   %+6.2f см   Волатилност(медиана): %s см"
              % (_mom_cm, ("%.2f" % _vol_cm) if vol_now is not None else "н/д"))
        print("   Изгладен наклон:     %+6.2f см/ден   (посоката за далечния хоризонт, %d дни)"
              % (_m_smooth * 100.0, MOM_SMOOTH_DAYS))
        print("   Режим:               %s (водомер: 1 ден %+.0f см, 3 дни %s см, прагове %.0f и %.0f см)"
              % ("СПОКОЕН" if calm_now else "ДВИЖЕНИЕ", reg_d1,
                 ("%+.0f" % reg_d3) if reg_d3 == reg_d3 else "н/д", REG_D1_CM, REG_D3_CM))

        dtar1 = d_now + dt.timedelta(days=1)
        total1 = (_pe(1) - E_now) * 100
        if ory_fc and dtar1 in ory_fc and _O_now_abs is not None and _L_now_abs is not None:
            # За покритите дни ОБЩО идва от официалната котва, а НЕ от собствените двигатели:
            # 60% официална промяна на Оряхово + 40% моделна промяна на Лом.
            dO1 = (kota_O + ory_fc[dtar1] / 100.0) - _O_now_abs
            climL_fut1 = clim_predict([dtar1], betaL, t0)[0]
            dL1 = (climL_fut1 - _climL0) + (rho_h_full[1] - 1.0) * La_now * cs1
            print("   %-34s %+6.2f см" % ("Официална Оряхово (дял %.0f%%):" % (wO * 100), wO * dO1 * 100))
            print("   %-34s %+6.2f см" % ("Моделна промяна Лом (дял %.0f%%):" % (wL * 100), wL * dL1 * 100))
            print("   -------------------------------------")
            print("   %-34s %+6.2f см" % ("ОБЩО Ден 1 (по официалната котва):", total1))
        else:
            print("   -------------------------------------")
            print("   %-34s %+6.2f см" % ("ОБЩО Ден 1 (собствен модел, с таван):", total1))
        _wc = _learn_w(1)
        if _wc > 0.0 and 1 in bias_live:
            _corr1 = max(-LEARN_MAX_CM, min(LEARN_MAX_CM, bias_live[1])) * _wc
            print("   Корекция (обучение): %+6.2f см   (Реално отклонение %+.1f × Тегло %.2f, %d дни)"
                  % (-_corr1, bias_live[1], _wc, n_live.get(1, 0)))
            print("   ОБЩО Ден 1 (коригиран): %+6.2f см" % (total1 - _corr1))

    # ---------------- 7-дневна прогноза ----------------
    fdates7 = [d_now + dt.timedelta(days=h) for h in range(8)]
    fE7, flo7, fhi7 = [E_now], [E_now], [E_now]
    for h in range(1, 8):
        pe = _pe_corr(h)
        sh = _sig_used(h)
        fE7.append(pe)
        flo7.append(pe - Z95 * sh)
        fhi7.append(pe + Z95 * sh)

    tab7 = pd.DataFrame({
        "Дата": [d.isoformat() for d in fdates7[1:]],
        "Ден напред": list(range(1, 8)),
        "Прогноза кота (m)": np.round(fE7[1:], 3),
        "Долна 95% (m)": np.round(flo7[1:], 3),
        "Горна 95% (m)": np.round(fhi7[1:], 3),
        "∆ см": _delta_col(fE7),
        "± изм.": _delta_err_col([_sig_used(h) for h in range(1, 8)]),
        "∆𝞼 см": np.round(np.array([_sig_used(h) for h in range(1, 8)]) * 100, 1),
    })

    # ---------------- 14-дневна прогноза ----------------
    fdates14 = [d_now + dt.timedelta(days=h) for h in range(15)]
    fE14, flo14, fhi14 = [E_now], [E_now], [E_now]
    for h in range(1, 15):
        pe = _pe_corr(h)
        sh = _sig_used(h)
        fE14.append(pe)
        flo14.append(pe - Z95 * sh)
        fhi14.append(pe + Z95 * sh)

    tab14 = pd.DataFrame({
        "Дата": [d.isoformat() for d in fdates14[1:]],
        "Ден напред": list(range(1, 15)),
        "Прогноза кота (m)": np.round(fE14[1:], 3),
        "Долна 95% (m)": np.round(flo14[1:], 3),
        "Горна 95% (m)": np.round(fhi14[1:], 3),
        "∆ см": _delta_col(fE14),
        "± изм.": _delta_err_col([_sig_used(h) for h in range(1, 15)]),
        "∆𝞼 см": np.round(np.array([_sig_used(h) for h in range(1, 15)]) * 100, 1),
    })

    # Резюме на обучението (прозрачност и проверимост).
    _act = [h for h in range(1, 15) if _learn_w(h) > 0.0]
    if _act:
        _hh = 1 if 1 in _act else _act[0]
        _lbl1 = "Ниво 1:".ljust(7)
        _lbl2 = ("Ден  %d:" % _hh).ljust(7)
        print("\n [Обучение] %s За %d от 14 прогнозни дни моделът се коригира по реални данни от дневника."
              % (_lbl1, len(_act)))
        print("            %s Реално отклонение %+.1f см от %d дни, тегло %.2f, таван ±%.0f см."
              % (_lbl2, bias_live.get(_hh, 0.0), n_live.get(_hh, 0), _learn_w(_hh), LEARN_MAX_CM))
    else:
        print("\n [Обучение] Ниво 1: включено. Още се трупат дни - корекцията стартира при %d съвпаднали дни на хоризонт."
              % LEARN_MIN_N)

    sys.stdout = _rep_real  # край на сегмент 1 (междинният въпрос за инфо не се прихваща)

    formatted_tab7, width7 = format_centered_table(tab7)
    formatted_tab14, width14 = format_centered_table(tab14)

    explanation_text = "Доверителен интервал 95% : Вероятността нивото на кота Козлодуй да е между тези стойности."

    # Информацията за модела: управляема с флаг за автоматично (headless) пускане.
    #   --info    -> печата я без питане;  --no-info -> пропуска я без питане.
    # Без флаг и при неинтерактивно пускане (scheduled) - пропуска, за да не блокира.
    _want_info = None
    if "--info" in sys.argv:
        _want_info = True
    elif "--no-info" in sys.argv:
        _want_info = False
    elif not sys.stdin.isatty():
        _want_info = False
    while _want_info is None:
        try:
            user_choice = input("\nЖелаете ли информация за използвания модел? (y/n): ").strip().lower()
        except EOFError:
            _want_info = False
            break
        if user_choice in ("y", "yes"):
            _want_info = True
        elif user_choice in ("n", "no"):
            _want_info = False
        else:
            print("Невалиден вход! Въведи 'y'/'yes' за потвърждение или 'n'/'no' за отказ.")
    if _want_info:
        print_model_info()

    sys.stdout = _rep_tee  # прихващане (сегмент 2: заглавие + двете таблици + самопроверка)

    print("\n" + "=======================================================".center(width7))
    print(f"НАЧАЛО НА ПРОГНОЗАТА: {src_header}".center(width7))
    print("=======================================================".center(width7))
    print("\n" + "--- 7-ДНЕВНА ПРОГНОЗА ---".center(width7))
    print(formatted_tab7)

    print("\n" + "--- 14-ДНЕВНА ПРОГНОЗА ---".center(width14))
    print(formatted_tab14)
    print("\n" + explanation_text)

    # ---- Физическа основа: прогнозен отток -> кота (в конзолата и в Excel) ----
    if PHYS_OK:
        print("\nФизическа прогноза за котата от прогнозния отток (кота = %.2f + %.2f*ln(отток), R2 = %.3f):"
              % (PHYS_A, PHYS_B, PHYS_R2))
        _q0 = PHYS_Q.get(_today)
        _lvl0 = (PHYS_A + PHYS_B * float(np.log(_q0))) if (_q0 and _q0 > 0) else None
        for _h in range(0, 15):
            _dd = _today + dt.timedelta(days=_h)
            _q = PHYS_Q.get(_dd)
            if not _q or _q <= 0:
                continue
            _lvl = PHYS_A + PHYS_B * float(np.log(_q))
            _dcm = (_lvl - _lvl0) if _lvl0 is not None else 0.0
            print("   %s  ден %+3d   отток %8.1f   ниво %8.1f   промяна %+6.1f см"
                  % (_dd.isoformat(), _h, _q, _lvl, _dcm))

    # Самопроверка на прогнозния отток по хоризонт (чете дневника преди днешния запис).
    try:
        score_phys_forecasts(_today, PHYS_Q, PHYS_B if (PHYS_OK and PHYS_B > 0) else 77.0)
    except Exception as _e:
        print(" [Самопроверка на прогнозния отток] неуспешна: %s" % str(_e)[:80])

    # Дневник за самопроверка: записва прогнозата Ден 1 (реално издадената, коригирана) и
    # суровия вектор по хоризонт (за обучението утре), и съпоставя миналите с реалността.
    log_and_verify_forecast(d_now, koz_now,
                            (fE7[1] - E_now) * 100.0,
                            (flo7[1] - E_now) * 100.0,
                            (fhi7[1] - E_now) * 100.0,
                            pred_c=pred_c_raw,
                            pub_c={_h: (_pe_corr(_h) - E_now) * 100.0 for _h in range(1, 15)},
                            phys_q={_h: PHYS_Q.get(_today + dt.timedelta(days=_h)) for _h in range(0, 15)})

    sys.stdout = _rep_real  # край на прихващането
    _report_text = _rep_tee.getvalue()

    png7 = make_figure_separated(fdates7, fE7, flo7, fhi7, d_now, src, hist_years, hist_values, 7)
    png14 = make_figure_separated(fdates14, fE14, flo14, fhi14, d_now, src, hist_years, hist_values, 14)
    # Проверка: прогнозата отпреди 7 и 14 дни срещу реалната кота за тези дни.
    # При грешка тук основната прогноза не се засяга.
    chk_png = {}
    for _hh in (7, 14):
        try:
            chk_png[_hh] = make_check_figure(d_now, _hh, koz_zero)
        except Exception as _e:
            chk_png[_hh] = None
            print(" [Проверка %d дни] неуспешна: %s" % (_hh, str(_e)[:120]))

    foreign = fetch_foreign_gauges()
    foreign_str = ", ".join("%s=%d см" % (k, v) for k, v in foreign.items()) if foreign else "недостъпни"

    meta = {
        "Станции": "Лом (km %.3f) и Оряхово (km %.3f)" % (km_L, km_O),
        "Изпреварващи станции (архив)": ", ".join(upstream.keys()) if upstream else "няма (само Лом/Оряхово)",
        "GloFAS отток (регресор)": "ДА - цялото поречие" if gf is not None else "не (липсва ключ/данни)",
        "Чужда верига на живо": foreign_str,
        "Козлодуй km": KM_KOZLODUY,
        "Тегла (Лом/Оряхово)": "%.3f / %.3f" % (wL, wO),
        "Период на данните": "%s .. %s" % (dates[0], dates[-1]),
        "Брой дни": len(dates),
        "AR(1) персистентност rho": round(rho, 3),
        "Реален водомер Козлодуй (см, крос-проверка)": koz_now if koz_now is not None else "н/д",
        "Режим на котвата": anchor_mode,
        "Калибрирана нула Козлодуй (m)": ("%.2f" % koz_zero) if koz_zero is not None else "н/д (недостатъчно дни)",
        "Метео регресор (валеж)": ("ДА - %d канала" % len(meteo)) if meteo is not None else "не",
        "Ридж-параметър λ (CV)": round(RIDGE_LAMBDA, 2),
        "Източник на днешната кота": src_mode,
        "Начало на прогнозата": src,
    }
    # Excel файлът за деня - в ResArchive, със същото име като 7-дневната графика,
    # но без "_7dni" и с разширение .xlsx (същата дата и час като графиката).
    _xlsx_name = os.path.basename(png7).replace("_7dni", "").replace(".png", ".xlsx")
    _xlsx_path = os.path.join(os.path.dirname(png7), _xlsx_name)
    xlsx = write_xlsx(_report_text, _xlsx_path)

    def print_Info():
        correct = ['y', 'n', 'Y', 'N', ' ']
        answer = input("\nИнфо за модела искаш ли? ")
        while answer not in correct:
            answer = input("Y|N: ")
        if answer in {'y', "Y"}: print_model_info()

    print_Info()
    print(f"\nЗаписани файлове:")
    print(f"   Таблица: {xlsx}")
    print(f"   Графика 7 дни: {png7}")
    print(f"   Графика 14 дни: {png14}")
    for _hh in (7, 14):
        if chk_png.get(_hh):
            print(f"   Проверка {_hh} дни: {chk_png[_hh]}")


def create_list_of_content_files(f_path: str) -> tuple:
    path = Path(f_path)
    if not path.exists(): return [], []

    file_list = [item for item in path.iterdir()
                 if item.is_file() and not item.name.__contains__('.DS_Store')]
    dir_List = [item for item in path.iterdir() if item.is_dir()]
    return file_list, dir_List


# f_list, d_list = create_list_of_content_files(FROM_PATH)
# for f in f_list: print(f)
# prognoza_kozloduy_14dni - 29.08.2026 - 06∶03∶44.png


def rearrange_files_and_dir(item_list: tuple):
    file_path_list = item_list[0]
    dir_path_list = item_list[1]

    for item in file_path_list:
        item_month = str(item).strip().split('-')[1].split('.')[1].strip()
        item_year = str(item).strip().split('-')[1].split('.')[2].strip()

        # 2. Пълен път до целевата папка (напр. .../ResArchive/2026/08)
        target_dir = Path(FROM_PATH) / item_year / item_month

        # 3. Създаване на структурата от папки безопасно
        target_dir.mkdir(parents=True, exist_ok=True)

        # 4. Пълен път до файла, който местим
        source_file = Path(FROM_PATH) / item

        # 5. Преместване на файла
        shutil.move(source_file, target_dir)


if __name__ == "__main__":
    date_time = datetime.datetime.now().strftime("%H:%M:%S - %d-%m-%Y")
    print(f'\n{date_time}: Чета данните ...')
    main()
    # rearrange_files_and_dir(create_list_of_content_files(FROM_PATH))
