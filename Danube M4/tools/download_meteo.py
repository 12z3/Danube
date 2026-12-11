# -*- coding: utf-8 -*-
"""Теглене на метеорологични данни за M4v2 (валеж и температура над водосборите над Козлодуй).

Част 1. Реанализ ERA5 (Open-Meteo archive), 2016-11-01 .. 2025-12-31, дневни стойности по точки.
        Служи за настройка на водния баланс на подбасейните.
Част 2. Архивирани реални прогнози ECMWF IFS HRES 9 km (Open-Meteo Single Runs API),
        пускане 00 UTC през 3 дни от 2024-03-04 до вчера, 15 дни напред.
        Служи за честна проверка с прогнозите, които тогава са били налични.

Скриптът продължава от мястото, където е спрял. Всеки готов файл се пропуска.
При затворен лаптоп или без мрежа чака и опитва отново.
При надхвърлен лимит на Open-Meteo (минута, час, ден) изчаква и продължава сам.
Пуска се от папка Danube M4:  python3 tools/download_meteo.py
"""
import os, sys, time, datetime as dt
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_E = os.path.join(BASE, "data", "meteo", "era5")
OUT_R = os.path.join(BASE, "data", "meteo", "runs")
os.makedirs(OUT_E, exist_ok=True)
os.makedirs(OUT_R, exist_ok=True)

# Точки за осредняване по подбасейни (ширина, дължина). Код: подбасейн_номер.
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
DAILY = "precipitation_sum,temperature_2m_mean"
ERA_START, ERA_END = "2016-11-01", "2025-12-31"
RUN_FIRST = dt.date(2024, 3, 4)
RUN_STEP = 3


def get_json(url, params):
    """GET със спокойно изчакване при лимит или липса на мрежа. Връща JSON или None при трайна грешка."""
    bad = 0
    while True:
        try:
            r = requests.get(url, params=params, timeout=90)
        except requests.RequestException as e:
            print("   няма връзка (%s), чакам 60 s" % str(e)[:60], flush=True)
            time.sleep(60)
            continue
        if r.status_code == 200:
            return r.json()
        txt = r.text[:200]
        if r.status_code == 429 or "limit" in txt.lower():
            if "Minutely" in txt:
                w = 65
            elif "Hourly" in txt:
                w = 3600 - dt.datetime.now().minute * 60 + 60
            else:
                w = 3600
            print("   лимит на Open-Meteo (%s), чакам %d min" % (txt[:60], w // 60), flush=True)
            time.sleep(w)
            continue
        bad += 1
        print("   грешка %d: %s" % (r.status_code, txt), flush=True)
        if bad >= 3:
            return None
        time.sleep(30)


def to_rows(js, key):
    d = js.get("daily", {})
    return [(key, t, p, tm) for t, p, tm in zip(d.get("time", []), d.get("precipitation_sum", []),
                                                d.get("temperature_2m_mean", []))]


def write(path, rows):
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("point,date,precip_mm,tmean_c\n")
        for k, t, p, tm in rows:
            f.write("%s,%s,%s,%s\n" % (k, t, "" if p is None else p, "" if tm is None else tm))
    os.replace(tmp, path)


def part1():
    todo = [k for k in POINTS if not os.path.exists(os.path.join(OUT_E, k + ".csv"))]
    print("Част 1 (ERA5): %d от %d точки за теглене" % (len(todo), len(POINTS)), flush=True)
    for i, k in enumerate(todo, 1):
        la, lo = POINTS[k]
        js = get_json("https://archive-api.open-meteo.com/v1/archive",
                      {"latitude": la, "longitude": lo, "start_date": ERA_START, "end_date": ERA_END,
                       "daily": DAILY, "models": "era5", "timezone": "GMT"})
        if js is None:
            print("  %s: пропусната (трайна грешка)" % k)
            continue
        rows = to_rows(js, k)
        write(os.path.join(OUT_E, k + ".csv"), rows)
        print("  [%d/%d] %s: %d дни" % (i, len(todo), k, len(rows)), flush=True)


def part2():
    keys = list(POINTS)
    lat = ",".join(str(POINTS[k][0]) for k in keys)
    lon = ",".join(str(POINTS[k][1]) for k in keys)
    last = dt.date.today() - dt.timedelta(days=1)
    runs = []
    d = RUN_FIRST
    while d <= last:
        runs.append(d)
        d += dt.timedelta(days=RUN_STEP)
    todo = [r for r in runs if not os.path.exists(os.path.join(OUT_R, r.isoformat() + ".csv"))]
    print("Част 2 (прогнози ECMWF): %d от %d пускания за теглене" % (len(todo), len(runs)), flush=True)
    for i, r in enumerate(todo, 1):
        js = get_json("https://single-runs-api.open-meteo.com/v1/forecast",
                      {"latitude": lat, "longitude": lon, "run": r.isoformat() + "T00:00",
                       "daily": DAILY, "models": "ecmwf_ifs", "forecast_days": 15, "timezone": "GMT"})
        if js is None:
            print("  %s: пропуснато (трайна грешка)" % r)
            continue
        if isinstance(js, dict):
            js = [js]
        rows = []
        for k, part in zip(keys, js):
            rows += to_rows(part, k)
        if not rows:
            print("  %s: празен отговор, пропускам" % r)
            continue
        write(os.path.join(OUT_R, r.isoformat() + ".csv"), rows)
        print("  [%d/%d] пускане %s: %d реда" % (i, len(todo), r, len(rows)), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    part1()
    part2()
    ne = len([f for f in os.listdir(OUT_E) if f.endswith(".csv")])
    nr = len([f for f in os.listdir(OUT_R) if f.endswith(".csv")])
    print("ГОТОВО за %.0f min. ERA5: %d от %d точки. Прогнози: %d пускания." %
          ((time.time() - t0) / 60, ne, len(POINTS), nr))
    print("Ако има пропуснати, пуснете скрипта отново. Готовите файлове не се теглят повторно.")
