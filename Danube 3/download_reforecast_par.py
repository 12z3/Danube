# -*- coding: utf-8 -*-
"""
Последователно и устойчиво сваляне на архива на минали прогнози GloFAS (reforecast).
Същите данни като download_reforecast.py: точки Козлодуй и Железни врата, години
2020-2022, хоризонт 1..14 дни, 24 заявки (месец x точка).

1. ПОСЛЕДОВАТЕЛНО: Copernicus позволява само една заявка на опашка за този набор
   от данни. Отказът "Maximum number queued requests" не е грешка. Скриптът чака
   QUEUE_WAIT секунди и опитва пак, докато мястото се освободи.
2. УСТОЙЧИВО НА ЗАТВАРЯНЕ НА ЛАПТОПА:
   - При затворен капак Mac-ът заспива и скриптът спира заедно с него.
   - При отваряне скриптът продължава сам. Ако връзката към сървъра е прекъснала
     по време на съня, заявката се повтаря автоматично, докато мине. Copernicus
     пази готовите резултати, затова повторената еднаква заявка обикновено
     се връща бързо, без да се изчислява наново.
   - Ако скриптът бъде спрян напълно (бутон Stop, рестарт), при ново пускане
     вече свалените месеци се прескачат и се свалят само липсващите.
   - Всеки файл първо се записва като .part и чак когато е цял, се преименува.
     Така прекъснато сваляне никога не оставя повреден файл.
Резултат: output/SysArchCashe/glofas_reforecast_<точка>.csv
Пуска се с:  python3 download_reforecast_par.py
"""
import os, sys, time, datetime as dt, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import download_reforecast as base  # ref_days, read_grib, POINTS, HYEARS, LEAD, RAW, SYS

WORKERS = 1                # Copernicus приема само една заявка наведнъж за този набор
QUEUE_WAIT = 120           # секунди изчакване, когато опашката на сървъра е заета
NET_WAIT = 60              # секунди изчакване преди повторение при мрежова грешка
HARD_MAX = 3               # колко пъти да опита при грешка, която не е мрежова (лоша заявка)
_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print("%s %s" % (dt.datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def is_network_error(e):
    """Грешки от прекъсната връзка (сън, смяна на мрежа), при които има смисъл да се чака."""
    m = (type(e).__name__ + " " + str(e)).lower()
    keys = ("connection", "timeout", "timed out", "temporarily", "max retries", "name resolution",
            "nameresolution", "reset by peer", "broken pipe", "remote end closed", "ssl", "502", "503", "504")
    return any(k in m for k in keys)


def job(name, lat, lon, month):
    import cdsapi
    tgt = os.path.join(base.RAW, "rf_%s_%02d.grib2" % (name, month))
    if os.path.exists(tgt) and os.path.getsize(tgt) > 0:
        return name, month, "вече свален"
    area = [round(lat + 0.05, 2), round(lon - 0.05, 2), round(lat - 0.05, 2), round(lon + 0.05, 2)]
    req = {"system_version": ["version_4_0"], "hydrological_model": ["lisflood"],
           "product_type": ["control_reforecast"],
           "variable": ["river_discharge_in_the_last_24_hours"],
           "hyear": base.HYEARS, "hmonth": ["%02d" % month], "hday": base.ref_days(month),
           "leadtime_hour": base.LEAD, "data_format": "grib2",
           "download_format": "unarchived", "area": area}
    hard = 0
    attempt = 0
    while True:
        attempt += 1
        t0 = time.time()
        log("%s месец %02d: изпращам заявката (опит %d)..." % (name, month, attempt))
        try:
            c = cdsapi.Client(quiet=True, progress=False)
            c.retrieve("cems-glofas-reforecast", req).download(tgt + ".part")
            os.replace(tgt + ".part", tgt)
            log("%s месец %02d: ГОТОВО за %.0f мин, %.1f KB" % (name, month, (time.time() - t0) / 60,
                                                                 os.path.getsize(tgt) / 1024))
            try:  # дневник на времената - за прогноза на общото време
                with open(os.path.join(base.RAW, "vremena.csv"), "a", encoding="utf-8") as fh:
                    fh.write("%s,%s,%02d,%.1f\n" % (dt.datetime.now().isoformat(timespec="seconds"),
                                                    name, month, (time.time() - t0) / 60))
            except Exception:
                pass
            return name, month, "свален"
        except Exception as e:
            if "maximum number queued" in str(e).lower():
                log("%s месец %02d: опашката на сървъра е заета (стара заявка). Нов опит след %d с."
                    % (name, month, QUEUE_WAIT))
                time.sleep(QUEUE_WAIT)
                continue
            if is_network_error(e):
                log("%s месец %02d: връзката прекъсна (%s). Нов опит след %d с."
                    % (name, month, str(e)[:120], NET_WAIT))
                time.sleep(NET_WAIT)
                continue
            hard += 1
            log("%s месец %02d: ГРЕШКА %d от %d: %s" % (name, month, hard, HARD_MAX, str(e)[:300]))
            if hard >= HARD_MAX:
                return name, month, "НЕУСПЕХ: " + str(e)[:200]
            time.sleep(NET_WAIT)


def assemble():
    import pandas as pd
    for name in base.POINTS:
        parts = []
        for month in range(1, 13):
            p = os.path.join(base.RAW, "rf_%s_%02d.grib2" % (name, month))
            if os.path.exists(p):
                try:
                    parts.append(base.read_grib(p))
                except Exception as e:
                    log("%s месец %02d: файлът не се чете: %s" % (name, month, str(e)[:200]))
        if parts:
            out = pd.concat(parts).sort_values(["init", "lead"]).drop_duplicates(["init", "lead"])
            csv = os.path.join(base.SYS, "glofas_reforecast_%s.csv" % name)
            out.to_csv(csv, index=False)
            log("%s: записани %d реда, %d дати на издаване (%s .. %s), месеци %d от 12 -> %s" % (
                name, len(out), out["init"].nunique(), out["init"].min(), out["init"].max(), len(parts), csv))


def main():
    os.makedirs(base.RAW, exist_ok=True)
    t_all = time.time()
    # Първо всички месеци на Козлодуй, после Железни врата.
    tasks = [(n, la, lo, m) for n, (la, lo) in base.POINTS.items() for m in range(1, 13)]
    todo = [t for t in tasks if not (os.path.exists(os.path.join(base.RAW, "rf_%s_%02d.grib2" % (t[0], t[3])))
                                     and os.path.getsize(os.path.join(base.RAW, "rf_%s_%02d.grib2" % (t[0], t[3]))) > 0)]
    log("Общо заявки: %d, вече свалени: %d, остават: %d, едновременно: %d"
        % (len(tasks), len(tasks) - len(todo), len(todo), WORKERS))
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(job, *t) for t in todo]
        for f in as_completed(futs):
            results.append(f.result())
            done = sum(1 for t in tasks if os.path.exists(os.path.join(base.RAW, "rf_%s_%02d.grib2" % (t[0], t[3]))))
            el = (time.time() - t_all) / 60
            new = done - (len(tasks) - len(todo))
            eta = (el / new * (len(tasks) - done)) if new > 0 else float("nan")
            log("Напредък: %d от %d месеца свалени. Изминали %.0f мин, оценка за остатъка: %s."
                % (done, len(tasks), el, ("%.0f мин" % eta) if eta == eta else "след първия месец"))
    assemble()
    fails = [r for r in results if r[2].startswith("НЕУСПЕХ")]
    log("Общо време: %.0f мин. Неуспешни: %s" % ((time.time() - t_all) / 60,
                                                  ["%s %02d" % (n, m) for n, m, _ in fails] or "няма"))


if __name__ == "__main__":
    main()
