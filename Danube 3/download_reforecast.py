# -*- coding: utf-8 -*-
"""
Пълно сваляне на архива на минали прогнози GloFAS (reforecast, основен вариант) за
хоризонт 1..14 дни, за години 2020, 2021 и 2022 (годините, които съвпадат с архивите
на станциите). Точки: Козлодуй и Железни врата (Ђердап).

Архивът съдържа прогнози за датите (ден и месец) на всеки понеделник и четвъртък.
Тези дати се вземат от календара на 2023 г. (от 27.03 нататък) и на 2024 г. (до 26.03),
защото първата референтна дата на версия 4.0 е 27.03.2023.

Една заявка = един месец за една точка, с трите години наведнъж. Общо 24 заявки.
Може да се прекъсне и пусне пак - вече свалените месеци се прескачат.
Резултат: output/SysArchCashe/glofas_reforecast_<точка>.csv
(колони: init = дата на издаване, lead = ден напред, Q = отток m3/s).
Пуска се с:  python3 download_reforecast.py
"""
import os, time, datetime as dt
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "output", "GloFAS_Arch", "reforecast")
SYS = os.path.join(BASE, "output", "SysArchCashe")
os.makedirs(RAW, exist_ok=True)
POINTS = {"Kozloduy": (43.79, 23.79), "Djerdap": (44.67, 22.53)}
HYEARS = ["2020", "2021", "2022"]
LEAD = [str(h) for h in range(24, 24 * 14 + 1, 24)]


def ref_days(month):
    """Дните (ДД) в даден месец, които са понеделник или четвъртък в референтната година."""
    year = 2024 if month < 3 else 2023
    out = []
    d = dt.date(year, month, 1)
    while d.month == month:
        if d.weekday() in (0, 3):
            if not (year == 2023 and month == 3 and d.day < 27):
                out.append("%02d" % d.day)
        d += dt.timedelta(days=1)
    if month == 3:  # март: дните преди 27.03 идват от календара на 2024 г.
        d = dt.date(2024, 3, 1)
        while d.month == 3 and d.day < 27:
            if d.weekday() in (0, 3):
                out.append("%02d" % d.day)
            d += dt.timedelta(days=1)
    return sorted(set(out))


def read_grib(path):
    """Връща DataFrame (init, lead, Q) за клетката с най-голям среден отток (руслото)."""
    import xarray as xr
    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    da = ds[list(ds.data_vars)[0]]
    sp = [d for d in da.dims if d in ("latitude", "longitude")]
    if sp:
        m = da.mean(dim=[d for d in da.dims if d not in sp])
        idx = m.argmax(dim=sp)
        da = da.isel(**{k: int(v) for k, v in idx.items()})
    df = da.to_dataframe(name="Q").reset_index()
    tcol = "time" if "time" in df.columns else [c for c in df.columns if "time" in c][0]
    df["init"] = pd.to_datetime(df[tcol]).dt.date
    df["lead"] = (pd.to_timedelta(df["step"]) / pd.Timedelta(days=1)).round().astype(int)
    return df[["init", "lead", "Q"]].dropna()


def main():
    import cdsapi
    c = cdsapi.Client(quiet=True, progress=False)
    t_all = time.time()
    fails = []
    for name, (lat, lon) in POINTS.items():
        area = [round(lat + 0.05, 2), round(lon - 0.05, 2), round(lat - 0.05, 2), round(lon + 0.05, 2)]
        for month in range(1, 13):
            tgt = os.path.join(RAW, "rf_%s_%02d.grib2" % (name, month))
            if os.path.exists(tgt) and os.path.getsize(tgt) > 0:
                print("%s месец %02d: вече е свален - прескачам." % (name, month))
                continue
            req = {"system_version": ["version_4_0"], "hydrological_model": ["lisflood"],
                   "product_type": ["control_reforecast"],
                   "variable": ["river_discharge_in_the_last_24_hours"],
                   "hyear": HYEARS, "hmonth": ["%02d" % month], "hday": ref_days(month),
                   "leadtime_hour": LEAD, "data_format": "grib2",
                   "download_format": "unarchived", "area": area}
            t0 = time.time()
            print("%s %s месец %02d: заявка (%d дати x %d години)..." % (
                dt.datetime.now().strftime("%H:%M:%S"), name, month, len(req["hday"]), len(HYEARS)), flush=True)
            try:
                c.retrieve("cems-glofas-reforecast", req).download(tgt + ".part")
                os.replace(tgt + ".part", tgt)
                print("   готово за %.0f с, %.1f KB" % (time.time() - t0, os.path.getsize(tgt) / 1024), flush=True)
            except Exception as e:
                fails.append((name, month))
                print("   НЕУСПЕХ: %s" % str(e)[:300], flush=True)
        # сглобяване на CSV за точката от всички свалени месеци
        parts = []
        for month in range(1, 13):
            p = os.path.join(RAW, "rf_%s_%02d.grib2" % (name, month))
            if os.path.exists(p):
                try:
                    parts.append(read_grib(p))
                except Exception as e:
                    print("   %s месец %02d: файлът не се чете: %s" % (name, month, str(e)[:200]))
        if parts:
            out = pd.concat(parts).sort_values(["init", "lead"]).drop_duplicates(["init", "lead"])
            csv = os.path.join(SYS, "glofas_reforecast_%s.csv" % name)
            out.to_csv(csv, index=False)
            print("%s: записани %d реда, %d дати на издаване (%s .. %s) -> %s" % (
                name, len(out), out["init"].nunique(), out["init"].min(), out["init"].max(), csv))
    print("\nОбщо време: %.0f мин. Неуспешни заявки: %s" % ((time.time() - t_all) / 60, fails or "няма"))


if __name__ == "__main__":
    main()
