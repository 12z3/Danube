# -*- coding: utf-8 -*-
"""
Тест: може ли практично да се свали архив на минали прогнози на GloFAS (reforecast)?

Сваля ЕДНА минала прогноза: дата на издаване 02.11.2022, основен вариант (control),
хоризонт 1..14 дни, малко квадратче около Козлодуй. Печата времето, размера и стойностите.
Нищо в модела не се променя. Файлът отива в output/GloFAS_Arch/reforecast_test/.

Имената на някои параметри в заявката не са потвърдени за версия 4.0. Затова скриптът
опитва няколко варианта поред и казва кой е минал. Пуска се с:  python3 test_reforecast.py
"""
import os, time, datetime as dt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output", "GloFAS_Arch", "reforecast_test")
os.makedirs(OUT, exist_ok=True)
LAT, LON = 43.79, 23.79
AREA = [round(LAT + 0.05, 2), round(LON - 0.05, 2), round(LAT - 0.05, 2), round(LON + 0.05, 2)]
LEAD = [str(h) for h in range(24, 24 * 14 + 1, 24)]

VARIANTS = [
    ("вариант A", {"system_version": ["version_4_0"], "hydrological_model": ["lisflood"],
                   "product_type": ["control_reforecast"],
                   "variable": ["river_discharge_in_the_last_24_hours"],
                   "hyear": ["2022"], "hmonth": ["11"], "hday": ["02"], "leadtime_hour": LEAD,
                   "data_format": "grib2", "download_format": "unarchived", "area": AREA}),
    ("вариант B", {"system_version": ["version_4_0"], "hydrological_model": ["lisflood"],
                   "product_type": ["control_reforecast"],
                   "variable": ["river_discharge_in_the_last_24_hours"],
                   "hyear": ["2022"], "hmonth": ["november"], "hday": ["02"], "leadtime_hour": LEAD,
                   "data_format": "grib2", "download_format": "unarchived", "area": AREA}),
    ("вариант C", {"system_version": ["version_4_0"], "hydrological_model": ["lisflood"],
                   "product_type": ["control_reforecast"],
                   "variable": ["average_river_discharge_in_the_last_24_hours"],
                   "hyear": ["2022"], "hmonth": ["11"], "hday": ["02"], "leadtime_hour": LEAD,
                   "data_format": "grib2", "download_format": "unarchived", "area": AREA}),
]


def read_grib(path):
    import xarray as xr
    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    var = list(ds.data_vars)[0]
    da = ds[var]
    # Взимаме клетката с най-голям среден отток в квадратчето (това е руслото на Дунав).
    dims = [d for d in da.dims if d in ("latitude", "longitude")]
    if dims:
        m = da.mean(dim=[d for d in da.dims if d not in dims])
        idx = m.argmax(dim=dims)
        da = da.isel(**{k: int(v) for k, v in idx.items()})
    return var, da


def main():
    import cdsapi
    c = cdsapi.Client(quiet=True, progress=False)
    print("Начало: %s" % dt.datetime.now().strftime("%H:%M:%S"))
    for name, req in VARIANTS:
        tgt = os.path.join(OUT, "reforecast_test_%s.grib2" % name.split()[-1])
        t0 = time.time()
        try:
            c.retrieve("cems-glofas-reforecast", req).download(tgt)
        except Exception as e:
            print("%s: НЕУСПЕХ за %.0f с: %s" % (name, time.time() - t0, str(e)[:300]))
            continue
        sec = time.time() - t0
        print("%s: УСПЕХ. Време %.0f с, размер %.1f KB, файл %s" % (name, sec, os.path.getsize(tgt) / 1024, tgt))
        try:
            var, da = read_grib(tgt)
            print("Променлива: %s" % var)
            print(da.to_series().round(1).to_string()[:3000])
        except Exception as e:
            print("Файлът е свален, но не се чете: %s" % str(e)[:300])
        print("Параметри на успешната заявка:", req)
        break
    print("Край: %s" % dt.datetime.now().strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()
