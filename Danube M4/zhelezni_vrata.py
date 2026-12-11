# -*- coding: utf-8 -*-
"""Кандидат „Железни врата“ (одобрен на 11.12.2026), в сянка: прогноза за ден 1 и ден 2 като
M3 плюс днешната промяна на нивото в Калафат (под Железни врата, км 795).
    промяна на Козлодуй за ден h = a + b x (промяна по M3 за ден h) + c x (промяна на Калафат днес)
Коефициентите се настройват за всяко издаване наново, само по случаи с известна реалност преди него.
Нивото в Калафат: DanubeHIS (отчитане в 06:00, upstream_daily.csv и свалените ZIP файлове) и
архивът на ИАППД (същото сутрешно отчитане, проверено на 11.12: разлика 1.6 см, корелация 0.988)."""
import os, io, glob, zipfile
import numpy as np, pandas as pd

DNI = (1, 2)        # само за ден 1 и ден 2
MIN_SL = 15         # най-малко случаи за настройка


def kalafat(base):
    parts = []
    f = os.path.join(base, "data", "upstream", "upstream_daily.csv")
    if os.path.exists(f):
        parts.append(pd.read_csv(f, index_col=0, parse_dates=True)["h_Calafat"].dropna())
    for z in sorted(glob.glob(os.path.join(base, "data", "upstream", "DanubeHIS_h-Q_RO42013_*.zip"))):
        try:
            r = pd.read_csv(io.BytesIO(zipfile.ZipFile(z).read("Results.csv")))
            parts.append(pd.Series(r["h"].values, index=pd.to_datetime(r["Time (UTC)"]).dt.normalize()).dropna())
        except Exception:
            pass
    f = os.path.join(base, "data", "chuzhdestranen_uchastak.csv")
    if os.path.exists(f):
        c = pd.read_csv(f)
        c = c[c["stanciya"] == "Калафат"].sort_values("zapisano").drop_duplicates("za_data", keep="last")
        parts.append(pd.Series(pd.to_numeric(c["nivo_cm"], errors="coerce").values, index=pd.to_datetime(c["za_data"])).dropna())
    s = pd.Series(dtype=float)
    for p in parts:            # предимство има по-ранният източник, ИАППД попълва липсите
        p = p[~p.index.duplicated(keep="last")]
        s = s.combine_first(p)
    return s.sort_index().asfreq("D")


def dobavi(df, base):
    """Добавя колони ЖВ_m и грешка_ЖВ_см към дневника на разликите."""
    df = df.copy()
    df["ЖВ_m"] = np.nan
    df["грешка_ЖВ_см"] = np.nan
    if not len(df):
        return df
    h = kalafat(base)
    dh0 = h - h.shift(1)
    t = pd.to_datetime(df["издадена"])
    z = pd.to_datetime(df["за_дата"])
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    real = (num("реално_m") - num("без_промяна_m")) * 100
    m3 = (num("M3_m") - num("без_промяна_m")) * 100
    cal = t.map(dh0)
    for hh in DNI:
        sel = (df["ден"] == hh).values
        for D in sorted(t[sel].unique()):
            i = np.where(sel & (t == D).values)[0]
            if not len(i):
                continue
            i = i[0]
            if not (np.isfinite(m3.iloc[i]) and np.isfinite(cal.iloc[i]) and np.isfinite(num("без_промяна_m").iloc[i])):
                continue
            tr = sel & (z < D).values & np.isfinite(real).values & np.isfinite(m3).values & np.isfinite(cal).values
            if tr.sum() < MIN_SL:
                continue
            A = np.c_[np.ones(tr.sum()), m3.values[tr], cal.values[tr]]
            b = np.linalg.lstsq(A, real.values[tr], rcond=None)[0]
            pr = b @ [1.0, m3.iloc[i], cal.iloc[i]]
            df.iloc[i, df.columns.get_loc("ЖВ_m")] = round(num("без_промяна_m").iloc[i] + pr / 100, 3)
    v = df["ЖВ_m"]
    df["грешка_ЖВ_см"] = ((v - num("реално_m")) * 100).round(1)
    return df
