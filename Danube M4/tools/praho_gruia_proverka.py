# -*- coding: utf-8 -*-
"""Проверка на корекцията на ден 1 на M3 по станциите над Козлодуй (записано на 14.12.2026).
Само чете и печата. Не пише файлове и не променя нито един модел.
Данни: data/chuzhdestranen_uchastak.csv (архив на чуждестранния участък на ИАППД, включително
сивите записи за предния ден) и sluzhebni/razliki_prognozi.csv (ден 1, реалност и M3).
Модел: промяна за ден 1 = a + b x промяната на M3 + c x промяната на станцията днес (спрямо вчера).
Честна проверка: коефициентите за всяко издаване се настройват само по по-ранни случаи (поне MIN_N)."""
import os
import numpy as np
import pandas as pd

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_N = 6
ZHV_OT = "2026-12-11"   # от тази дата ЖВ се изчислява на живо, по-ранните редове са възстановка
STANCII = ["Груя", "Прахово", "Калафат", "Базиаш", "Турну Северин"]

A = pd.read_csv(os.path.join(B, "data", "chuzhdestranen_uchastak.csv"))
A["za_data"] = pd.to_datetime(A["za_data"])
A = A.sort_values(["aktualno", "zapisano"]).drop_duplicates(["za_data", "stanciya"], keep="last")
P = A.pivot(index="za_data", columns="stanciya", values="nivo_cm").asfreq("D")
print("Дни в архива:", {s: int(P[s].notna().sum()) for s in STANCII if s in P})

R = pd.read_csv(os.path.join(B, "sluzhebni", "razliki_prognozi.csv"), parse_dates=["издадена", "за_дата"])
r = R[R["ден"] == 1].set_index("издадена")
y = (r["реално_m"] - r["без_промяна_m"]) * 100
xm3 = (r["M3_m"] - r["без_промяна_m"]) * 100

print("\nДен 1, средна абсолютна грешка, см (настройка само по минали случаи, поне %d):" % MIN_N)
for s in STANCII:
    if s not in P:
        continue
    d = (P[s] - P[s].shift(1)).reindex(r.index)
    df = pd.DataFrame({"y": y, "m3": xm3, "d": d}).dropna()
    pr = []
    for t in df.index:
        h = df[df.index < t]
        if len(h) < MIN_N:
            pr.append(np.nan)
            continue
        X = np.c_[np.ones(len(h)), h["m3"], h["d"]]
        c = np.linalg.lstsq(X, h["y"], rcond=None)[0]
        pr.append(c[0] + c[1] * df.loc[t, "m3"] + c[2] * df.loc[t, "d"])
    df["pr"] = pr
    v = df.dropna(subset=["pr"])
    if v.empty:
        print("  %-14s случаи %2d, проверени 0" % (s, len(df)))
        continue
    print("  %-14s случаи %2d, проверени %2d:  M3 %.1f   M3 + %s %.1f" % (
        s, len(df), len(v), (v["m3"] - v["y"]).abs().mean(), s, (v["pr"] - v["y"]).abs().mean()))

z = r[r["ЖВ_m"].notna() & r["реално_m"].notna() & (r.index >= ZHV_OT)]
print("\nЖелезни врата на живо, ден 1 (грешка ЖВ / M3, см):")
for i, row in z.iterrows():
    print("  %s  %+.1f / %+.1f" % (i.date(), row["грешка_ЖВ_см"], row["грешка_M3_см"]))
