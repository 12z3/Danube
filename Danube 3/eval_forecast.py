# -*- coding: utf-8 -*-
"""
Оценка на реалната точност на прогнозата за кота Козлодуй по хоризонт.
Само чете forecast_log.csv. Не променя модела и не записва нищо в дневника.

Истината е реалната ПРОМЯНА на водомера: кота(D+h) минус кота(D), в см.
Сравняват се по хоризонт (средна абсолютна грешка, MAE, и систематично отклонение):
  сурова      - суровата прогноза на модела (pred_cH от дневника),
  бюлетин     - като в бюлетина: сурова минус научената корекция (тегло n/(n+LEARN_K),
                таван LEARN_MAX_CM), научена само от вече узрели дни (без поглед напред),
  без промяна - котата остава равна на днешната (промяна 0),
  задържане6  - след ден 6 се държи нивото на бюлетина за ден 6,
  свиване X   - ден 6 плюс X дял от промяната на бюлетина след ден 6.
Употреба: python3 eval_forecast.py [път/до/forecast_log.csv]
"""
import sys
import csv
import datetime as dt
import numpy as np

LEARN_MIN_N = 5
LEARN_K = 12
LEARN_MAX_CM = 25.0

path = sys.argv[1] if len(sys.argv) > 1 else "forecast_log.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8")))


def fl(x):
    try:
        v = float(x)
        return v if v == v else None
    except Exception:
        return None


koz = {}
pred = {}
for r in rows:
    d = dt.date.fromisoformat(r["date"])
    k = fl(r.get("koz_cm"))
    if k is not None:
        koz[d] = k
    pred[d] = {h: fl(r.get("pred_c%d" % h)) for h in range(1, 15)}


def real(d, h):
    t = d + dt.timedelta(days=h)
    if d in koz and t in koz:
        return koz[t] - koz[d]
    return None


def bias_upto(d_now, h):
    """Научено отклонение за хоризонт h само от прогнози, чиято цел е узряла до d_now."""
    errs = []
    for D, pv in pred.items():
        if pv.get(h) is None:
            continue
        if D + dt.timedelta(days=h) > d_now:
            continue
        rc = real(D, h)
        if rc is None:
            continue
        errs.append(pv[h] - rc)
    n = len(errs)
    if n < LEARN_MIN_N:
        return 0.0
    w = n / (n + LEARN_K)
    b = max(-LEARN_MAX_CM, min(LEARN_MAX_CM, float(np.mean(errs))))
    return b * w


def bulletin(d, h):
    p = pred[d].get(h)
    if p is None:
        return None
    return p - bias_upto(d, h)


methods = ["сурова", "бюлетин", "без промяна", "задържане6", "свиване 0.25", "свиване 0.50"]


def forecast(m, d, h):
    if m == "сурова":
        return pred[d].get(h)
    if m == "бюлетин":
        return bulletin(d, h)
    if m == "без промяна":
        return 0.0
    b6 = bulletin(d, 6)
    bh = bulletin(d, h)
    if h <= 6:
        return bh
    if b6 is None or bh is None:
        return None
    if m == "задържане6":
        return b6
    lam = float(m.split(" ")[1])
    return b6 + lam * (bh - b6)


res = {m: {h: [] for h in range(1, 15)} for m in methods}
for d in sorted(pred):
    for h in range(1, 15):
        rc = real(d, h)
        if rc is None or pred[d].get(h) is None:
            continue
        for m in methods:
            f = forecast(m, d, h)
            if f is not None:
                res[m][h].append(f - rc)

# Само общи дни за всички методи, за да е сравнението честно.
print("Хоризонт: MAE в см (по-ниско е по-добре) | в скоби систематично отклонение (прогноза минус реалност)")
print("%2s %4s " % ("H", "n") + " ".join("%-18s" % m for m in methods))
for h in range(1, 15):
    n = len(res["сурова"][h])
    if n == 0:
        continue
    cells = []
    for m in methods:
        e = np.array(res[m][h])
        cells.append("%5.1f (%+6.1f)     " % (np.mean(np.abs(e)), np.mean(e)) if len(e) else "%-18s" % "-")
    print("%2d %4d " % (h, n) + " ".join(cells))


def agg(m, hs):
    e = [abs(x) for h in hs for x in res[m][h]]
    return (np.mean(e), len(e)) if e else (float("nan"), 0)


print()
for name, hs in (("дни 1-6", range(1, 7)), ("дни 7-14", range(7, 15))):
    print("%s:" % name, "  ".join("%s=%.1f" % (m, agg(m, hs)[0]) for m in methods))


# ---- Публикувана прогноза (колони pub_cH в дневника, пишат се от DanubeM_3_fix2.py) ----
print()
print("Публикувана прогноза (pub_c) срещу 'без промяна', само дни с узрял резултат:")
shown = False
for h in range(1, 15):
    ep, e0 = [], []
    for r in rows:
        d = dt.date.fromisoformat(r["date"])
        v = fl(r.get("pub_c%d" % h))
        rc = real(d, h)
        if v is None or rc is None:
            continue
        ep.append(v - rc)
        e0.append(0.0 - rc)
    if len(ep) >= 5:
        shown = True
        a = np.array(ep)
        print("%2d  n=%3d  MAE=%5.1f  RMSE=%5.1f  без промяна MAE=%5.1f" %
              (h, len(a), np.mean(np.abs(a)), np.sqrt(np.mean(a ** 2)), np.mean(np.abs(e0))))
if not shown:
    print("  още няма достатъчно узрели дни (нужни са поне 5 за хоризонт). Пускайте модела всеки ден.")
