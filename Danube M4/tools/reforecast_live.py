# 1) Наклон и проверка при много ниско ниво (под 22.5 m) в архива 2020-2022.
# 2) Проверка на живо 2026: същият модел (обучен на целия архив 2020-2022) с прогнозния отток от Open-Meteo,
#    записан от M3 в деня на прогнозата (phys_q0..14 в дневника, от 02.11.2026), срещу M3 и реалността.
import os, numpy as np, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(B, "tools/reforecast_skill.py"), encoding="utf-8").read().split("def cv(")[0])
vl = D[D.lev < 22.5]
print("Под 22.5 m: %d прогнози (%s)" % (vl.t.nunique(), ", ".join(sorted(set(vl.t.dt.strftime("%Y-%m"))))[:200]))
W = {}
for h in range(1, 15):
    s = D[D.h == h]; A = np.c_[np.ones(len(s)), s[["dE1", "dE3", "dq"]].values]
    W[h] = np.linalg.lstsq(A, s.y.values, rcond=None)[0]
print("Наклон на прогнозния отток (см за единица ln Q): " + " ".join("д%d:%.0f" % (h, W[h][3]) for h in (3, 5, 7, 10, 14)))
fl = pd.read_csv(os.path.join(B, "data/cache/forecast_log_1811.csv"), parse_dates=["date"]).set_index("date")
lc = pd.read_csv(os.path.join(B, "data/cache/live_anchor_cache_1811.csv"), index_col=0, parse_dates=True).koz
ev = pd.read_csv(os.path.join(B, "data/archive_m3/eval_arhiv_M3_redove.csv"), parse_dates=["d"]).set_index(["d", "h"])
def trend(t, k):
    pts = [(-j, lc.get(t - pd.Timedelta(days=j))) for j in range(0, k + 1)]
    pts = [(x, y) for x, y in pts if y == y and y is not None]
    return np.median([(b[1] - a[1]) / (b[0] - a[0]) for i, a in enumerate(pts) for b in pts[i + 1:]]) if len(pts) >= 2 else np.nan
out = []
for t, r in fl.iterrows():
    if pd.isna(r.get("phys_q1")) or t not in lc.index:
        continue
    d1, d3 = trend(t, 2), trend(t, 4)
    for h in range(1, 15):
        q = r.get("phys_q%d" % h); real = lc.get(t + pd.Timedelta(days=h))
        if pd.isna(q) or pd.isna(real) or (t, h) not in ev.index:
            continue
        dq = np.log(q) - np.log(r["phys_q1"])
        p = W[h][0] + W[h][1] * d1 + W[h][2] * d3 + W[h][3] * dq
        out.append({"t": t, "h": h, "real": real - lc[t], "new": p, "m3": ev.loc[(t, h), "pub"]})
O = pd.DataFrame(out)
print("\nЖиво 2026 (прогнози от %s до %s, %d дати). Средна абсолютна грешка, см:" % (O.t.min().date(), O.t.max().date(), O.t.nunique()))
for h in range(1, 15):
    s = O[O.h == h]
    if len(s) >= 3:
        print(" ден %2d (n=%2d): без промяна %5.1f | M3 %5.1f | тренд+прогнозен отток %5.1f" % (h, len(s), s.real.abs().mean(), (s.m3 - s.real).abs().mean(), (s.new - s.real).abs().mean()))
