# Проверка на смесването ПО ПРИРАСТИ след 6-ия ден (за да се запази вълната, която бюлетинът вижда):
#   M4(h) = M3(h) за h<=6,  M4(h) = M3(6) + 0.5*[(M3(h)-M3(6)) + (ядро(h)-ядро(6))] за h>6.
# Сравнение и с простото средно 50/50, при закъснение на Базиаш 0, 1 и 2 дни.
import os, numpy as np, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bg = pd.read_csv(os.path.join(B, "data/bg_levels.csv"), index_col=0, parse_dates=True).asfreq("D")
up = pd.read_csv(os.path.join(B, "data/upstream/upstream_daily.csv"), index_col=0, parse_dates=True)
lc = pd.read_csv(os.path.join(B, "data/cache/live_anchor_cache_1811.csv"), index_col=0, parse_dates=True).asfreq("D")
ev = pd.read_csv(os.path.join(B, "data/archive_m3/eval_arhiv_M3_redove.csv"), parse_dates=["d"])
def feats(L, lb):
    f = pd.DataFrame(index=L.index); f["dL1"] = L.diff(); f["dL3"] = L.diff(3) / 3
    b = lb.reindex(L.index); f["b1"], f["b2"], f["b3"] = b.diff(1), b.diff(2), b.diff(3); return f
Ltr = bg.lom.loc["2024-11-18":"2025-12-31"].astype(float); Lte = lc.koz.astype(float)
M3 = ev.pivot_table(index="d", columns="h", values="pub"); REAL = ev.pivot_table(index="d", columns="h", values="real")
for lag in (0, 1, 2):
    lb = np.log(up.Q_Bazias).asfreq("D").shift(lag)
    Ftr, Fte = feats(Ltr, lb), feats(Lte, lb)
    core = {}
    for h in range(1, 15):
        a = pd.concat([Ftr, (Ltr.shift(-h) - Ltr).rename("y")], axis=1).dropna(); c = list(Ftr.columns)
        X = a[c].values; mu, sd = X.mean(0), X.std(0) + 1e-9; Xs = (X - mu) / sd
        w = np.linalg.solve(Xs.T @ Xs + np.eye(len(c)), Xs.T @ (a.y.values - a.y.mean()))
        f = Fte.dropna(); core[h] = pd.Series(((f[c].values - mu) / sd) @ w + a.y.mean(), index=f.index)
    C = pd.DataFrame(core)
    print("Закъснение на Базиаш %d дни (средна абсолютна грешка, см):" % lag)
    for h in (7, 8, 10, 12, 14):
        idx = M3.index.intersection(C.index); r = REAL.loc[idx, h]; ok = r.notna() & M3.loc[idx, h].notna() & M3.loc[idx, 6].notna()
        r, m3h, m36, ch, c6 = r[ok], M3.loc[idx, h][ok], M3.loc[idx, 6][ok], C.loc[idx, h][ok], C.loc[idx, 6][ok]
        inc = m36 + 0.5 * ((m3h - m36) + (ch - c6))
        avg = 0.5 * (m3h + ch)
        print("  ден %2d (n=%d): M3 %5.1f | средно 50/50 %5.1f | по прирасти %5.1f" % (h, len(r), (m3h - r).abs().mean(), (avg - r).abs().mean(), (inc - r).abs().mean()))
